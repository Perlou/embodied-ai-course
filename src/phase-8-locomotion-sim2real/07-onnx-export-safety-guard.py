"""
07 - 真机部署最后一公里：融合归一化静态图导出 (ONNX/TorchScript)、二阶巴特沃斯低通滤波与三级防倾覆急停状态机
====================================================================================================================

概念引入（为什么把训练好的 PyTorch `model.pt` 直接搬上真机主控板是拿几十万硬件赌命？）：
    从仿真跑通到宇树 Go2 / G1 真机挂吊架上电，必须补齐工业级真机部署三大保命防线：
      1. **归一化常数与策略网络融合静态导出 (`FusedDeployPolicy`)**：
         将 `RunningMeanStd` 的 `mean/std`、输入防穿模截断 `[-100, 100]`、神经网络与动作缩放 `q0 + scale * tanh(x)`
         焊死进同一个无分支计算图（导出 `.onnx` 或 `torch.jit.trace` 静态 `.pt` + 纯 NumPy/C++ 等价算子校验），
         彻底杜绝“漏载入归一化参数导致上电暴走”与 Python 动态图抖动！
      2. **动作输出二阶巴特沃斯低通滤波器 (2nd-Order Butterworth IIR Filter, `f_c = 12 Hz`)**：
         滤除 IMU/编码器高频量化毛刺被 MLP 放大后的机架高频共振，同时保持极低相位滞后！
      3. **三级硬件保护有限状态机 (`DAMPING -> STAND_UP -> RL_ACTIVE -> EMERGENCY_DAMPING`)**：
         一旦检测到机身倾角 `|Roll/Pitch| > 42°`、关节超速或通信看门狗心跳超时 `> 30 ms`，
         **单控制周期（< 2ms）无条件硬锁切回纯阻尼保护态 `τ = -Kd * q̇`**，绝不允许机器人摔倒后在地上疯狂乱蹬伤人！
"""

from __future__ import annotations

from enum import Enum
import importlib.util
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：将观测归一化 + 策略 MLP + 默认站姿映射融合为单一静态推理模块并校验零误差导出
# ============================================================================


class FusedDeployPolicy(nn.Module):
    """零外部状态依赖的端到端真机推理算子：Raw Sensor Obs -> Safe Target Joint Angles q_des (rad)"""

    def __init__(
        self,
        obs_mean: np.ndarray,
        obs_var: np.ndarray,
        q_default: np.ndarray,
        action_scale: float = 0.25,
    ) -> None:
        super().__init__()
        obs_dim = len(obs_mean)
        act_dim = len(q_default)
        self.register_buffer("obs_mean", torch.as_tensor(obs_mean, dtype=torch.float32))
        self.register_buffer("obs_inv_std", 1.0 / torch.sqrt(torch.as_tensor(obs_var, dtype=torch.float32) + 1e-8))
        self.register_buffer("q_default", torch.as_tensor(q_default, dtype=torch.float32))
        self.action_scale = float(action_scale)

        self.mlp = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.ELU(),
            nn.Linear(64, act_dim),
            nn.Tanh(),
        )

    def forward(self, raw_obs: torch.Tensor) -> torch.Tensor:
        # 1) 防传感器断连飞值截断 -> 2) 内嵌归一化 -> 3) MLP 前向 -> 4) 叠加默认站姿输出物理弧度目标！
        safe_obs = torch.clamp(raw_obs, -100.0, 100.0)
        norm_obs = torch.clamp((safe_obs - self.obs_mean) * self.obs_inv_std, -5.0, 5.0)
        norm_act = self.mlp(norm_obs)
        return self.q_default + self.action_scale * norm_act


def export_and_verify_static_bundle(policy: FusedDeployPolicy, out_dir: Path) -> dict[str, float | str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    policy.eval()
    dummy = torch.randn(1, int(policy.obs_mean.numel()), dtype=torch.float32)

    # 1) 导出工业跨语言 TorchScript 静态图 (.pt)
    ts_path = out_dir / "deploy_legged_policy_fused.pt"
    traced = torch.jit.trace(policy, dummy)
    traced.save(str(ts_path))
    reloaded_ts = torch.jit.load(str(ts_path))

    # 2) 若环境装有 onnx，同步导出 .onnx；同时导出零依赖 C++ 嵌入式可直接 mmap 读取的静态权重包 (.npz)
    has_onnx = importlib.util.find_spec("onnx") is not None and importlib.util.find_spec("onnxscript") is not None
    onnx_status = "exported .onnx" if has_onnx else "exported TorchScript .pt + C++ static weight bundle .npz"
    if has_onnx:
        torch.onnx.export(policy, dummy, str(out_dir / "deploy_legged_policy_fused.onnx"), opset_version=17)

    sd = policy.state_dict()
    npz_path = out_dir / "deploy_legged_policy_weights.npz"
    np.savez(npz_path, **{k: v.cpu().numpy() for k, v in sd.items()}, action_scale=np.array(policy.action_scale, dtype=np.float32))

    # 纯 NumPy / C++ 等价矩阵乘法推理器，逐比特对齐验证静态权重正确性！
    w = np.load(npz_path)
    def elu_np(x: np.ndarray) -> np.ndarray:
        return np.where(x > 0.0, x, np.exp(np.minimum(x, 0.0)) - 1.0)

    def pure_cpp_style_infer(raw_x: np.ndarray) -> np.ndarray:
        s = np.clip(raw_x, -100.0, 100.0)
        n = np.clip((s - w["obs_mean"]) * w["obs_inv_std"], -5.0, 5.0)
        h1 = elu_np(n @ w["mlp.0.weight"].T + w["mlp.0.bias"])
        h2 = elu_np(h1 @ w["mlp.2.weight"].T + w["mlp.2.bias"])
        a = np.tanh(h2 @ w["mlp.4.weight"].T + w["mlp.4.bias"])
        return w["q_default"] + float(w["action_scale"]) * a

    test_batch = torch.randn(64, int(policy.obs_mean.numel()), dtype=torch.float32) * 8.0
    with torch.no_grad():
        y_eager = policy(test_batch).numpy()
        y_ts = reloaded_ts(test_batch).numpy()
    y_static = pure_cpp_style_infer(test_batch.numpy())

    max_diff_ts = float(np.max(np.abs(y_eager - y_ts)))
    max_diff_static = float(np.max(np.abs(y_eager - y_static)))

    # 压测单帧 1×obs 确定性推理延迟 (ms)
    single_obs = test_batch[0].numpy()
    t0 = time.perf_counter()
    for _ in range(2000):
        _ = pure_cpp_style_infer(single_obs)
    latency_us = (time.perf_counter() - t0) / 2000.0 * 1e6

    return {
        "max_diff_ts": max_diff_ts,
        "max_diff_static": max_diff_static,
        "latency_us": latency_us,
        "status": onnx_status,
    }


# ============================================================================
# 第二部分：二阶双线性变换巴特沃斯低通滤波器 (2nd-Order Butterworth Action Filter)
# ============================================================================


class SecondOrderButterworthFilter:
    """实时多通道二阶巴特沃斯 IIR 低通滤波器（抑制 100Hz 策略中的 >12Hz 高频机械共振噪声）"""

    def __init__(self, cutoff_hz: float, sample_rate_hz: float, num_channels: int) -> None:
        wc = math.tan(math.pi * cutoff_hz / sample_rate_hz)
        k1 = math.sqrt(2.0) * wc
        k2 = wc * wc
        a0 = 1.0 + k1 + k2
        self.b0 = k2 / a0
        self.b1 = 2.0 * k2 / a0
        self.b2 = k2 / a0
        self.a1 = 2.0 * (k2 - 1.0) / a0
        self.a2 = (1.0 - k1 + k2) / a0

        self.x1 = np.zeros(num_channels, dtype=np.float64)
        self.x2 = np.zeros(num_channels, dtype=np.float64)
        self.y1 = np.zeros(num_channels, dtype=np.float64)
        self.y2 = np.zeros(num_channels, dtype=np.float64)
        self._initialized = False

    def reset(self, init_val: np.ndarray) -> None:
        v = np.asarray(init_val, dtype=np.float64).copy()
        self.x1[:] = self.x2[:] = self.y1[:] = self.y2[:] = v
        self._initialized = True

    def step(self, x: np.ndarray) -> np.ndarray:
        x_in = np.asarray(x, dtype=np.float64)
        if not self._initialized:
            self.reset(x_in)
            return x_in.copy()
        y = self.b0 * x_in + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2
        self.x2[:] = self.x1
        self.x1[:] = x_in
        self.y2[:] = self.y1
        self.y1[:] = y
        return y


# ============================================================================
# 第三部分：真机上电三级硬件保护状态机 (`DAMPING -> STAND_UP -> RL_ACTIVE -> E_STOP_DAMPING`)
# ============================================================================


class SafetyMode(Enum):
    IDLE_DAMPING = 0
    STAND_UP_RAMP = 1
    RL_LOCOMOTION = 2
    EMERGENCY_DAMPING = 3  # 故障锁存态：必须人工复位才可解除！


class HardwareSafetySupervisor:
    """真机 200Hz 主控环安全监督状态机：包含五次多项式软起立、倾角熔断、超速熔断与通信看门狗"""

    def __init__(self, q_default: np.ndarray, max_tilt_deg: float = 42.0, max_qvel: float = 22.0, watchdog_timeout_s: float = 0.030) -> None:
        self.q_default = q_default.copy()
        self.max_tilt_rad = math.radians(max_tilt_deg)
        self.max_qvel = max_qvel
        self.watchdog_timeout_s = watchdog_timeout_s

        self.mode = SafetyMode.IDLE_DAMPING
        self.q_crouch_start = q_default.copy()
        self.stand_elapsed = 0.0
        self.stand_duration = 1.0  # 1.0s 平滑起立
        self.fault_reason = "NONE"

    def request_stand_up(self, q_current: np.ndarray) -> None:
        if self.mode == SafetyMode.IDLE_DAMPING:
            self.q_crouch_start = q_current.copy()
            self.stand_elapsed = 0.0
            self.mode = SafetyMode.STAND_UP_RAMP

    def step_command(
        self,
        dt: float,
        q: np.ndarray,
        qd: np.ndarray,
        roll_pitch: np.ndarray,
        rl_q_des: np.ndarray,
        time_since_last_heartbeat: float,
    ) -> np.ndarray:
        # 任何运动态下优先执行毫秒级硬件安全红线检查！
        if self.mode in (SafetyMode.STAND_UP_RAMP, SafetyMode.RL_LOCOMOTION):
            if float(np.max(np.abs(roll_pitch))) > self.max_tilt_rad:
                self.mode = SafetyMode.EMERGENCY_DAMPING
                self.fault_reason = "TILT_EXCEEDED_42_DEG"
            elif float(np.max(np.abs(qd))) > self.max_qvel:
                self.mode = SafetyMode.EMERGENCY_DAMPING
                self.fault_reason = "JOINT_OVERSPEED"
            elif time_since_last_heartbeat > self.watchdog_timeout_s:
                self.mode = SafetyMode.EMERGENCY_DAMPING
                self.fault_reason = "HEARTBEAT_TIMEOUT_30MS"

        if self.mode in (SafetyMode.IDLE_DAMPING, SafetyMode.EMERGENCY_DAMPING):
            # 纯阻尼软保护：零刚度 Kp=0，仅输出粘滞阻尼抵抗重力缓降，绝不猛弹伤人！
            return -3.5 * qd

        if self.mode == SafetyMode.STAND_UP_RAMP:
            self.stand_elapsed += dt
            u = min(1.0, self.stand_elapsed / self.stand_duration)
            s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
            q_ref = self.q_crouch_start + s * (self.q_default - self.q_crouch_start)
            if u >= 1.0:
                self.mode = SafetyMode.RL_LOCOMOTION
            return 45.0 * (q_ref - q) - 2.5 * qd

        # RL_LOCOMOTION 正常闭环运行态
        return 45.0 * (rl_q_des - q) - 2.5 * qd


def main() -> None:
    print("=" * 78)
    print("Phase 8 - 07: 真机部署最后一公里 —— 静态融合导出、巴特沃斯滤波与防倾覆保护状态机")
    print("=" * 78)

    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    # 1. 静态图融合导出与逐比特等价性校验
    obs_dim, act_dim = 48, 12  # 典型 12-DoF 四足机器人观测与关节维度！
    fused_policy = FusedDeployPolicy(
        obs_mean=rng.normal(0.0, 0.5, size=obs_dim),
        obs_var=rng.uniform(0.2, 4.0, size=obs_dim),
        q_default=np.array([0.0, 0.8, -1.5] * 4),
        action_scale=0.25,
    )
    out_dir = Path(__file__).resolve().parents[2] / "outputs" / "phase-8"
    exp_res = export_and_verify_static_bundle(fused_policy, out_dir)

    assert exp_res["max_diff_ts"] < 1e-6 and exp_res["max_diff_static"] < 1e-5, f"Export mismatch: {exp_res}"
    assert exp_res["latency_us"] < 500.0  # 单帧推理远小于 0.5 ms！

    print(f"\n[1] 12-DoF 四足融合策略静态导出验证 ({exp_res['status']}):")
    print(f"  ✓ TorchScript 静态图最大误差 : {exp_res['max_diff_ts']:.2e} rad | 纯矩阵无框架推理最大误差 : {exp_res['max_diff_static']:.2e} rad")
    print(f"  ⚡ 单步 48D->12D 端到端推理延迟 : **{exp_res['latency_us']:.1f} µs** ({exp_res['latency_us']/1000.0:.3f} ms，轻松支撑 1000Hz 控制环！)")

    # 2. 二阶巴特沃斯低通滤波器抑振校验 (`f_s = 100 Hz, f_c = 12 Hz`)
    dt_ctrl = 0.01
    t_f = np.arange(200) * dt_ctrl
    clean_gait = 0.35 * np.sin(2.0 * np.pi * 2.0 * t_f)  # 2 Hz 正常步态基频
    chatter_noise = 0.14 * np.sin(2.0 * np.pi * 32.0 * t_f) + rng.normal(0.0, 0.05, size=len(t_f))  # 32 Hz 共振毛刺
    raw_cmd = clean_gait + chatter_noise

    lpf = SecondOrderButterworthFilter(cutoff_hz=12.0, sample_rate_hz=100.0, num_channels=1)
    filt_cmd = np.array([lpf.step(np.array([x]))[0] for x in raw_cmd])

    raw_hf_jerk = float(np.sqrt(np.mean(np.diff(raw_cmd[20:]) ** 2)))
    filt_hf_jerk = float(np.sqrt(np.mean(np.diff(filt_cmd[20:]) ** 2)))
    suppression_ratio = (1.0 - filt_hf_jerk / raw_hf_jerk) * 100.0
    assert suppression_ratio > 68.0, f"Butterworth filter suppression too weak: {suppression_ratio:.1f}%"

    print("\n[2] 二阶巴特沃斯低通滤波器 (`f_c = 12 Hz @ 100 Hz`) 高频毛刺抑制实测:")
    print(f"  ✓ 原始含噪指令帧间跳变 RMS = {raw_hf_jerk:.4f} rad  ->  滤波后 = **{filt_hf_jerk:.4f} rad** (高频抖动削减 **{suppression_ratio:.1f}%**！)")

    # 3. 完整生命周期硬件保护状态机演练：
    #    [0~0.3s 阻尼待机] -> [0.3~1.3s 五次多项式软起立] -> [1.3~2.4s RL 行走] -> [t=2.4s 遭遇绊倒倾角 46° 瞬切急停阻尼并锁死！]
    q_def = np.array([0.80])
    sup = HardwareSafetySupervisor(q_default=q_def, max_tilt_deg=42.0)
    dt_sim = 0.005
    n_sim = 640  # 3.2 s
    q_cur = np.array([1.45])  # 趴地折叠角
    qd_cur = np.array([0.0])

    t_sm, q_sm, tau_sm, mode_sm, pitch_deg_sm = [], [], [], [], []
    for k in range(n_sim):
        t = k * dt_sim
        if k == 60:  # t = 0.30s 操作员按下起立键
            sup.request_stand_up(q_cur)

        # 模拟机身俯仰角：正常 < 6°，在 t = 2.40s 踩空摔倒倾角飙至 47° (随后即使扶正到 5°，急停锁存绝不擅自重启！)
        if 2.40 <= t <= 2.65:
            pitch_deg = 47.0
        else:
            pitch_deg = 3.0 * math.sin(2.0 * math.pi * 1.5 * t)
        rp = np.array([0.0, math.radians(pitch_deg)])

        rl_target = q_def + np.array([0.22 * math.sin(2.0 * math.pi * 2.2 * (t - 1.3))])
        tau = sup.step_command(dt_sim, q_cur, qd_cur, rp, rl_target, time_since_last_heartbeat=0.005)
        tau = np.clip(tau, -35.0, 35.0)

        # 简化单腿转动惯量动力学积分
        qdd = (tau - 4.0 * (q_cur - 1.2)) / 0.12
        qd_cur = qd_cur + dt_sim * qdd
        q_cur = q_cur + dt_sim * qd_cur

        t_sm.append(t)
        q_sm.append(float(q_cur[0]))
        tau_sm.append(float(tau[0]))
        mode_sm.append(sup.mode.value)
        pitch_deg_sm.append(pitch_deg)

    mode_arr = np.array(mode_sm)
    # 校验状态流转：`0 (IDLE) -> 1 (STAND_UP) -> 2 (RL) -> 3 (EMERGENCY_DAMPING)`，且 2.7s 倾角恢复后依然死锁在状态 3！
    assert mode_arr[10] == 0 and mode_arr[120] == 1 and mode_arr[350] == 2 and mode_arr[490] == 3 and mode_arr[-1] == 3
    assert sup.fault_reason == "TILT_EXCEEDED_42_DEG"

    print("\n[3] 三级硬件保护状态机全生命周期故障注入测试:")
    print(f"  ✓ 状态流转序列验证 : IDLE(0) -> STAND_UP(1) -> RL_ACTIVE(2) -> t=2.40s 倾角 47° 瞬切 **{sup.mode.name}(3)**！")
    print(f"  ✓ 故障锁存防二次伤害 : 触发原因 = `{sup.fault_reason}`，即使 t=2.7s 手扶回正依然保持纯阻尼锁死，等待人工确认复位！")

    # 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    axes[0].plot(t_f, raw_cmd, "-", color="#bdc3c7", lw=1.2, label="Noisy Raw Policy Action (32Hz Chatter)")
    axes[0].plot(t_f, clean_gait, "--", color="#2980b9", lw=1.8, label="Underlying 2Hz Clean Gait")
    axes[0].plot(t_f, filt_cmd, "-", color="#27ae60", lw=2.4, label=f"2nd-Order Butterworth 12Hz (-{suppression_ratio:.0f}% Jerk)")
    axes[0].set_title("Action Low-Pass Filtering (Butterworth 12Hz)", fontsize=10.2)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Target Joint Offset (rad)")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=7.8)

    axes[1].plot(t_sm, q_sm, "-", color="#2980b9", lw=2.4, label="Knee Joint Angle q (rad)")
    axes[1].axvline(0.30, color="#8e44ad", ls=":", lw=1.5, label="t=0.3s: Stand-Up Ramp")
    axes[1].axvline(1.30, color="#27ae60", ls=":", lw=1.5, label="t=1.3s: RL Locomotion Active")
    axes[1].axvline(2.40, color="#c0392b", ls="--", lw=1.8, label="t=2.4s: Tilt>42deg -> E-Stop Damping!")
    axes[1].set_title("Full Lifecycle Joint Trajectory & Fault Latch", fontsize=10.2)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Joint Position (rad)")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=7.6)

    ax_m = axes[2]
    ax_m.step(t_sm, mode_arr, where="post", color="#2c3e50", lw=2.6, label="FSM State ID")
    ax_m.set_yticks([0, 1, 2, 3], ["0: IDLE", "1: STAND_UP", "2: RL_ACTIVE", "3: E-STOP"])
    ax_m.set_title("Hardware Safety FSM & Torso Pitch Fault Trigger", fontsize=10.2)
    ax_m.set_xlabel("Time (s)")
    ax_m.grid(True, ls="--", alpha=0.35)

    ax_p = ax_m.twinx()
    ax_p.plot(t_sm, pitch_deg_sm, "--", color="#e74c3c", lw=1.8, alpha=0.8, label="IMU Pitch (deg)")
    ax_p.axhline(42.0, color="#c0392b", ls=":", lw=1.3, label="Safety Trip Limit (42 deg)")
    ax_p.set_ylabel("Torso Pitch (deg)", color="#e74c3c")
    l1, lb1 = ax_m.get_legend_handles_labels()
    l2, lb2 = ax_p.get_legend_handles_labels()
    ax_m.legend(l1 + l2, lb1 + lb2, loc="center left", fontsize=7.6)

    fig.tight_layout()
    print("\n[4] 保存真机部署滤波与三级保护状态机三联图:")
    save_fig(fig, phase=8, filename="07_onnx_export_butterworth_safety_fsm.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 触发 `EMERGENCY_DAMPING` 倾覆保护后，为什么不能设计成“只要检测到机身重新小于 42° 就自动恢复 `RL_LOCOMOTION`”？")
    print("A1: 绝对禁止自动恢复！机器人摔倒触地反弹时姿态角经常短暂回到 `< 42°`，或工程师正走过去弯腰抱起机器人——")
    print("    如果此时突然重新激活大扭矩 RL 策略，高速弹出的机械腿极易打断操作员手指！急停态必须是**单向死锁态 (Latched)**！")
    print("\nQ2: 为什么不直接把机器人的电机立刻断电 (`τ = 0` Freewheel)，而是切入纯阻尼态 (`τ = -Kd * q̇`)？")
    print("A2: 四足/人形重达几十公斤，若空中完全断电零扭矩，沉重的金属躯干会像自由落体铁锤一样砸碎膝盖外壳与地面；")
    print("    而利用电机反电动势/闭环粘滞阻尼 `-Kd * q̇` 能像液压缓降器一样柔和耗散重力势能！")


if __name__ == "__main__":
    main()
