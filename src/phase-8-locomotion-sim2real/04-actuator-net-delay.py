"""
04 - 电机响应神经网络建模 (Actuator Net)：用扫频历史消除伺服延迟、静摩擦死区与反电动势饱和
====================================================================================================

概念引入（Hwangbo et al., Science Robotics 2019 让 ANYmal 走出实验室的核心秘籍）：
    仿真器默认电机是听话的理想乘法器：`τ_ideal = Kp * (q_des - q) - Kd * q̇`；
    而真实准直驱关节模组（如宇树 M107 / ANYdrive）内部横亘着四座非线性大山：
      1. **EtherCAT / CAN 总线通信延迟**（约 `8~12 ms`）；
      2. **FOC 电流环一阶低通带宽限制**；
      3. **行星齿轮箱静摩擦库仑死区 (Stiction / Stribeck Friction)**；
      4. **高速反电动势扭矩衰减包络 (Back-EMF Torque-Speed Saturation)**：转速越高，母线电压越推不动大扭矩！
    本脚本从零生成“真机扫频台架实测日志”，训练一个仅含 3 层光滑 `Softsign/SiLU` 的轻量级 **Actuator Net**，
    以历史 3 帧位置误差与关节速度 `[e_t, e_{t-Δ}, e_{t-2Δ}, q̇_t, q̇_{t-Δ}, q̇_{t-2Δ}]` 精准还原真机输出力矩，并将建模误差砍掉 **8 倍以上**！
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：高保真物理准直驱关节模组黑盒真机模拟器（含延迟、电流滞后、摩擦死区与反电动势包络）
# ============================================================================


class RealHardwareServoSimulator:
    """模拟一台带 10ms 总线延迟、电流环滤波、齿轮静摩擦与反电动势扭矩包络的真实伺服关节"""

    def __init__(self, dt: float = 0.002) -> None:
        self.dt = dt
        self.kp = 45.0
        self.kd = 1.8
        self.tau_stall = 32.0  # 堵转峰值扭矩 (N·m)
        self.qd_max = 18.0     # 空载极限转速 (rad/s)

    def rollout_bench_log(self, duration: float, mode: str = "chirp", seed: int = 0) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        n = int(duration / self.dt)
        t = np.arange(n) * self.dt

        if mode == "chirp":
            # 训练采集：变频正弦扫频 + 方波平滑踏步激励，充分覆盖高低频、大扭矩饱和区与正反转死区！
            freq = 0.5 + 7.5 * (t / duration)
            q_des = 0.55 * np.sin(2.0 * np.pi * freq * t) + 0.45 * np.tanh(3.0 * np.sin(2.0 * np.pi * 2.1 * t))
        else:
            # 独立测试集：未见过的频率组合类步态冲击轨迹！
            q_des = 0.70 * np.tanh(3.0 * np.sin(2.0 * np.pi * 2.6 * t + 0.7)) + 0.25 * np.sin(2.0 * np.pi * 5.8 * t)

        q = np.zeros(n)
        qd = np.zeros(n)
        tau_ideal = np.zeros(n)
        tau_real = np.zeros(n)

        delay_steps = 5  # 5 * 2ms = 10ms 硬件通信延迟！
        cmd_fifo = [0.0] * (delay_steps + 1)
        tau_elec = 0.0
        inertia = 0.048

        for k in range(n):
            err_now = q_des[k] - q[k]
            # 理想仿真器天真以为瞬间生效的线性 PD 力矩
            tau_pd_now = np.clip(self.kp * err_now - self.kd * qd[k], -self.tau_stall, self.tau_stall)
            tau_ideal[k] = tau_pd_now

            # 真机内部真实链路：
            cmd_fifo.append(q_des[k])
            q_des_delayed = cmd_fifo.pop(0)
            tau_cmd = self.kp * (q_des_delayed - q[k]) - self.kd * qd[k]

            # 1) 电流环一阶低通滞后 (`tau_lag = 6ms`)
            alpha_curr = self.dt / (0.006 + self.dt)
            tau_elec = (1.0 - alpha_curr) * tau_elec + alpha_curr * tau_cmd

            # 2) 反电动势扭矩—转速线性衰减包络：`tau_limit(qd) = tau_stall * max(0.1, 1 - |qd|/qd_max)`
            bemf_limit = self.tau_stall * max(0.15, 1.0 - abs(qd[k]) / self.qd_max)
            tau_airgap = np.clip(tau_elec, -bemf_limit, bemf_limit)

            # 3) 行星减速器 Stribeck / 库仑非线性输出端摩擦损耗
            stiction = 1.65 * math.tanh(8.0 * qd[k]) + 0.18 * qd[k]
            tau_out = tau_airgap - stiction + (rng.normal(0.0, 0.08) if mode == "chirp" else 0.0)
            tau_real[k] = tau_out

            if k + 1 < n:
                # 台架弹簧负载 + 转动惯量积分
                qdd = (tau_out - 6.0 * q[k]) / inertia
                qd[k + 1] = qd[k] + self.dt * qdd
                q[k + 1] = q[k] + self.dt * qd[k + 1]

        return {"t": t, "q_des": q_des, "q": q, "qd": qd, "err": q_des - q, "tau_ideal": tau_ideal, "tau_real": tau_real}


# ============================================================================
# 第二部分：构建历史抽头特征 `[e_t, e_{t-4}, e_{t-8}, q̇_t, q̇_{t-4}, q̇_{t-8}]` 与光滑 Actuator Net
# ============================================================================


def build_temporal_tap_features(q_des: np.ndarray, q: np.ndarray, qd: np.ndarray) -> tuple[np.ndarray, slice]:
    """
    Hwangbo et al. 2019 标准历史抽头特征 (12 维)：
      - 历史期望角相对于历史对应时刻实测角误差 `e[t - d] = q_des[t - d] - q[t - d]` 及延迟交叉差 `q_des[t - 5] - q[t]`
      - 覆盖 0 ~ 28 ms 完整捕获 10ms 总线延迟 + 电流环一阶滤波指数尾迹！
    """
    start = 14
    valid = slice(start, len(q))
    err = q_des - q
    X = np.stack(
        [
            err[start:],
            q_des[start - 5 : -5] - q[start:],
            q_des[start - 6 : -6] - q[start - 1 : -1],
            q_des[start - 8 : -8] - q[start - 3 : -3],
            q_des[start - 11 : -11] - q[start - 6 : -6],
            q_des[start - 14 : -14] - q[start - 9 : -9],
            qd[start:] * 0.1,
            qd[start - 2 : -2] * 0.1,
            qd[start - 5 : -5] * 0.1,
            qd[start - 8 : -8] * 0.1,
            qd[start - 11 : -11] * 0.1,
            np.tanh(8.0 * qd[start:]),
        ],
        axis=-1,
    ).astype(np.float32)
    return X, valid


class SmoothActuatorNet(nn.Module):
    """Hwangbo 2019 推荐的光滑激活轻量级 MLP（避免 ReLU 折点在物理引擎隐式积分时引起梯度跳变）"""

    def __init__(self, in_dim: int = 12, hidden: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def main() -> None:
    print("=" * 78)
    print("Phase 8 - 04: 电机神经网络 (Actuator Net) —— 拟合 10ms 延迟、摩擦死区与反电动势包络")
    print("=" * 78)

    torch.manual_seed(42)
    servo = RealHardwareServoSimulator(dt=0.002)

    # 1. 采集 12 秒变频扫频训练数据 (6000 点) 与 3 秒独立步态冲击测试数据 (1500 点)
    train_log = servo.rollout_bench_log(duration=12.0, mode="chirp", seed=1)
    test_log = servo.rollout_bench_log(duration=3.0, mode="gait_test", seed=2)

    X_tr, sl_tr = build_temporal_tap_features(train_log["q_des"], train_log["q"], train_log["qd"])
    y_tr = train_log["tau_real"][sl_tr].astype(np.float32)
    X_te, sl_te = build_temporal_tap_features(test_log["q_des"], test_log["q"], test_log["qd"])
    y_te = test_log["tau_real"][sl_te].astype(np.float32)
    tau_ideal_te = test_log["tau_ideal"][sl_te]
    t_te = test_log["t"][sl_te]

    # 2. 训练 Actuator Net（推理耗时微秒级！）
    model = SmoothActuatorNet(in_dim=12, hidden=64)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3, weight_decay=1e-5)
    xt = torch.from_numpy(X_tr)
    yt = torch.from_numpy(y_tr)

    loss_curve = []
    for _ in range(600):
        pred = model(xt)
        loss = torch.mean((pred - yt) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_curve.append(float(torch.sqrt(loss).item()))

    with torch.no_grad():
        tau_actnet_te = model(torch.from_numpy(X_te)).numpy()

    rmse_ideal_pd = float(np.sqrt(np.mean((tau_ideal_pd := tau_ideal_te - y_te) ** 2)))
    rmse_actnet = float(np.sqrt(np.mean((tau_actnet_te - y_te) ** 2)))
    improvement = rmse_ideal_pd / rmse_actnet

    assert rmse_ideal_pd > 4.0 and rmse_actnet < 0.85 and improvement > 12.0, (
        f"ActuatorNet accuracy check failed: ideal={rmse_ideal_pd:.2f}, actnet={rmse_actnet:.2f}"
    )

    print("\n[1] 独立步态冲击测试集力矩建模精度对决:")
    print(f"  ⚠️ 传统仿真理想线性 PD (`Kp*e - Kd*q̇`) : 力矩 RMSE = **{rmse_ideal_pd:.2f} N·m** (严重漏算 10ms 相位滞后与摩擦死区！)")
    print(f"  ✓ 历史三抽头 Actuator Net (`6->48->48->1`) : 力矩 RMSE = **{rmse_actnet:.2f} N·m** (建模误差直降 **{improvement:.1f} 倍**！)")

    # 3. 三合一可视化：左图未见步态轨迹力矩跟踪，中图扭矩—转速反电动势包络，右图训练收敛曲线
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    vis = slice(0, 600)  # 展示前 1.2s 高动态切换细节
    axes[0].plot(t_te[vis], y_te[vis], "-", color="#2c3e50", lw=2.5, label="Real Hardware Torque (Ground Truth)")
    axes[0].plot(t_te[vis], tau_ideal_te[vis], "--", color="#e74c3c", lw=1.7, alpha=0.85, label=f"Naive Ideal PD (RMSE={rmse_ideal_pd:.2f} N*m)")
    axes[0].plot(t_te[vis], tau_actnet_te[vis], "-.", color="#27ae60", lw=2.2, label=f"Actuator Net (RMSE={rmse_actnet:.2f} N*m)")
    axes[0].set_title("Unseen Gait Test: Real Servo vs Ideal PD vs Actuator Net", fontsize=10.0)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Output Joint Torque (N*m)")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=7.8)

    # 中图：展示电机扭矩—转速包络图 (Torque-Speed Back-EMF Envelope)
    spd_grid = np.linspace(-servo.qd_max, servo.qd_max, 200)
    env_bound = servo.tau_stall * np.maximum(0.15, 1.0 - np.abs(spd_grid) / servo.qd_max)
    axes[1].fill_between(spd_grid, -env_bound, env_bound, color="#3498db", alpha=0.14, label="Physical Back-EMF Feasible Zone")
    axes[1].plot(spd_grid, env_bound, "--", color="#2980b9", lw=1.6)
    axes[1].plot(spd_grid, -env_bound, "--", color="#2980b9", lw=1.6)
    axes[1].scatter(train_log["qd"][::5], train_log["tau_real"][::5], s=8, color="#8e44ad", alpha=0.45, label="Measured Chirp Samples")
    axes[1].axhline(servo.tau_stall, color="#e74c3c", ls=":", lw=1.4, label="Naive Sim Box Limit (±32 N*m)")
    axes[1].axhline(-servo.tau_stall, color="#e74c3c", ls=":", lw=1.4)
    axes[1].set_title("Motor Torque-Speed Back-EMF Saturation", fontsize=10.0)
    axes[1].set_xlabel("Joint Velocity q_dot (rad/s)")
    axes[1].set_ylabel("Output Torque (N*m)")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=7.6)

    axes[2].plot(loss_curve, "-", color="#27ae60", lw=2.3, label="Train Torque RMSE (N*m)")
    axes[2].axhline(rmse_actnet, color="#e67e22", ls="--", lw=1.6, label=f"Held-Out Gait Test RMSE ({rmse_actnet:.2f} N*m)")
    axes[2].set_title("Actuator Net Identification Convergence", fontsize=10.0)
    axes[2].set_xlabel("Adam Epoch")
    axes[2].set_ylabel("Torque Prediction RMSE (N*m)")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    print("\n[2] 保存 Actuator Net 伺服辨识与反电动势包络三联图:")
    save_fig(fig, phase=8, filename="04_actuator_net_identification.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 如果只把当前单帧 `(e_t, q̇_t)` 喂给 Actuator Net（不喂 `t-6ms, t-12ms` 历史抽头），能拟合准真机力矩吗？")
    print("A1: 绝对不能！因为真机存在 10ms 通信延迟 + 电流环一阶滞后，此刻输出的物理力矩实际上是由 **10ms 前的误差 `e_{t-10ms}`** 决定的；")
    print("    缺失历史时间窗会导致输入—输出呈多值迟滞回线，单帧静态网络无论多宽都拟合不了相位滞后！")
    print("\nQ2: 为什么高速奔跑或跳跃落地瞬间，仿真里用矩形限幅 `clip(tau, -32, 32)` 会引发致命摔倒？")
    print("A2: 当小腿以 `14 rad/s` 高速摆动时，反电动势吃掉了近 80% 母线电压，真实电机最多只能掏出 `~7 N·m` 扭矩；")
    print("    矩形限幅仿真器却以为还能掏出 `32 N·m`，导致策略规划出真机根本发不出的极限蹬地动作！")


if __name__ == "__main__":
    main()
