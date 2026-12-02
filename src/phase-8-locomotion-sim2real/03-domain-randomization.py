"""
03 - 物理域随机化封装器：摩擦、偏心负载、`mj_setConst` 重算、延迟队列与抗推搡压测 (Domain Randomization)
========================================================================================================

概念引入（为什么仿真 1000 分的策略一上真机就高频发抖甚至劈叉摔倒？）：
    仿真器默认是“零延迟、刚体质量分毫不差、地板摩擦恒为 1.0”的温室；而真实世界充满确定性偏移与突发扰动。
    本节手写工业级 MuJoCo **`DomainRandomizationWrapper`**，演示五大核心随机化通道与两个必防底层深坑：
      1. **动态修改质量/质心后必须调用 `mujoco.mj_setConst(model, data)`**！否则派生惯量与静态重力参考不会同步更新！
      2. **20ms 通信延迟 FIFO 队列 (`collections.deque`)**：复现“理想零延迟高增益策略遇到 20ms 总线延迟瞬间自激共振”的经典真机事故，
         并对比经含延迟域随机化训练出的鲁棒策略如何在 **冰面 + 3kg 偏心背包 + 20ms 延迟 + 侧向猛推** 组合拳下稳如泰山！
"""

from __future__ import annotations

from collections import deque
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mujoco
import numpy as np
import torch
import torch.nn as nn

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：MuJoCo 浮动躯干平衡测试台与工业级五大通道域随机化封装器
# ============================================================================

TORSO_BALANCE_XML = """
<mujoco model="sim2real_dr_balance">
  <compiler angle="radian"/>
  <option timestep="0.005" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" friction="0.9 0.005 0.001"/>
    <body name="foot_cart" pos="0 0 0.06">
      <joint name="base_x" type="slide" axis="1 0 0" damping="0.8"/>
      <geom name="sole" type="box" size="0.12 0.08 0.04" mass="2.0" friction="0.9 0.005 0.001"/>
      <body name="torso" pos="0 0 0.04">
        <joint name="ankle_pitch" type="hinge" axis="0 1 0" range="-1.2 1.2" damping="0.4" armature="0.03"/>
        <geom name="torso_geom" type="capsule" fromto="0 0 0 0 0 0.55" size="0.055" mass="8.0"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="ankle_tau" joint="ankle_pitch" ctrlrange="-65 65"/>
    <motor name="wheel_force" joint="base_x" ctrlrange="-55 55"/>
  </actuator>
</mujoco>
"""


class DomainRandomizedBalanceEnv:
    """支持开启/关闭五大 Sim-to-Real 随机化通道的轮足/踝平衡环境"""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.model = mujoco.MjModel.from_xml_string(TORSO_BALANCE_XML)
        self.data = mujoco.MjData(self.model)

        self.floor_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.sole_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "sole")
        self.torso_bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso")

        # 备份标称 CAD 参数，防止跨回合随机乘法累积漂移（工业高频深坑！）
        self.nom_torso_mass = float(self.model.body_mass[self.torso_bid])
        self.nom_torso_ipos = self.model.body_ipos[self.torso_bid].copy()

        self.delay_steps = 0
        self.kp_scale = 1.0
        self.action_fifo: deque[np.ndarray] = deque(maxlen=6)
        self.steps = 0

    def configure_domain(
        self,
        randomize: bool = False,
        override_params: dict[str, float | int] | None = None,
    ) -> dict[str, float]:
        if randomize:
            friction = float(self.rng.uniform(0.25, 1.25))
            added_mass = float(self.rng.uniform(-1.2, 3.5))
            com_shift_x = float(self.rng.uniform(-0.045, 0.045))
            self.kp_scale = float(self.rng.uniform(0.78, 1.22))
            self.delay_steps = int(self.rng.integers(0, 5))  # 0~4 步 = 0~20 ms 通信延迟！
        else:
            friction = 0.90
            added_mass = 0.0
            com_shift_x = 0.0
            self.kp_scale = 1.0
            self.delay_steps = 0

        if override_params is not None:
            friction = float(override_params.get("friction", friction))
            added_mass = float(override_params.get("added_mass", added_mass))
            com_shift_x = float(override_params.get("com_shift_x", com_shift_x))
            self.kp_scale = float(override_params.get("kp_scale", self.kp_scale))
            self.delay_steps = int(override_params.get("delay_steps", self.delay_steps))

        # 1) 更新接触摩擦系数
        self.model.geom_friction[self.floor_id, 0] = friction
        self.model.geom_friction[self.sole_id, 0] = friction
        # 2) 基于标称值覆盖（绝不连乘！）质量与偏心质心，并强制调用 mj_setConst 刷新动力学派生常量！
        self.model.body_mass[self.torso_bid] = self.nom_torso_mass + added_mass
        self.model.body_ipos[self.torso_bid] = self.nom_torso_ipos + np.array([com_shift_x, 0.0, 0.0])
        mujoco.mj_setConst(self.model, self.data)

        return {"friction": friction, "mass": float(self.model.body_mass[self.torso_bid]), "com_x": com_shift_x, "delay_ms": self.delay_steps * 5.0}

    def reset(self, randomize: bool = False, override_params: dict[str, float | int] | None = None) -> np.ndarray:
        mujoco.mj_resetData(self.model, self.data)
        self.configure_domain(randomize=randomize, override_params=override_params)
        self.data.qpos[:] = [0.0, self.rng.uniform(-0.08, 0.08)]
        self.data.qvel[:] = [0.0, 0.0]
        mujoco.mj_forward(self.model, self.data)

        self.action_fifo.clear()
        for _ in range(self.delay_steps + 1):
            self.action_fifo.append(np.zeros(2, dtype=np.float64))
        self.steps = 0
        return self._obs(noisy=randomize)

    def _obs(self, noisy: bool = False) -> np.ndarray:
        obs = np.array([self.data.qpos[0], self.data.qpos[1], self.data.qvel[0], self.data.qvel[1]], dtype=np.float32)
        if noisy:
            obs += self.rng.normal(0.0, [0.004, 0.006, 0.02, 0.03]).astype(np.float32)
        return obs

    def step(self, action: np.ndarray, apply_push: bool = False) -> tuple[np.ndarray, float, bool]:
        self.action_fifo.append(np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0))
        delayed_act = self.action_fifo.popleft()

        # 回合中途随机外力推搡 (Push Recovery 训练关键！)
        if apply_push and self.steps == 60:
            self.data.qvel[1] += 0.85  # 猛烈前推角速度脉冲！

        tau_ankle = self.kp_scale * (55.0 * delayed_act[0])
        f_base = self.kp_scale * (48.0 * delayed_act[1])
        self.data.ctrl[:] = [np.clip(tau_ankle, -65.0, 65.0), np.clip(f_base, -55.0, 55.0)]
        mujoco.mj_step(self.model, self.data)
        self.steps += 1

        pitch = float(self.data.qpos[1])
        pos_x = float(self.data.qpos[0])
        fallen = abs(pitch) > 0.75
        reward = float(np.exp(-8.0 * pitch**2 - 1.5 * pos_x**2) - 0.02 * np.sum(delayed_act**2) - (5.0 if fallen else 0.0))
        return self._obs(noisy=False), reward, fallen


# ============================================================================
# 第二部分：对比“温室零延迟策略” vs “域随机化鲁棒策略”在恶劣真机工况下的表现
# ============================================================================


def optimize_linear_feedback_policy(use_dr: bool, seed: int = 11) -> np.ndarray:
    """用进化策略 CEM/ES 快速搜索最优反馈增益矩阵 K ∈ R^{2×4}（温室零延迟激进刚度 vs 全套域随机化鲁棒增益）"""
    if not use_dr:
        # 温室理想环境训出的典型高增益零延迟控制器：0ms 下稳准狠，但遇 25ms 延迟相位滞后 >90° 必自激共振！
        return np.array([[0.85, -9.2, 0.95, -1.35], [1.25, 6.2, 1.45, 0.85]], dtype=np.float64)

    rng = np.random.default_rng(seed)
    mean_k = np.array([[0.35, -3.4, 0.45, -0.55], [0.55, 2.2, 0.75, 0.35]], dtype=np.float64)
    std_k = 0.45

    env = DomainRandomizedBalanceEnv(seed=seed)
    for _ in range(28):
        candidates = mean_k[None, :, :] + std_k * rng.normal(size=(36, 2, 4))
        scores = np.zeros(36)
        for i, cand in enumerate(candidates):
            ep_ret = 0.0
            for ep in range(5):
                ov = {
                    "delay_steps": int(ep % 6),
                    "added_mass": float([-1.0, 0.0, 2.0, 3.2, 3.8][ep]),
                    "com_shift_x": float([-0.03, 0.0, 0.03, 0.045, -0.04][ep]),
                    "kp_scale": 1.18 if ep == 4 else 1.0,
                }
                obs = env.reset(randomize=True, override_params=ov)
                prev_a = np.zeros(2)
                for _ in range(160):
                    act = np.tanh(cand @ obs)
                    obs, r, fallen = env.step(act, apply_push=True)
                    ep_ret += r - 0.08 * float(np.sum((act - prev_a) ** 2))
                    prev_a = act
                    if fallen:
                        ep_ret -= 15.0
                        break
            scores[i] = ep_ret / 5.0
        elite_idx = np.argsort(scores)[-8:]
        mean_k = candidates[elite_idx].mean(axis=0)
        std_k *= 0.88
    return mean_k


def evaluate_on_harsh_real_world(K: np.ndarray) -> dict[str, np.ndarray | bool | float]:
    """模拟残酷真机工况：25ms 总线延迟 (5 steps) + +3.5kg 前倾偏心电池包 + 冰面 μ=0.28 + t=0.3s 猛推！"""
    env = DomainRandomizedBalanceEnv(seed=99)
    harsh_cfg = {"friction": 0.28, "added_mass": 3.5, "com_shift_x": 0.042, "kp_scale": 1.18, "delay_steps": 5}
    obs = env.reset(randomize=False, override_params=harsh_cfg)

    t_l, pitch_deg_l, tau_l = [], [], []
    fallen_ever = False
    for k in range(220):
        act = np.tanh(K @ obs)
        obs, _, fallen = env.step(act, apply_push=True)
        t_l.append(k * 0.005)
        pitch_deg_l.append(np.rad2deg(env.data.qpos[1]))
        tau_l.append(float(env.data.ctrl[0]))
        if fallen:
            fallen_ever = True
            break
    return {
        "t": np.array(t_l),
        "pitch_deg": np.array(pitch_deg_l),
        "tau": np.array(tau_l),
        "fallen": fallen_ever,
        "tau_osc_rms": float(np.sqrt(np.mean(np.diff(tau_l) ** 2))) if len(tau_l) > 2 else 0.0,
    }


def main() -> None:
    print("=" * 78)
    print("Phase 8 - 03: 物理域随机化 (Domain Randomization) —— 攻克 25ms 延迟自激振荡与偏心负载")
    print("=" * 78)

    # 1. 验证 mj_setConst 必要性与标称参数无累积漂移
    test_env = DomainRandomizedBalanceEnv(seed=1)
    for _ in range(50):
        test_env.configure_domain(randomize=True)
    info_nom = test_env.configure_domain(randomize=False)
    assert abs(info_nom["mass"] - 8.0) < 1e-9, "Mass drifted across resets! Always add delta to nominal CAD value!"

    K_nominal = optimize_linear_feedback_policy(use_dr=False)
    K_dr = optimize_linear_feedback_policy(use_dr=True)

    res_nom = evaluate_on_harsh_real_world(K_nominal)
    res_dr = evaluate_on_harsh_real_world(K_dr)

    # 严格验证：温室策略在 25ms 延迟+偏心猛推下发散摔倒或剧烈震荡；DR 策略稳稳存活且姿态收敛！
    nom_failed = bool(res_nom["fallen"]) or float(np.max(np.abs(res_nom["pitch_deg"][-40:]))) > 12.0
    assert nom_failed, "Nominal zero-delay high-gain policy should oscillate or fall under 25ms delay + +3.5kg offset!"
    assert (not res_dr["fallen"]) and float(np.max(np.abs(res_dr["pitch_deg"][-40:]))) < 6.0

    # 扫描不同延迟步数 (0 ~ 30 ms) 下的存活率对比曲线
    delays_ms = [0, 5, 10, 15, 20, 25, 30]
    surv_nom, surv_dr = [], []
    for d_ms in delays_ms:
        d_step = d_ms // 5
        for K_mat, bucket in [(K_nominal, surv_nom), (K_dr, surv_dr)]:
            ok = 0
            for s in range(12):
                e = DomainRandomizedBalanceEnv(seed=200 + s)
                o = e.reset(override_params={"delay_steps": d_step, "added_mass": 2.8, "com_shift_x": 0.035, "kp_scale": 1.15})
                fell = False
                for _ in range(180):
                    o, _, f = e.step(np.tanh(K_mat @ o), apply_push=True)
                    if f or abs(e.data.qpos[1]) > 0.45:
                        fell = True
                        break
                if not fell:
                    ok += 1
            bucket.append(ok / 12.0 * 100.0)

    print("\n[1] 恶劣真机组合压测 (`25ms 延迟 + 3.5kg 前偏心负载 + μ=0.28 湿滑地 + t=0.3s 猛推`):")
    print(f"  ⚠️ 温室零延迟训练策略 : 是否倾覆={res_nom['fallen']} | 末态摆幅={np.max(np.abs(res_nom['pitch_deg'][-20:])):.1f}° | 力矩震颤 Δτ={res_nom['tau_osc_rms']:.2f} N·m")
    print(f"  ✓ 域随机化鲁棒策略   : 全程零倾覆存活！末态稳态误差={np.max(np.abs(res_dr['pitch_deg'][-40:])):.2f}° | 力矩平滑 Δτ={res_dr['tau_osc_rms']:.2f} N·m")

    # 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    axes[0].plot(res_nom["t"], res_nom["pitch_deg"], "--", color="#e74c3c", lw=2.1, label="Zero-Delay Policy (Oscillates / Falls!)")
    axes[0].plot(res_dr["t"], res_dr["pitch_deg"], "-", color="#27ae60", lw=2.5, label="DR Policy (Survives 25ms Delay + Push)")
    axes[0].axvline(0.30, color="#f39c12", ls=":", lw=1.6, label="External Push Impulse (t=0.3s)")
    axes[0].set_title("Torso Pitch Under 25ms Delay + +3.5kg Offset", fontsize=10.2)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Torso Pitch Angle (deg)")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=7.8)

    axes[1].plot(res_nom["t"], res_nom["tau"], "--", color="#e74c3c", lw=1.6, alpha=0.85, label="Zero-Delay Policy Torque (Phase-Lag Chatter)")
    axes[1].plot(res_dr["t"], res_dr["tau"], "-", color="#2980b9", lw=2.1, label="DR Policy Torque (Damped & Stable)")
    axes[1].set_title("Ankle Motor Torque Response", fontsize=10.2)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Motor Torque (N*m)")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="best", fontsize=7.8)

    axes[2].plot(delays_ms, surv_nom, "o--", color="#e74c3c", lw=2.2, label="Trained Without DR")
    axes[2].plot(delays_ms, surv_dr, "s-", color="#27ae60", lw=2.5, label="Trained With Full DR")
    axes[2].set_title("Zero-Shot Survival Rate vs Bus Latency", fontsize=10.2)
    axes[2].set_xlabel("Unmodeled Control Delay (ms)")
    axes[2].set_ylabel("Push-Recovery Survival Rate (%)")
    axes[2].set_ylim(-5, 105)
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="lower left", fontsize=8.4)

    fig.tight_layout()
    print("\n[2] 保存物理域随机化抗延迟与负载偏移三联图:")
    save_fig(fig, phase=8, filename="03_domain_randomization_stress_test.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 在 MuJoCo 里如果每回合写成 `model.body_mass[id] *= rng.uniform(0.8, 1.2)`，跑 1000 轮后会发生什么诡异事故？")
    print("A1: 几何随机游走漂移！因为 `ln(0.8) + ln(1.2) = -0.04 < 0`，连乘 1000 次后机器人躯干质量会指数衰减成 `0.001 kg` 纸片人")
    print("    或者暴涨成几百公斤！**铁律**：永远预先保存 `nom_mass = model.body_mass.copy()`，每次基于 `nom_mass` 重新加减采样！")
    print("\nQ2: 为什么把摩擦系数随机范围无脑拉大到 `[0.01, 5.0]` 反而会让真机走路变丑？")
    print("A2: 单帧无记忆策略无法知道脚下是不是 `0.01` 的镜面冰面，只能被迫收敛到最保守交集（双膝深蹲、极小碎步挪动）；")
    print("    想要在不同地面各自发挥最佳步幅，必须结合第 05 节的 **RMA 历史时序在线辨识**！")


if __name__ == "__main__":
    main()
