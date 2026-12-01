"""
01 - 连续控制 MDP 工程规范：Welford 在线观测归一化、Tanh 雅可比修正与相对姿态 PD 动作空间
====================================================================================================

概念引入（为什么 90% 手写机器人 RL 训崩都死在环境封装层？）：
    把 Pendulum 代码搬到 7-DoF 机械臂或 12-DoF 四足机器人上时，最致命的三个工程细节是：
      1. **Welford 并行在线归一化 (`RunningMeanStd`)**：观测向量拼接了毫米级误差 (`1e-2 m`) 与百牛顿接触力 (`3e2 N`)，
         量级相差 4 个数量级且分布随训练剧烈漂移，必须在线合并批次均值/方差并裁剪至 `[-5, 5]`；
      2. **Tanh-Squashed Gaussian 无下溢对数概率**：当无界采样 `|u| > 10` 时，`log(1 - tanh(u)^2)` 在 float32 下直接变 `-inf/NaN`！
         工业级 SAC 必须使用恒等变换 `2 * (log(2) - u - softplus(-2u))`；
      3. **相对默认姿态偏移 + 高频 PD 降频封装 (`q_des = q_0 + σ_a * a_t`)**：策略在 50Hz 输出目标关节角偏移，
         底层 MuJoCo 在 500Hz 执行 10 步 `N_dec=10` PD 伺服，开局随机探索天然围绕安全站姿微幅摆动而非瘫软砸地！
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：Welford 并行在线观测归一化器 (RunningMeanStd)
# ============================================================================


class RunningMeanStd(nn.Module):
    """支持高并发批次 (B, D) 一键合并均值与方差的 Welford 在线标准化模块"""

    def __init__(self, shape: tuple[int, ...], clip: float = 5.0, eps: float = 1e-8) -> None:
        super().__init__()
        self.clip = clip
        self.eps = eps
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float64))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        x64 = x.double()
        batch_mean = x64.mean(dim=0)
        batch_var = x64.var(dim=0, unbiased=False)
        batch_count = float(x64.shape[0])

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot_count

        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot_count)
        self.count.copy_(tot_count)

    def forward(self, x: torch.Tensor, update: bool = True) -> torch.Tensor:
        if self.training and update:
            self.update(x)
        norm_x = (x - self.mean.float()) / torch.sqrt(self.var.float() + self.eps)
        return torch.clamp(norm_x, -self.clip, self.clip)


# ============================================================================
# 第二部分：数值稳定 Tanh-Squashed Gaussian 动作分布（精确雅可比修正 vs 朴素下溢版）
# ============================================================================


def squashed_gaussian_log_prob_naive(u: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """❌ 新手易错写法：`1 - tanh(u)^2` 在 float32 `|u| > 10` 时下溢成 0，导致 `log(0) = -inf`！"""
    std = log_std.exp()
    base_lp = -0.5 * (((u - mu) / std).pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
    a = torch.tanh(u)
    return (base_lp - torch.log(1.0 - a.pow(2))).sum(dim=-1)


def squashed_gaussian_log_prob_stable(u: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """✅ 工业级零下溢恒等式：`log(1 - tanh^2(u)) = 2 * (log(2) - u - softplus(-2u))`"""
    std = log_std.exp()
    base_lp = -0.5 * (((u - mu) / std).pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
    log_abs_det_jac = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
    return (base_lp - log_abs_det_jac).sum(dim=-1)


# ============================================================================
# 第三部分：MuJoCo 2-DoF 竖直重力机械臂 —— 裸力矩直驱 vs 相对默认姿态高频 PD 动作空间
# ============================================================================

VERTICAL_ARM_XML = """
<mujoco model="vertical_gravity_arm">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <worldbody>
    <body name="link1" pos="0 0 0.55">
      <joint name="shoulder" type="hinge" axis="0 1 0" range="-2.6 2.6" damping="0.35" armature="0.02"/>
      <geom type="capsule" fromto="0 0 0 0.28 0 0" size="0.022" mass="1.4"/>
      <body name="link2" pos="0.28 0 0">
        <joint name="elbow" type="hinge" axis="0 1 0" range="-2.6 2.6" damping="0.25" armature="0.015"/>
        <geom type="capsule" fromto="0 0 0 0.24 0 0" size="0.018" mass="1.0"/>
        <site name="ee" pos="0.24 0 0" size="0.01"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="shoulder" ctrlrange="-35 35"/>
    <motor name="m2" joint="elbow" ctrlrange="-35 35"/>
  </actuator>
</mujoco>
"""


class ArmActionSpaceEnv(gym.Env):
    """对比 `raw_torque`（裸力矩直驱）与 `pd_residual`（相对默认姿态 + 10x 高频 PD 伺服）探索行为"""

    def __init__(self, mode: str = "pd_residual", decimation: int = 10) -> None:
        super().__init__()
        assert mode in ("raw_torque", "pd_residual")
        self.mode = mode
        self.decimation = decimation
        self.model = mujoco.MjModel.from_xml_string(VERTICAL_ARM_XML)
        self.data = mujoco.MjData(self.model)
        self.ee_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee")

        # 默认工作站姿：大臂微抬 q0 = [-0.45, 0.90] rad，末端处于工作空间黄金中心！
        self.q_default = np.array([-0.45, 0.90], dtype=np.float64)
        self.action_scale = 0.45  # rad
        self.kp = np.array([55.0, 40.0])
        self.kd = np.array([4.5, 3.2])

        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(7,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.q_default
        mujoco.mj_forward(self.model, self.data)
        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        # 故意构造尺度悬殊的异构观测：[q (rad), qvel*10 (rad/s), ee_err_mm (mm 尺度), actuator_force*5 (N·m)]
        ee_pos = self.data.site_xpos[self.ee_id]
        target = np.array([0.42, 0.0, 0.58])
        return np.concatenate(
            [
                self.data.qpos,
                self.data.qvel,
                (ee_pos - target) * 1e-1,  # 精细误差 ~1e-2
            ]
        ).astype(np.float32)

    def step(self, action: np.ndarray):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        for _ in range(self.decimation):
            if self.mode == "raw_torque":
                tau = 35.0 * a
            else:
                q_des = self.q_default + self.action_scale * a
                # 500Hz 高频关节 PD 阻尼伺服自动抵抗重力下坠与高频振荡！
                tau = self.kp * (q_des - self.data.qpos) - self.kd * self.data.qvel
            self.data.ctrl[:] = np.clip(tau, -35.0, 35.0)
            mujoco.mj_step(self.model, self.data)

        obs = self._get_obs()
        ee_pos = self.data.site_xpos[self.ee_id].copy()
        return obs, 0.0, False, False, {"ee_pos": ee_pos, "qvel_norm": float(np.linalg.norm(self.data.qvel))}


def main() -> None:
    print("=" * 78)
    print("Phase 7 - 01: 连续控制 MDP 规范 —— RunningMeanStd、Tanh 雅可比与 PD 残差动作空间")
    print("=" * 78)

    # 1. 验证 Welford 分块流式更新与全量一次性计算的数学等价性
    torch.manual_seed(42)
    rms = RunningMeanStd(shape=(4,))
    stream_batches = [
        torch.randn(128, 4) * torch.tensor([0.005, 1.2, 25.0, 280.0]) + torch.tensor([0.01, -0.5, 4.0, 120.0])
        for _ in range(15)
    ]
    for b in stream_batches:
        _ = rms(b, update=True)

    all_data = torch.cat(stream_batches, dim=0)
    exact_mean = all_data.double().mean(dim=0)
    exact_var = all_data.double().var(dim=0, unbiased=False)
    assert torch.allclose(rms.mean, exact_mean, rtol=1e-4, atol=1e-4)
    assert torch.allclose(rms.var, exact_var, rtol=1e-3, atol=1e-3)

    normed = rms(all_data, update=False)
    assert torch.allclose(normed.mean(dim=0), torch.zeros(4), atol=0.05)
    assert torch.allclose(normed.std(dim=0), torch.ones(4), atol=0.05)

    # 注入极端物理穿模离群值 (1e5)，验证 [-5, 5] 安全护栏截断
    spike = torch.tensor([[0.01, -0.5, 1e5, -1e5]], dtype=torch.float32)
    normed_spike = rms(spike, update=False)
    assert float(normed_spike.abs().max()) <= 5.0

    print("\n[1] Welford RunningMeanStd 分块流式精度校验:")
    print(f"  ✓ 原始异构维度标准差跨度 : {all_data.std(dim=0).numpy().round(4)} (最大/最小相差 >50000 倍！)")
    print(f"  ✓ 归一化后各维标准差     : {normed.std(dim=0).numpy().round(4)} | 穿模异常值截断上限 = {float(normed_spike.abs().max()):.1f}")

    # 2. 验证 Tanh-Squashed Gaussian 雅可比修正与 float32 极端尾部稳定性
    u_grid = torch.linspace(-16.0, 16.0, 500, dtype=torch.float32).unsqueeze(-1)
    mu_zero = torch.zeros_like(u_grid)
    log_std_zero = torch.zeros_like(u_grid)

    lp_naive = squashed_gaussian_log_prob_naive(u_grid, mu_zero, log_std_zero)
    lp_stable = squashed_gaussian_log_prob_stable(u_grid, mu_zero, log_std_zero)
    u64 = u_grid.double()
    lp_fp64_gt = (
        -0.5 * (u64.pow(2) + math.log(2.0 * math.pi)) - 2.0 * (math.log(2.0) - u64 - F.softplus(-2.0 * u64))
    ).squeeze(-1)

    assert not torch.isfinite(lp_naive).all(), "Naive float32 formula must overflow to inf at |u| > 10!"
    assert torch.isfinite(lp_stable).all(), "Stable softplus formula must never produce inf/NaN!"
    assert float((lp_stable.double() - lp_fp64_gt).abs().max()) < 1e-5

    # 验证归一化概率密度积分为 1：∫ p_A(a) da = ∫ p_U(u) du = 1
    du = float(u_grid[1, 0] - u_grid[0, 0])
    a_grid = torch.tanh(u64.squeeze(-1))
    da_du = 1.0 - a_grid.pow(2)
    integral_pa = float((lp_stable.double().exp() * da_du * du).sum())
    assert abs(integral_pa - 1.0) < 1e-3

    print("\n[2] Tanh-Squashed Gaussian 对数概率数值稳定性校验:")
    print(f"  ⚠️ 朴素 `log(1 - tanh^2(u))` 在 |u|>10 出现非有限值数量 : {int((~torch.isfinite(lp_naive)).sum())} / 500 (直接炸毁 SAC 梯度！)")
    print(f"  ✓ Softplus 恒等式与 FP64 真值最大误差 : {float((lp_stable.double() - lp_fp64_gt).abs().max()):.2e} | 密度积分 ∫π(a)da = {integral_pa:.5f}")

    # 3. 对比高斯随机探索下：`raw_torque` 瘫软乱甩 vs `pd_residual` 安全覆盖工作空间
    rng = np.random.default_rng(7)
    env_raw = ArmActionSpaceEnv(mode="raw_torque")
    env_pd = ArmActionSpaceEnv(mode="pd_residual")
    env_raw.reset()
    env_pd.reset()

    ee_raw, ee_pd, qvel_raw, qvel_pd = [], [], [], []
    for _ in range(120):
        act = np.tanh(rng.normal(0.0, 0.65, size=2))
        _, _, _, _, info_r = env_raw.step(act)
        _, _, _, _, info_p = env_pd.step(act)
        ee_raw.append(info_r["ee_pos"][[0, 2]])
        ee_pd.append(info_p["ee_pos"][[0, 2]])
        qvel_raw.append(info_r["qvel_norm"])
        qvel_pd.append(info_p["qvel_norm"])

    ee_raw_arr = np.array(ee_raw)
    ee_pd_arr = np.array(ee_pd)
    spread_raw = float(np.std(ee_raw_arr, axis=0).mean())
    spread_pd = float(np.std(ee_pd_arr, axis=0).mean())
    assert spread_raw > 2.2 * spread_pd and np.max(qvel_raw) > 2.2 * np.max(qvel_pd)

    print("\n[3] 初始高斯随机策略探索质量对比 (50Hz 策略 + 500Hz 物理):")
    print(f"  ⚠️ 裸力矩直驱 (`raw_torque`)  : 失控甩臂撞限位 (位置发散度 = {spread_raw:.3f} m | 峰值角速度 = {np.max(qvel_raw):.2f} rad/s)")
    print(f"  ✓ 默认姿态 PD (`pd_residual`) : 围绕黄金工作区稳健探索 (发散度 = {spread_pd:.3f} m | 峰值角速度 = {np.max(qvel_pd):.2f} rad/s)")

    # 4. 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9))

    dims = ["Fine Err (m)", "Joint Pos (rad)", "Joint Vel (rad/s)", "Contact Force (N)"]
    x_idx = np.arange(4)
    axes[0].bar(x_idx - 0.18, np.log10(all_data.std(dim=0).numpy() + 1e-12), width=0.35, color="#e74c3c", label="Raw Obs log10(Std)")
    axes[0].bar(x_idx + 0.18, np.log10(normed.std(dim=0).numpy() + 1e-12), width=0.35, color="#27ae60", label="RunningMeanStd log10(Std)")
    axes[0].set_xticks(x_idx, dims, rotation=14, fontsize=8.5)
    axes[0].set_title("RunningMeanStd Scale Equalization", fontsize=10.5)
    axes[0].set_ylabel("log10(Standard Deviation)")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(fontsize=8.2)

    u_np = u_grid.squeeze(-1).numpy()
    axes[1].plot(u_np, lp_stable.numpy(), "-", color="#2980b9", lw=2.5, label="Stable Softplus Formula (Exact)")
    finite_mask = torch.isfinite(lp_naive).numpy()
    axes[1].plot(u_np[finite_mask], lp_naive.numpy()[finite_mask], "--", color="#e67e22", lw=2.0, label="Naive log(1 - tanh^2(u))")
    axes[1].axvspan(9.5, 16.0, color="#e74c3c", alpha=0.15, label="Float32 Underflow -> Inf Zone!")
    axes[1].axvspan(-16.0, -9.5, color="#e74c3c", alpha=0.15)
    axes[1].set_title("Tanh-Squashed Gaussian Log-Prob Stability", fontsize=10.5)
    axes[1].set_xlabel("Pre-Squash Sample u")
    axes[1].set_ylabel("log pi(a | s)")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="lower center", fontsize=8.0)

    axes[2].plot(ee_raw_arr[:, 0], ee_raw_arr[:, 1], "o-", color="#e74c3c", ms=3.2, lw=1.2, alpha=0.75, label="Raw Torque Exploration (Collapses Down!)")
    axes[2].plot(ee_pd_arr[:, 0], ee_pd_arr[:, 1], "o-", color="#27ae60", ms=3.5, lw=1.5, alpha=0.85, label="PD Residual q0 + sigma*a (Centered!)")
    axes[2].scatter([0.42], [0.58], marker="*", s=220, color="#f1c40f", edgecolors="black", zorder=6, label="Workspace Goal")
    axes[2].set_title("Initial Exploration: Raw Torque vs PD Residual", fontsize=10.5)
    axes[2].set_xlabel("End-Effector X (m)")
    axes[2].set_ylabel("End-Effector Z Height (m)")
    axes[2].set_aspect("equal")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="lower left", fontsize=7.8)

    fig.tight_layout()
    print("\n[4] 保存连续控制 MDP 工程规范三合一图:")
    save_fig(fig, phase=7, filename="01_continuous_mdp_engineering.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 在评估 (eval) 或真机部署阶段，RunningMeanStd 的 `update` 开关应该设为什么？如果忘记关掉会怎样？")
    print("A1: 必须强制设 `update=False` 冻结统计量！如果在真机悬停在单一目标点时继续更新，`var` 会迅速坍缩趋近 0，")
    print("    微小传感器底噪被除以 `1e-4` 瞬间放大成 ±5 满幅极值，引发机械臂剧烈发散抽搐！")
    print("\nQ2: 为什么 PPO 通常用无界对角高斯 + 环境侧 clip，而 SAC 必须严格使用 Tanh-Squashed Gaussian + 雅可比修正？")
    print("A2: SAC 的核心驱动力是最大熵目标 `Q(s,a) - α log π(a|s)`；若不做 Tanh 压缩与雅可比行列式修正，")
    print("    Actor 只要把高斯均值推到 `±1000` 并撑大方差就能白嫖无穷大策略熵，彻底欺骗最大熵优化器！")


if __name__ == "__main__":
    main()
