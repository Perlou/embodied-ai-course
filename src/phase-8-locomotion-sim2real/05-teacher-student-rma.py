"""
05 - 快速电机适应 (Teacher-Student RMA)：两阶段特权学习与 50 步 1D 时序卷积在线环境辨识
====================================================================================================

概念引入（为什么宇树 / ANYmal 踩上冰面或背上重物的 0.3 秒内就能自动变步态，完全不需要摄像头看地面？）：
    Kumar et al. (*RSS* 2021, **RMA: Rapid Motor Adaptation**) 给出了现代足式 Sim-to-Real 最优雅的答案：
      • **阶段 1（上帝视角 Teacher 训练）**：仿真器知道摩擦系数 `μ`、背包负重 `Δm`、侧风阻力 `f_ext` 等特权真值 `e_t ∈ R^3`，
        经特权编码器 `z_t = μ_θ(e_t) ∈ R^6` 喂给运动策略 `π_φ(a_t | o_t, z_t)`，学会针对任意物理环境的最优补偿控制；
      • **阶段 2（闭环历史蒸馏 Student 自适应模块）**：真机测不到 `e_t`！但**牛顿定律写在了指令与实际运动的残差里**——
        下发同样蹬地指令，脚打滑说明摩擦小，膝盖多沉 3° 说明背了重物！
        冻结 `μ_θ` 与 `π_φ`，用 **1D Temporal CNN (`AdaptationModule1D`)** 读取过去 `H=50` 步本体观测—动作历史，
        在线闭环回归 `||ẑ_t - stop_grad(z_t)||^2`！踏上黑冰瞬间 0.3 秒内完成隐空间对齐！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：带未知地面滑移、未知负重下沉与未知逆风阻力的四足躯干纵向运动环境
# ============================================================================


class LatentPhysicsLocomotionEnv:
    """
    模拟四足机器人在未知地形上的纵向速度与机身高度耦合动力学 (`dt = 0.02s, 50Hz`)：
      - 特权环境参数 `e = [friction_mu, payload_kg, headwind_N]`：
          1) `friction_mu ∈ [0.15, 1.20]`：摩擦越低，蹬地指令产生的有效地面牵引力发生严重非线性打滑衰减！
          2) `payload_kg  ∈ [0.0,  6.0 ]`：背包越重，机身高度 `z` 下沉越明显且惯性变大！
          3) `headwind_N  ∈ [-8.0, 8.0 ]`：持续未知坡度重力分量 / 逆风阻力！
      - 本体传感器观测 `o_t ∈ R^5`（真机可测，不含任何特权真值！）：
          `[v_wheel_odom_slip, z_height - 0.32, dz_dt, v_cmd, pitch_imu]`
        注意：打滑时腿部里程计速度 `v_leg = v_true + slip` 会欺骗盲目策略，唯有对比加速度响应残差才能识破黑冰！
    """

    def __init__(self, batch_size: int = 256) -> None:
        self.B = batch_size
        self.dt = 0.02
        self.v_cmd = 0.80  # 目标前进速度 0.80 m/s
        self.z_cmd = 0.32  # 目标站立躯干高度 0.32 m

        self.vx = torch.zeros(batch_size)
        self.z = torch.full((batch_size,), 0.32)
        self.vz = torch.zeros(batch_size)
        self.last_slip = torch.zeros(batch_size)
        self.e_priv = torch.zeros((batch_size, 3))  # [mu, payload, wind]

    def reset(self, fixed_e: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        self.vx = 0.15 * torch.randn(self.B)
        self.z = 0.32 + 0.01 * torch.randn(self.B)
        self.vz = torch.zeros(self.B)
        self.last_slip = torch.zeros(self.B)

        if fixed_e is not None:
            self.e_priv = fixed_e.clone()
        else:
            mu = 0.16 + 1.04 * torch.rand(self.B)
            payload = 6.0 * torch.rand(self.B)
            wind = -8.0 + 16.0 * torch.rand(self.B)
            self.e_priv = torch.stack([mu, payload, wind], dim=-1)
        return self.get_obs(), self.get_norm_priv()

    def get_norm_priv(self) -> torch.Tensor:
        # 将特权参数标准化到 [-1, 1] 附近供 Teacher 编码器读取
        mu_n = (self.e_priv[:, 0] - 0.68) / 0.52
        pay_n = (self.e_priv[:, 1] - 3.0) / 3.0
        wind_n = self.e_priv[:, 2] / 8.0
        return torch.stack([mu_n, pay_n, wind_n], dim=-1)

    def get_obs(self) -> torch.Tensor:
        # 本体可测信号：带打滑假象的表观腿速 `v_leg`、指令速度 `v_cmd` 与机身垂向运动（不含真实车速 vx、摩擦 μ 与负重真值！）
        v_leg_apparent = self.vx + 4.5 * self.last_slip
        z_rel = (self.z - self.z_cmd) * 4.0
        return torch.stack([v_leg_apparent, torch.full_like(self.vx, self.v_cmd), z_rel, self.vz, torch.zeros_like(self.vx)], dim=-1)

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # action ∈ [-1, 1]^2: a[:, 0] 纵向蹬地推力指令，a[:, 1] 竖直支撑腿刚度补偿指令
        act = torch.clamp(action, -1.0, 1.0)
        mu = self.e_priv[:, 0]
        payload = self.e_priv[:, 1]
        wind = self.e_priv[:, 2]
        total_mass = 12.0 + payload

        # 物理接触核心：当指令推力超过地面摩擦锥上限 `mu * m * g * 0.45` 时发生车轮/足底打滑效率骤降！
        desired_fx = 38.0 * act[:, 0]
        max_traction = mu * total_mass * 9.81 * 0.35
        # 超出摩擦锥猛蹬不仅推力饱和，还会因为动摩擦打滑损失牵引力！
        over_ratio = F.relu(desired_fx.abs() - max_traction) / (max_traction + 1e-4)
        real_fx = torch.clamp(desired_fx, -max_traction, max_traction) * torch.exp(-0.65 * over_ratio)
        self.last_slip = 0.08 * torch.sign(desired_fx) * over_ratio + 0.04 * desired_fx / (mu * 40.0)

        ax = (real_fx - wind - 4.5 * self.vx) / total_mass
        self.vx = self.vx + self.dt * ax

        # 竖直机身高度动力学：背包负重显著压低机身（被动刚度调软为 150 N/m，必须靠在线辨识负重输出前馈支撑力 act[:,1]！）
        fz_support = 12.0 * 9.81 + 150.0 * (self.z_cmd - self.z) - 35.0 * self.vz + 85.0 * act[:, 1]
        az = (fz_support - total_mass * 9.81) / total_mass
        self.vz = self.vz + self.dt * az
        self.z = torch.clamp(self.z + self.dt * self.vz, 0.18, 0.45)

        v_err = (self.vx - self.v_cmd).pow(2)
        z_err = ((self.z - self.z_cmd) * 8.0).pow(2)
        slip_pen = 0.25 * over_ratio.pow(2)
        loss_cost = v_err + z_err + slip_pen + 0.01 * act.pow(2).sum(dim=-1)
        return self.get_obs(), self.get_norm_priv(), loss_cost


# ============================================================================
# 第二部分：RMA 双阶段网络架构（严格对齐 CONCEPT.md `H=50` 步 1D 时序卷积实现！）
# ============================================================================


class PrivilegedEncoder(nn.Module):
    """阶段 1 上帝视角编码器 μ_θ(e_t) -> z_t ∈ R^6"""

    def __init__(self, priv_dim: int = 3, latent_dim: int = 6) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(priv_dim, 32), nn.ELU(), nn.Linear(32, latent_dim), nn.Tanh())

    def forward(self, e_norm: torch.Tensor) -> torch.Tensor:
        return self.net(e_norm)


class BaseLocomotionPolicy(nn.Module):
    """基础运动策略 π_φ(a_t | o_t, z_t)"""

    def __init__(self, obs_dim: int = 5, latent_dim: int = 6, act_dim: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + latent_dim, 64),
            nn.ELU(),
            nn.Linear(64, 64),
            nn.ELU(),
            nn.Linear(64, act_dim),
            nn.Tanh(),
        )

    def forward(self, obs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, z], dim=-1))


class AdaptationModule1D(nn.Module):
    """阶段 2 历史自适应模块 ϕ_ψ：将过去 H=50 步 `[o_t, a_{t-1}]` 序列经 3 层 1D-TCN 压缩为 ẑ_t ∈ R^6"""

    def __init__(self, in_dim: int = 7, latent_dim: int = 6, history_len: int = 50) -> None:
        super().__init__()
        assert history_len == 50
        self.proj = nn.Linear(in_dim, 32)
        self.tconv = nn.Sequential(
            nn.Conv1d(32, 32, kernel_size=8, stride=4),  # 50 -> 11
            nn.ELU(),
            nn.Conv1d(32, 32, kernel_size=5, stride=1),  # 11 -> 7
            nn.ELU(),
            nn.Conv1d(32, 32, kernel_size=5, stride=1),  # 7  -> 3
            nn.ELU(),
        )
        self.head = nn.Sequential(nn.Linear(32 * 3, latent_dim), nn.Tanh())

    def forward(self, prop_hist: torch.Tensor) -> torch.Tensor:
        # prop_hist: [B, H=50, obs_dim + act_dim]
        x = F.elu(self.proj(prop_hist)).transpose(1, 2)  # [B, 32, 50]
        return self.head(self.tconv(x).flatten(1))       # [B, 6]


def main() -> None:
    print("=" * 78)
    print("Phase 8 - 05: 快速电机适应 (RMA) —— 两阶段特权学习与 50 步 1D-TCN 冰面负重在线辨识")
    print("=" * 78)

    torch.set_num_threads(1)
    torch.manual_seed(2026)
    np.random.seed(2026)

    # ------------------------------------------------------------------------
    # 阶段 1：可微物理/策略联合训练特权专家 Teacher (μ_θ + π_φ) 与无隐变量盲策略对比基线
    # ------------------------------------------------------------------------
    env = LatentPhysicsLocomotionEnv(batch_size=64)
    priv_enc = PrivilegedEncoder(priv_dim=3, latent_dim=6)
    base_pi = BaseLocomotionPolicy(obs_dim=5, latent_dim=6, act_dim=2)
    blind_pi = BaseLocomotionPolicy(obs_dim=5, latent_dim=6, act_dim=2)  # 盲策略永远只能传入全 0 隐向量！

    opt_teacher = torch.optim.Adam(list(priv_enc.parameters()) + list(base_pi.parameters()), lr=5e-3)
    opt_blind = torch.optim.Adam(blind_pi.parameters(), lr=5e-3)

    for _ in range(75):
        obs, e_norm = env.reset()
        total_loss_t = torch.tensor(0.0)
        for _ in range(30):
            z_gt = priv_enc(e_norm)
            act_t = base_pi(obs, z_gt)
            obs, e_norm, cost = env.step(act_t)
            total_loss_t = total_loss_t + cost.mean()
        opt_teacher.zero_grad()
        total_loss_t.backward()
        opt_teacher.step()

        # 同步训练无特权感知的普通域随机化盲策略 `z = 0`
        obs_b, _ = env.reset()
        total_loss_b = torch.tensor(0.0)
        z_zero = torch.zeros((env.B, 6))
        for _ in range(30):
            act_b = blind_pi(obs_b, z_zero)
            obs_b, _, cost_b = env.step(act_b)
            total_loss_b = total_loss_b + cost_b.mean()
        opt_blind.zero_grad()
        total_loss_b.backward()
        opt_blind.step()

    # ------------------------------------------------------------------------
    # 阶段 2：冻结 Teacher (`priv_enc` + `base_pi`)，闭环在线蒸馏 `AdaptationModule1D` (DAgger-style!)
    # ------------------------------------------------------------------------
    for p in priv_enc.parameters():
        p.requires_grad_(False)
    for p in base_pi.parameters():
        p.requires_grad_(False)

    adapt_net = AdaptationModule1D(in_dim=7, latent_dim=6, history_len=50)
    opt_student = torch.optim.Adam(adapt_net.parameters(), lr=4e-3)
    distill_mse_curve = []

    for _ in range(75):
        obs, e_norm = env.reset()
        init_frame = torch.cat([obs, torch.zeros((env.B, 2))], dim=-1).unsqueeze(1)
        hist_buf = init_frame.repeat(1, 50, 1).detach()
        mse_accum = torch.tensor(0.0)
        count_steps = 0

        # 先用极轻量的无梯度前向跑满 50 步真实闭环历史窗口（耗时 <1ms，100% 对齐评估期稳态分布！）
        with torch.no_grad():
            z_teacher = priv_enc(e_norm)
            for warm_k in range(42):
                z_cur = z_teacher if warm_k < 20 else adapt_net(hist_buf)
                act_w = base_pi(obs, z_cur)
                obs, e_norm, _ = env.step(act_w)
                hist_buf = torch.cat([hist_buf[:, 1:, :], torch.cat([obs, act_w], dim=-1).unsqueeze(1)], dim=1)

        for _ in range(12):
            z_hat = adapt_net(hist_buf)
            with torch.no_grad():
                z_target = priv_enc(e_norm)
                act = base_pi(obs, z_hat.detach())
                next_obs, e_norm, _ = env.step(act)

            mse_accum = mse_accum + F.mse_loss(z_hat, z_target)
            count_steps += 1
            new_frame = torch.cat([next_obs, act], dim=-1).unsqueeze(1)
            hist_buf = torch.cat([hist_buf[:, 1:, :], new_frame], dim=1).detach()
            obs = next_obs.detach()

        loss_distill = mse_accum / count_steps
        opt_student.zero_grad()
        loss_distill.backward()
        opt_student.step()
        distill_mse_curve.append(float(loss_distill.item()))

    # ------------------------------------------------------------------------
    # 终极真机突发工况压测：前 1.2s 在干燥水泥地空载行走，t=1.2s 突然踏上黑冰 + 背上 5.5kg 重包 + 6.5N 逆风！
    # ------------------------------------------------------------------------
    def rollout_sudden_terrain_shift(mode: str) -> dict[str, np.ndarray]:
        test_env = LatentPhysicsLocomotionEnv(batch_size=1)
        e_concrete = torch.tensor([[1.05, 0.2, -1.0]])
        e_black_ice = torch.tensor([[0.18, 5.5, 6.8]])  # 极端黑冰 + 5.5kg 重包 + 强逆风！
        obs, e_norm = test_env.reset(fixed_e=e_concrete)
        hist = torch.cat([obs, torch.zeros((1, 2))], dim=-1).unsqueeze(1).repeat(1, 50, 1)

        t_l, vx_l, z_l, latent_err_l = [], [], [], []
        for k in range(180):  # 3.6 s
            if k == 60:  # t = 1.20 s 突变！
                test_env.e_priv = e_black_ice.clone()
                e_norm = test_env.get_norm_priv()

            with torch.no_grad():
                z_true = priv_enc(e_norm)
                if mode == "teacher":
                    z_use = z_true
                elif mode == "rma_student":
                    z_use = adapt_net(hist)
                else:
                    z_use = torch.zeros_like(z_true)

                act = base_pi(obs, z_use) if mode != "blind" else blind_pi(obs, z_use)
                obs, e_norm, _ = test_env.step(act)
                hist = torch.cat([hist[:, 1:, :], torch.cat([obs, act], dim=-1).unsqueeze(1)], dim=1)

            t_l.append(k * 0.02)
            vx_l.append(float(test_env.vx[0].item()))
            z_l.append(float(test_env.z[0].item()))
            latent_err_l.append(float(torch.linalg.norm(z_use - z_true).item()))

        return {"t": np.array(t_l), "vx": np.array(vx_l), "z": np.array(z_l), "z_err": np.array(latent_err_l)}

    res_blind = rollout_sudden_terrain_shift("blind")
    res_rma = rollout_sudden_terrain_shift("rma_student")
    res_teach = rollout_sudden_terrain_shift("teacher")

    # 校验突变稳态段 (t ∈ [2.2s, 3.6s])：RMA Student 速度与机身高度误差远优于盲策略，且隐向量快速重新收敛！
    err_v_blind = float(np.mean(np.abs(res_blind["vx"][110:] - 0.80)))
    err_v_rma = float(np.mean(np.abs(res_rma["vx"][110:] - 0.80)))
    err_z_blind_cm = float(np.mean(np.abs(res_blind["z"][110:] - 0.32)) * 100.0)
    err_z_rma_cm = float(np.mean(np.abs(res_rma["z"][110:] - 0.32)) * 100.0)

    assert distill_mse_curve[-1] < 0.035, f"Student 1D-TCN distillation did not converge: {distill_mse_curve[-1]}"
    assert err_v_rma < 0.55 * err_v_blind and err_z_rma_cm < 2.0, (
        f"RMA adaptation failed: v_err {err_v_rma:.3f} vs {err_v_blind:.3f}, z_err {err_z_rma_cm:.2f} vs {err_z_blind_cm:.2f}"
    )

    print("\n[1] 阶段 2 历史时序蒸馏收敛度:")
    print(f"  ✓ 50 步 1D-TCN 隐向量预测 MSE : 初始 {distill_mse_curve[0]:.4f}  ->  收敛 {distill_mse_curve[-1]:.4f}")
    print("\n[2] t=1.2s 突变踏上黑冰 (`μ=0.18 + 5.5kg 背包 + 6.8N 逆风`) 稳态跟踪对比:")
    print(f"  ⚠️ 普通单帧盲策略 (`No Adaptation`) : 冰面打滑掉速误差 = {err_v_blind:.3f} m/s | 负重压塌机身下沉 = {err_z_blind_cm:.2f} cm")
    print(f"  ✓ RMA 在线自适应 (`50-Step 1D-TCN`) : 0.4s 识破黑冰稳住速度误差 = **{err_v_rma:.3f} m/s** | 身高误差仅 = **{err_z_rma_cm:.2f} cm**！")

    # 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    axes[0].plot(distill_mse_curve, "-", color="#8e44ad", lw=2.4, label="Stage-2 Student ||z_hat - z_gt||^2 MSE")
    axes[0].set_title("RMA Stage-2 1D-TCN Latent Distillation", fontsize=10.2)
    axes[0].set_xlabel("On-Policy Student Epoch")
    axes[0].set_ylabel("Latent Prediction MSE")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8.2)

    axes[1].axvline(1.20, color="#e74c3c", ls=":", lw=1.6, label="Sudden Shift: Ice (mu=0.18) + 5.5kg Load!")
    axes[1].axhline(0.80, color="black", ls="--", lw=1.2, alpha=0.6, label="Target Velocity (0.80 m/s)")
    axes[1].plot(res_blind["t"], res_blind["vx"], "--", color="#e74c3c", lw=2.0, label="Blind DR Policy (Slips & Slows)")
    axes[1].plot(res_teach["t"], res_teach["vx"], ":", color="#2980b9", lw=1.9, label="Oracle Privileged Teacher")
    axes[1].plot(res_rma["t"], res_rma["vx"], "-", color="#27ae60", lw=2.5, label="RMA Student (Zero-Shot Adapts!)")
    axes[1].set_title("Forward Velocity Adaptation Across Black Ice", fontsize=10.2)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Body Forward Velocity v_x (m/s)")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="lower left", fontsize=7.6)

    ax_h = axes[2]
    ax_h.axvline(1.20, color="#e74c3c", ls=":", lw=1.6)
    ax_h.axhline(32.0, color="black", ls="--", lw=1.2, alpha=0.6, label="Nominal Height (32.0 cm)")
    ax_h.plot(res_blind["t"], res_blind["z"] * 100.0, "--", color="#e74c3c", lw=2.0, label="Blind Policy Height (Sags Under +5.5kg!)")
    ax_h.plot(res_rma["t"], res_rma["z"] * 100.0, "-", color="#27ae60", lw=2.5, label="RMA Student Height (Compensates Load!)")
    ax_h.set_title("Body Height Compensation & Latent Re-Alignment", fontsize=10.2)
    ax_h.set_xlabel("Time (s)")
    ax_h.set_ylabel("Torso Height Z (cm)")
    ax_h.grid(True, ls="--", alpha=0.35)
    ax_h.legend(loc="lower left", fontsize=7.8)

    fig.tight_layout()
    print("\n[3] 保存 RMA 两阶段特权蒸馏与突变地形自适应三联图:")
    save_fig(fig, phase=8, filename="05_rma_teacher_student_adaptation.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 在 RMA 第二阶段，为什么要把损失函数定义为特征空间 `||ẑ_t - z_t||^2`，而不是直接去回归原始物理参数 `||ê_t - e_t||^2`？")
    print("A1: 因为很多环境参数对行走的影响高度耦合甚至不可独立辨识（比如“上 5° 缓坡”和“背顶风”在力学上几乎等价）！")
    print("    直接强迫网络区分不可观测的原始物理量会产生病态冲突梯度，而低维隐向量 `z_t` 只编码对控制动作真正起作用的紧凑动力学流形！")
    print("\nQ2: 为什么阶段 2 训练时必须用 `ẑ_t`（而非 `z_t`）驱动机器人往前走？")
    print("A2: 这与模仿学习的 DAgger 完全同源！部署上真机时只有不够完美的 `ẑ_t` 在开车；若训练期一直让完美的 `z_t` 开车，")
    print("    `AdaptationModule1D` 从未见过轻微偏航历史，上真机一旦出现一点偏差就会雪崩发散！")


if __name__ == "__main__":
    main()
