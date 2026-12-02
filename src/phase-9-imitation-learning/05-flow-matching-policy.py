"""
05 - 条件流匹配策略 (Conditional Flow Matching Policy)：直线最优传输向量场与 5 步欧拉积分实时控制
====================================================================================================

概念引入（从弯曲扩散到笔直高速路 —— Physical Intelligence π0 动作专家的核心引擎！）：
    Diffusion Policy 需要精心设计 `α_bar` 余弦噪声调度表，且去噪轨迹弯曲，少于 8 步时精度骤降。
    **Conditional Flow Matching (CFM, Lipman et al. 2023 / Rectified Flow)** 把生成式策略化简到了极致的三行公式
    （严格遵守本课程 `CONCEPTS.md` 约定：**`τ = 0` 是纯高斯噪声 `A^(0)`，`τ = 1` 是干净专家动作块 `A^(1)`**）：
      1. **直线插值路径**：`A^(τ) = (1 - τ) * A^(0) + τ * A^(1)`
      2. **恒定速度场回归**：`L_CFM = || v_θ(A^(τ), o_t, τ) - (A^(1) - A^(0)) ||_2^2`（无需任何噪声调度器！）
      3. **少步欧拉积分采样**：`A^(τ + Δτ) = A^(τ) + Δτ * v_θ(...)`，因流线接近直线，**仅需 5 步欧拉积分**即可精准命中双峰流形！
    ⚠️ 同时直观演示真机部署头号深坑：**若搞反 `τ=0/1` 时间方向，采样会把好端端的动作“反向积分”炸成发散白噪！**
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：条件速度场网络 v_θ(A^(τ), τ, obs_cond) 与三行核心 CFM 训练/采样函数
# ============================================================================


class VelocityFieldMLP(nn.Module):
    """轻量高速条件流匹配速度网络（展开动作块或时序残差编码，支持连续标量时间 τ ∈ [0, 1]）"""

    def __init__(self, chunk_size: int = 16, act_dim: int = 2, obs_dim: int = 4, hidden: int = 160) -> None:
        super().__init__()
        self.k = chunk_size
        self.act_dim = act_dim
        in_dim = chunk_size * act_dim + obs_dim + 16  # 16D 连续傅里叶时间嵌入
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, chunk_size * act_dim),
        )

    @staticmethod
    def fourier_time_emb(tau: torch.Tensor) -> torch.Tensor:
        # 使用光滑低频基 [0.5π, 1π, 2π, ..., 8π]，防止高频正弦在 5 步大步长欧拉积分下发生混叠振荡！
        freqs = torch.linspace(0.5, 8.0, 8, device=tau.device) * math.pi
        ang = tau.unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)  # [B, 16]

    def forward(self, a_tau: torch.Tensor, tau: torch.Tensor, obs_cond: torch.Tensor) -> torch.Tensor:
        B = a_tau.shape[0]
        t_emb = self.fourier_time_emb(tau)
        inp = torch.cat([a_tau.reshape(B, -1), obs_cond, t_emb], dim=-1)
        return self.net(inp).view(B, self.k, self.act_dim)


def flow_matching_loss(v_net: VelocityFieldMLP, a1_expert: torch.Tensor, obs_cond: torch.Tensor) -> torch.Tensor:
    """
    条件流匹配核心训练损失（严格 τ=0 噪声 -> τ=1 专家数据）：
        A^(τ) = (1 - τ) A^(0) + τ A^(1)
        target_v = dA^(τ)/dτ = A^(1) - A^(0)
    """
    B = a1_expert.shape[0]
    a0_noise = torch.randn_like(a1_expert)
    # 采样连续时间 τ ~ Beta(1.2, 1.0) 或 Uniform(0, 1)，略偏重靠近数据精细区与噪声起点
    tau = torch.rand(B, device=a1_expert.device)
    t_expand = tau.view(B, 1, 1)
    a_tau = (1.0 - t_expand) * a0_noise + t_expand * a1_expert
    target_velocity = a1_expert - a0_noise
    pred_velocity = v_net(a_tau, tau, obs_cond)
    return F.mse_loss(pred_velocity, target_velocity)


@torch.no_grad()
def flow_matching_euler_sample(
    v_net: VelocityFieldMLP,
    obs_cond: torch.Tensor,
    num_steps: int = 5,
    wrong_reverse_direction: bool = False,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """从 τ=0 高斯噪声出发，沿直线速度场做 N 步显式欧拉积分抵达 τ=1 专家动作流形！"""
    B = obs_cond.shape[0]
    a_cur = torch.randn((B, v_net.k, v_net.act_dim), device=obs_cond.device)
    dt = 1.0 / num_steps
    traj_flow = [a_cur.clone()]

    for i in range(num_steps):
        if not wrong_reverse_direction:
            # ✅ 正确约定：τ 从 0 走到 1，A <- A + Δτ * v_θ(A, τ)
            tau = torch.full((B,), i * dt, device=obs_cond.device)
            a_cur = a_cur + dt * v_net(a_cur, tau, obs_cond)
        else:
            # ❌ 经典踩坑复现：把 openpi (τ=1->0) 与本课程 (τ=0->1) 混用，方向反号直接积成爆炸噪声！
            tau = torch.full((B,), 1.0 - i * dt, device=obs_cond.device)
            a_cur = a_cur - dt * v_net(a_cur, tau, obs_cond)
        traj_flow.append(a_cur.clone())

    return a_cur, traj_flow


# ============================================================================
# 第二部分：训练双模态绕障流匹配策略，并压测 `N ∈ {1, 2, 5, 10, 20}` 欧拉步数精度曲线
# ============================================================================


def build_bimodal_target_dataset(k: int = 16) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(77)
    u = np.linspace(0.0, 1.0, k, dtype=np.float32)
    # 两条理想原型模态轨迹（左半圆弧 vs 右半圆弧绕过原点障碍物）
    proto_left = np.stack([-0.55 * np.sin(np.pi * u), -0.70 + 1.40 * u], axis=-1)
    proto_right = np.stack([+0.55 * np.sin(np.pi * u), -0.70 + 1.40 * u], axis=-1)

    obs_l, act_l = [], []
    for i in range(400):
        base = proto_left if (i % 2 == 0) else proto_right
        goal_shift = rng.uniform(-0.025, 0.025, size=2).astype(np.float32)
        chunk = base + u[:, None] * goal_shift[None, :] + rng.normal(0.0, 0.006, size=base.shape).astype(np.float32)
        obs = np.concatenate([chunk[0], np.array([0.0, 0.70], dtype=np.float32) + goal_shift])
        obs_l.append(obs)
        act_l.append(chunk)
    return torch.from_numpy(np.array(obs_l)), torch.from_numpy(np.array(act_l)), proto_left, proto_right


def distance_to_closest_manifold(chunks_np: np.ndarray, proto_l: np.ndarray, proto_r: np.ndarray) -> float:
    """计算生成动作块到最近的左/右真实专家流形的平均点对点欧氏误差"""
    d_l = np.linalg.norm(chunks_np - proto_l[None, :, :], axis=-1).mean(axis=-1)
    d_r = np.linalg.norm(chunks_np - proto_r[None, :, :], axis=-1).mean(axis=-1)
    return float(np.minimum(d_l, d_r).mean())


def main() -> None:
    print("=" * 78)
    print("Phase 9 - 05: 条件流匹配策略 (Flow Matching Policy) —— 5 步直线欧拉积分实时生成")
    print("=" * 78)

    torch.manual_seed(2026)
    np.random.seed(2026)

    obs_tr, a1_tr, proto_l, proto_r = build_bimodal_target_dataset(k=16)
    v_net = VelocityFieldMLP(chunk_size=16, act_dim=2, obs_dim=4, hidden=160)
    opt = torch.optim.AdamW(v_net.parameters(), lr=3e-3, weight_decay=1e-4)

    loss_hist = []
    for _ in range(600):
        perm = torch.randperm(obs_tr.shape[0])
        ep_l = 0.0
        for s in range(0, obs_tr.shape[0], 128):
            idx = perm[s : s + 128]
            loss = flow_matching_loss(v_net, a1_tr[idx], obs_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_l += float(loss.item())
        loss_hist.append(ep_l / 4.0)

    # 压测不同欧拉积分步数 N ∈ {1, 2, 3, 5, 10, 25} 的流形贴合误差与单次推理耗时
    test_cond = torch.tensor([[0.0, -0.70, 0.0, 0.70]], dtype=torch.float32).expand(64, 4)
    step_choices = [1, 2, 3, 5, 10, 25]
    manifold_errs_cm, latencies_ms = [], []

    for n_s in step_choices:
        torch.manual_seed(99)
        chunks_out, _ = flow_matching_euler_sample(v_net, test_cond, num_steps=n_s)
        err_m = distance_to_closest_manifold(chunks_out.numpy(), proto_l, proto_r)
        manifold_errs_cm.append(err_m * 100.0)

        single_cond = test_cond[0:1]
        t0 = time.perf_counter()
        for _ in range(200):
            _ = flow_matching_euler_sample(v_net, single_cond, num_steps=n_s)
        latencies_ms.append((time.perf_counter() - t0) / 200.0 * 1000.0)

    # 对比正确积分方向 (τ: 0->1) vs 搞反方向符号陷阱
    torch.manual_seed(8)
    good_5step, flow_snaps = flow_matching_euler_sample(v_net, test_cond[:24], num_steps=5, wrong_reverse_direction=False)
    bad_reverse, _ = flow_matching_euler_sample(v_net, test_cond[:24], num_steps=5, wrong_reverse_direction=True)

    err_5step_cm = manifold_errs_cm[step_choices.index(5)]
    err_wrong_dir_cm = distance_to_closest_manifold(bad_reverse.numpy(), proto_l, proto_r) * 100.0
    lat_5step_ms = latencies_ms[step_choices.index(5)]

    # 验证双峰覆盖率与 5 步高精度收敛
    good_np = good_5step.numpy()
    n_left = int(np.sum(good_np[:, 8, 0] < -0.25))
    n_right = int(np.sum(good_np[:, 8, 0] > 0.25))
    assert n_left >= 6 and n_right >= 6, f"Flow Matching failed bimodal split: left={n_left}, right={n_right}"
    assert err_5step_cm < 9.5 and err_wrong_dir_cm > 80.0, f"CFM check failed: 5step={err_5step_cm:.2f}cm, wrong_dir={err_wrong_dir_cm:.1f}cm"

    print("\n[1] 条件流匹配 (CFM) 欧拉积分步数 vs 流形精度与延迟实测:")
    for n_s, e_cm, l_ms in zip(step_choices, manifold_errs_cm, latencies_ms):
        print(f"  • Euler N = {n_s:2d} 步 : 流形平均贴合误差 = **{e_cm:5.2f} cm** | 单块推理耗时 = {l_ms:.3f} ms")
    print(f"\n[2] 时间方向符号防坑验证 (N=5 步):")
    print(f"  ✓ 正确正向积分 (`τ: 0 -> 1`) : 双模态完美分流 (左 {n_left} / 右 {n_right})，流形误差 = **{err_5step_cm:.2f} cm** ({lat_5step_ms:.2f} ms)")
    print(f"  💀 搞反方向符号 (`-Δτ * v_θ`) : 动作轨迹发散成巨幅乱码，流形误差飙至 **{err_wrong_dir_cm:.1f} cm**！")

    # 三合一可视化：左图隐空间/动作空间直线传输流线，中图 5 步双模态采样结果，右图步数 N 精度—延迟帕累托图
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    # 左图：追踪第 8 个时间步切片 (x_8, y_8) 从 τ=0 噪声云沿笔直向量场流向左右两个专家吸引子的流线！
    snaps_mid = np.stack([s[:, 8, :].numpy() for s in flow_snaps], axis=0)  # [6, 24, 2]
    for j in range(24):
        col = "#2980b9" if snaps_mid[-1, j, 0] < 0 else "#27ae60"
        axes[0].plot(snaps_mid[:, j, 0], snaps_mid[:, j, 1], "o-", ms=3.2, lw=1.4, color=col, alpha=0.75)
        axes[0].scatter(snaps_mid[0, j, 0], snaps_mid[0, j, 1], s=25, color="#95a5a6", zorder=4)
    axes[0].scatter([-0.55, 0.55], [0.0, 0.0], marker="*", s=240, color="#f1c40f", edgecolors="black", zorder=6, label="Bimodal Expert Attractors (tau=1)")
    axes[0].scatter([], [], s=25, color="#95a5a6", label="Initial Noise A^(0) (tau=0)")
    axes[0].set_title("Straight Optimal-Transport Flow Lines (5 Euler Steps)", fontsize=10.0)
    axes[0].set_xlabel("Mid-Chunk Action X")
    axes[0].set_ylabel("Mid-Chunk Action Y")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=7.8)

    # 中图：5 步欧拉积分生成的 24 条双峰绕障动作块 vs 方向搞反的灾难散点
    obs_c = plt.Circle((0.0, 0.0), 0.28, color="#2c3e50", alpha=0.88, zorder=4, label="Central Obstacle")
    axes[1].add_patch(obs_c)
    for j in range(24):
        col = "#2980b9" if good_np[j, 8, 0] < 0 else "#27ae60"
        axes[1].plot(good_np[j, :, 0], good_np[j, :, 1], "-", color=col, lw=1.8, alpha=0.8)
    axes[1].plot(proto_l[:, 0], proto_l[:, 1], "k:", lw=1.8, label="Ground-Truth Manifold")
    axes[1].plot(proto_r[:, 0], proto_r[:, 1], "k:", lw=1.8)
    axes[1].set_title(f"5-Step Euler Action Chunks (Err={err_5step_cm:.2f}cm)", fontsize=10.2)
    axes[1].set_xlabel("Workspace X")
    axes[1].set_ylabel("Workspace Y")
    axes[1].set_aspect("equal")
    axes[1].set_xlim(-0.85, 0.85)
    axes[1].set_ylim(-0.80, 0.80)
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="lower left", fontsize=8.0)

    # 右图：欧拉步数 N vs 流形误差与单次耗时双轴曲线
    ax_e = axes[2]
    ax_e.plot(step_choices, manifold_errs_cm, "o-", color="#27ae60", lw=2.5, ms=6.0, label="Manifold Error (cm)")
    ax_e.axvline(5, color="#8e44ad", ls="--", lw=1.5, label="Sweet Spot: N = 5 Steps!")
    ax_e.set_title("Euler Integration Steps vs Accuracy & Latency", fontsize=10.0)
    ax_e.set_xlabel("Number of ODE Euler Steps N")
    ax_e.set_ylabel("Manifold Tracking Error (cm)", color="#27ae60")
    ax_e.grid(True, ls="--", alpha=0.35)

    ax_t = ax_e.twinx()
    ax_t.plot(step_choices, latencies_ms, "s--", color="#e67e22", lw=2.0, ms=5.0, label="Inference Latency (ms)")
    ax_t.set_ylabel("CPU Inference Latency (ms)", color="#e67e22")
    l1, lb1 = ax_e.get_legend_handles_labels()
    l2, lb2 = ax_t.get_legend_handles_labels()
    ax_e.legend(l1 + l2, lb1 + lb2, loc="center right", fontsize=8.0)

    fig.tight_layout()
    print("\n[3] 保存条件流匹配直线传输与 5 步欧拉采样三联图:")
    save_fig(fig, phase=9, filename="05_flow_matching_policy_euler.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么单步 (`N = 1`) 欧拉积分在双峰绕障起点处依然会撞墙，而 `N = 5` 步就不会？")
    print("A1: 在 `τ = 0` 时起点噪声完全独立于数据，直线路径在中间发生交叉，因此 `τ = 0` 瞬间的平均速度场仍指向两峰均值；")
    print("    但只要迈出第 1~2 小步 (`τ = 0.2 -> 0.4`) 偏离对称中轴线一点点，后续 3 步的速度场立刻将轨迹猛烈拉向单一左峰或右峰！")
    print("\nQ2: π0 (openpi) 论文中采用 `τ ~ Beta(1.5, 1.0)`（偏向噪声端采样）而非均匀分布 `Uniform(0, 1)`，背后的物理考量是什么？")
    print("A2: 在接近噪声端阶段，速度场承担着最关键的“模态分叉决策（选左绕还是右绕）”与宏观轨迹塑形任务；")
    print("    给早期去噪阶段分配更多训练梯度预算，能显著提升少步欧拉积分时的模态承诺清晰度！")


if __name__ == "__main__":
    main()
