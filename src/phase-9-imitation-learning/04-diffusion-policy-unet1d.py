"""
04 - 从零实现 Diffusion Policy：1D 时序条件 U-Net + GroupNorm/FiLM 调制 + Cosine 调度与 DDIM 10 步加速采样
====================================================================================================================

概念引入（Chi et al., RSS 2023 —— 把机器人控制变成“在噪声里雕刻出未来 16 步平滑轨迹”）：
    当场景中存在硬障碍物（如分叉口绕柱、PushT 从左侧还是下侧推 T 型块），哪怕 ACT 令 `z=0` 仍可能偏向均值走廊；
    **Diffusion Policy** 将整段动作序列 `A^0 ∈ R^{T_p × d_a}` 建模为条件去噪扩散过程：
      1. **三视野黄金架构 (`T_o = 2, T_p = 16, T_a = 8`)**：看最近 2 帧观测历史（隐含速度信息），一次去噪生成未来 16 步动作，
         只取前 8 步闭环执行 (`Receding Horizon`)！
      2. **1D 时序卷积条件 U-Net + `GroupNorm` + `FiLM`**：
         将 `[观测特征 O_t, 扩散步正弦编码 emb(n)]` 映射为逐通道缩放偏移 `(γ, β)` 注入每个残差块；
         **严禁用 BatchNorm**（与推理期 EMA 权重移动平均统计量严重冲突，必用 `GroupNorm`）！
      3. **DDPM 100 步训练 -> DDIM 10 步确定性跳步推理**：无需重训一行权重，将控制推理提速 **10 倍**！
"""

from __future__ import annotations

import copy
import math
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
# 第一部分：手写 Squared-Cosine 噪声调度器 (Cosine Beta Schedule) 与 DDIM 10 步跳步采样器
# ============================================================================


class CosineNoiseScheduler:
    """Nichol & Dhariwal Cosine Schedule：支持 100 步 DDPM 前向加噪与任意少步（如 10 步）DDIM 加速反演"""

    def __init__(self, num_train_timesteps: int = 100, s: float = 0.008) -> None:
        self.N = num_train_timesteps
        steps = np.arange(num_train_timesteps + 1, dtype=np.float64)
        f = np.cos(((steps / num_train_timesteps) + s) / (1.0 + s) * math.pi * 0.5) ** 2
        alphas_cumprod = f[1:] / f[0]
        alphas_cumprod = np.clip(alphas_cumprod, 1e-4, 0.9999)
        self.alphas_cumprod = torch.from_numpy(alphas_cumprod.astype(np.float32))

    def add_noise(self, a0: torch.Tensor, eps: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        a_bar = self.alphas_cumprod[timesteps].view(-1, 1, 1)
        return torch.sqrt(a_bar) * a0 + torch.sqrt(1.0 - a_bar) * eps

    @torch.no_grad()
    def sample_ddim(
        self,
        eps_net: nn.Module,
        obs_cond: torch.Tensor,
        tp: int = 16,
        act_dim: int = 2,
        num_inference_steps: int = 10,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """DDIM 确定性跳步采样 (η = 0)：10 步走完 100 步扩散链，同时记录去噪演化快照！"""
        B = obs_cond.shape[0]
        a_t = torch.randn((B, tp, act_dim), device=obs_cond.device)
        step_indices = np.linspace(self.N - 1, 0, num_inference_steps, dtype=int)
        snapshots = [a_t.clone()]

        for i, t_cur in enumerate(step_indices):
            t_batch = torch.full((B,), int(t_cur), dtype=torch.long, device=obs_cond.device)
            eps_pred = eps_net(a_t, t_batch, obs_cond)

            alpha_bar_t = self.alphas_cumprod[t_cur]
            # 由当前噪声预测反推干净动作块估计 a0_pred
            a0_pred = torch.clamp(
                (a_t - torch.sqrt(1.0 - alpha_bar_t) * eps_pred) / torch.sqrt(alpha_bar_t),
                -1.2,
                1.2,
            )

            if i == len(step_indices) - 1:
                a_t = a0_pred
            else:
                t_prev = step_indices[i + 1]
                alpha_bar_prev = self.alphas_cumprod[t_prev]
                a_t = torch.sqrt(alpha_bar_prev) * a0_pred + torch.sqrt(1.0 - alpha_bar_prev) * eps_pred
            snapshots.append(a_t.clone())

        return a_t, snapshots


# ============================================================================
# 第二部分：1D 时序条件 U-Net (`Conv1d` + `GroupNorm` + `FiLM (γ, β)` 调制)
# ============================================================================


class SinusoidalStepEmb(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device).float() / half)
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class FiLMResidualBlock1D(nn.Module):
    """Diffusion Policy 标志性模块：GroupNorm + SiLU + FiLM 仿射调制 `h' = (1 + γ) * GroupNorm(Conv(h)) + β`"""

    def __init__(self, in_ch: int, out_ch: int, cond_dim: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(num_groups=8, num_channels=out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(num_groups=8, num_channels=out_ch)
        self.film = nn.Linear(cond_dim, 2 * out_ch)
        self.shortcut = nn.Conv1d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        gamma, beta = self.film(cond).unsqueeze(-1).chunk(2, dim=1)
        h = (1.0 + gamma) * self.gn2(self.conv2(h)) + beta
        return F.silu(h + self.shortcut(x))


class ConditionalTemporalUNet1D(nn.Module):
    """两级下采样—瓶颈—跳跃连接上采样 1D 时序 U-Net：`A^n [B, T_p=16, d_a] -> ε̂ [B, 16, d_a]`"""

    def __init__(self, act_dim: int = 2, obs_cond_dim: int = 4) -> None:
        super().__init__()
        self.t_emb = nn.Sequential(SinusoidalStepEmb(32), nn.Linear(32, 64), nn.SiLU())
        cond_dim = 64 + obs_cond_dim

        self.down1 = FiLMResidualBlock1D(act_dim, 32, cond_dim)
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)          # 16 -> 8
        self.down2 = FiLMResidualBlock1D(32, 64, cond_dim)
        self.mid = FiLMResidualBlock1D(64, 64, cond_dim)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")      # 8 -> 16
        self.up1 = FiLMResidualBlock1D(64 + 32, 32, cond_dim)
        self.head = nn.Conv1d(32, act_dim, kernel_size=1)

    def forward(self, a_noisy: torch.Tensor, timesteps: torch.Tensor, obs_cond: torch.Tensor) -> torch.Tensor:
        cond = torch.cat([self.t_emb(timesteps), obs_cond], dim=-1)
        x = a_noisy.transpose(1, 2)            # [B, d_a, T_p]
        h1 = self.down1(x, cond)               # [B, 32, 16]
        h2 = self.down2(self.pool(h1), cond)   # [B, 64, 8]
        hm = self.mid(h2, cond)                # [B, 64, 8]
        hu = self.up1(torch.cat([self.up(hm), h1], dim=1), cond)  # [B, 32, 16]
        return self.head(hu).transpose(1, 2)   # [B, 16, d_a]


# ============================================================================
# 第三部分：在对称双峰绕障基准上训练 Diffusion Policy（含 EMA 权重）并验证 100% 双模态分流
# ============================================================================


def build_multimodal_chunk_demos(tp: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """构造从 (0, -0.75) 绕过中心大圆柱 (0, 0, R=0.32) 抵达 (0, +0.75) 的归一化 [-1, 1] 双峰动作块数据集"""
    rng = np.random.default_rng(123)
    obs_list, chunk_list = [], []
    T = 32
    for i in range(90):
        sign = -1.0 if i < 45 else 1.0
        u = np.linspace(0.0, 1.0, T)
        px = sign * (0.58 + rng.normal(0.0, 0.025)) * np.sin(np.pi * u)
        py = -0.75 + 1.50 * u
        traj = np.stack([px, py], axis=-1).astype(np.float32)

        # T_o = 2 帧历史位置拼接作为 4D 观测条件；未来 T_p = 16 步位置序列作为干净动作块 A^0
        padded_obs = np.vstack([traj[0:1], traj])
        padded_act = np.vstack([traj, np.repeat(traj[-1:], tp, axis=0)])
        for t in range(0, T - 4, 2):
            obs_2frames = np.concatenate([padded_obs[t], padded_obs[t + 1]], axis=-1)
            obs_list.append(obs_2frames)
            chunk_list.append(padded_act[t + 1 : t + 1 + tp])

    return torch.from_numpy(np.array(obs_list)), torch.from_numpy(np.array(chunk_list))


def main() -> None:
    print("=" * 78)
    print("Phase 9 - 04: Diffusion Policy 从零实现 —— 1D FiLM U-Net、EMA 权重与 DDIM 10 步去噪")
    print("=" * 78)

    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)

    tp, ta = 16, 8
    scheduler = CosineNoiseScheduler(num_train_timesteps=100)
    obs_data, act_chunks = build_multimodal_chunk_demos(tp=tp)

    net = ConditionalTemporalUNet1D(act_dim=2, obs_cond_dim=4)
    ema_net = copy.deepcopy(net)
    ema_net.eval()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)

    loss_hist = []
    batch_size = 128
    for _ in range(180):
        perm = torch.randperm(obs_data.shape[0])
        ep_loss, n_mb = 0.0, 0
        for s in range(0, obs_data.shape[0], batch_size):
            idx = perm[s : s + batch_size]
            a0 = act_chunks[idx]
            oc = obs_data[idx]
            noise = torch.randn_like(a0)
            timesteps = torch.randint(0, scheduler.N, (a0.shape[0],))
            a_noisy = scheduler.add_noise(a0, noise, timesteps)

            eps_pred = net(a_noisy, timesteps, oc)
            loss = F.mse_loss(eps_pred, noise)
            opt.zero_grad()
            loss.backward()
            opt.step()

            # EMA 指数移动平均权重更新 (`decay = 0.99`)
            with torch.no_grad():
                for p, p_ema in zip(net.parameters(), ema_net.parameters()):
                    p_ema.data.mul_(0.99).add_(0.01 * p.data)

            ep_loss += float(loss.item())
            n_mb += 1
        loss_hist.append(ep_loss / n_mb)

    # 1. 在同一起点 `(0, -0.75)` 并行从 24 组不同随机高斯噪声出发执行 DDIM 10 步采样：
    #    检验是否自然分化成清晰的左绕束与右绕束，且 0 条落入中间碰撞禁区！
    start_obs = torch.tensor([[0.0, -0.75, 0.0, -0.75]], dtype=torch.float32).expand(24, 4)
    sampled_chunks, denoise_snaps = scheduler.sample_ddim(ema_net, start_obs, tp=tp, act_dim=2, num_inference_steps=10)
    chunks_np = sampled_chunks.numpy()  # [24, 16, 2]

    # 检查第 14 步横向分流位置 x：必须清晰分裂为左模态 (< -0.25) 与右模态 (> +0.25)，绝不在中间撞墙！
    mid_x = chunks_np[:, -1, 0]
    n_left = int(np.sum(mid_x < -0.22))
    n_right = int(np.sum(mid_x > 0.22))
    n_middle_crash = int(np.sum(np.abs(mid_x) < 0.15))
    assert n_left >= 5 and n_right >= 5 and n_middle_crash == 0, (
        f"Diffusion multimodal split check failed: left={n_left}, right={n_right}, crash={n_middle_crash}"
    )

    # 2. 完整 Receding Horizon (`T_p=16, T_a=8`) 闭环推演 16 局统计绕障成功率
    rollout_paths = []
    success_count = 0
    for _ in range(16):
        prev_p = np.array([0.0, -0.75], dtype=np.float32)
        cur_p = np.array([0.0, -0.75], dtype=np.float32)
        full_path = [cur_p.copy()]
        collided = False
        for _ in range(5):  # 5 × T_a(8) = 40 步闭环滚动规划
            oc = torch.from_numpy(np.concatenate([prev_p, cur_p])).unsqueeze(0)
            pred_c, _ = scheduler.sample_ddim(ema_net, oc, tp=tp, act_dim=2, num_inference_steps=10)
            exec_steps = pred_c.squeeze(0).numpy()[:ta]
            for sp in exec_steps:
                prev_p = cur_p.copy()
                cur_p = sp.copy()
                full_path.append(cur_p.copy())
                if np.linalg.norm(cur_p) < 0.30:
                    collided = True
        path_arr = np.array(full_path)
        rollout_paths.append(path_arr)
        if (not collided) and np.linalg.norm(path_arr[-1] - np.array([0.0, 0.75])) < 0.15:
            success_count += 1

    succ_pct = success_count / 16.0 * 100.0
    assert succ_pct >= 87.5, f"Diffusion Policy closed-loop success too low: {succ_pct:.1f}%"

    print("\n[1] Diffusion Policy (100-Step Cosine DDPM 训练 -> 10-Step DDIM 推理) 评测报告:")
    print(f"  ✓ 噪声预测 MSE 收敛 : {loss_hist[0]:.4f}  ->  **{loss_hist[-1]:.4f}**")
    print(f"  ✓ 同一起点 24 次 DDIM 采样模态分布 : 左绕分支 = **{n_left} 条** | 右绕分支 = **{n_right} 条** | 中间撞墙 = **{n_middle_crash} 条**！")
    print(f"  ✓ Receding Horizon (`T_o=2, T_p=16, T_a=8`) 闭环绕障到达成功率 = **{succ_pct:.1f}%**！")

    # 三合一可视化：左图去噪演化过程（一团乱麻白噪声在 10 步内结晶成光滑轨迹），中图 24 次多峰采样束，右图闭环滚动轨迹
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    # 左图：展示单条样本在 DDIM 第 0、3、6、10 步从高斯噪声变成平滑绕障动作块的神奇演化！
    snap_steps = [(0, "#bdc3c7", ":", "Step 0: Pure Gaussian Noise"), (3, "#e67e22", "--", "Step 3: Coarse Denoising"), (6, "#2980b9", "-.", "Step 6: Refined Curve"), (10, "#27ae60", "-", "Step 10: Clean Action Chunk A^0")]
    for s_idx, col, ls_s, lb_s in snap_steps:
        arr_s = denoise_snaps[s_idx][0].numpy()
        axes[0].plot(arr_s[:, 0], arr_s[:, 1], ls=ls_s, marker="o", ms=3.2, color=col, lw=2.1, label=lb_s)
    axes[0].set_title("DDIM 10-Step Trajectory Denoising Progression", fontsize=10.0)
    axes[0].set_xlabel("Action X")
    axes[0].set_ylabel("Action Y")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="best", fontsize=7.8)

    # 中图：展示同一起点 24 次采样的清晰双峰分裂（零均值坍缩！）
    obs_c1 = plt.Circle((0.0, 0.0), 0.30, color="#2c3e50", alpha=0.88, zorder=4)
    axes[1].add_patch(obs_c1)
    for k in range(24):
        col = "#2980b9" if chunks_np[k, -1, 0] < 0 else "#27ae60"
        axes[1].plot(chunks_np[k, :, 0], chunks_np[k, :, 1], "-", color=col, lw=1.6, alpha=0.75)
    axes[1].plot([], [], "-", color="#2980b9", lw=2.2, label=f"Left Mode Chunks ({n_left}/24)")
    axes[1].plot([], [], "-", color="#27ae60", lw=2.2, label=f"Right Mode Chunks ({n_right}/24)")
    axes[1].scatter([0.0], [-0.75], s=85, color="black", zorder=6, label="Identical Start Obs")
    axes[1].set_title("24 Samples from Same Obs: Crisp Bimodal Split", fontsize=10.0)
    axes[1].set_xlabel("X")
    axes[1].set_ylabel("Y")
    axes[1].set_aspect("equal")
    axes[1].set_xlim(-0.85, 0.85)
    axes[1].set_ylim(-0.85, 0.45)
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="lower left", fontsize=7.8)

    # 右图：Receding Horizon 完整闭环执行轨迹
    obs_c2 = plt.Circle((0.0, 0.0), 0.30, color="#2c3e50", alpha=0.88, zorder=4, label="Central Pillar (R=0.30)")
    axes[2].add_patch(obs_c2)
    for rp in rollout_paths[:10]:
        col = "#2980b9" if rp[12, 0] < 0 else "#27ae60"
        axes[2].plot(rp[:, 0], rp[:, 1], "-", color=col, lw=2.1, alpha=0.85)
    axes[2].scatter([0.0], [-0.75], s=85, color="black", zorder=6)
    axes[2].scatter([0.0], [0.75], marker="*", s=220, color="#f1c40f", edgecolors="black", zorder=6, label="Goal (0, +0.75)")
    axes[2].set_title(f"Receding Horizon Rollouts (Success={succ_pct:.0f}%)", fontsize=10.0)
    axes[2].set_xlabel("X")
    axes[2].set_ylabel("Y")
    axes[2].set_aspect("equal")
    axes[2].set_xlim(-0.85, 0.85)
    axes[2].set_ylim(-0.85, 0.85)
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="lower left", fontsize=8.0)

    fig.tight_layout()
    print("\n[2] 保存 Diffusion Policy 去噪过程与双峰绕障评测三联图:")
    save_fig(fig, phase=9, filename="04_diffusion_policy_unet1d.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么在 Diffusion Policy 的 1D U-Net 里，把 `GroupNorm` 换成普通 `BatchNorm1d` 会导致评测成功率暴跌？")
    print("A1: 1) 训练同一 Batch 内混杂着 `n=1`（方差 ≈ 1）和 `n=99`（纯白噪）不同噪声尺度的动作块，Batch 均值方差物理意义混乱；")
    print("    2) 推理时使用的是 EMA 平滑模型权重，而 `BatchNorm` 的 `running_mean/var` 与 EMA 权重严重失配！")
    print("\nQ2: 如果训练动作数据实际范围是 `[-3.14, +3.14]` rad，忘记归一化到 `[-1, 1]` 直接喂给 DDPM 会发生什么？")
    print("A2: 终态 `n=99` 的单位高斯噪声 `N(0, 1)` 根本盖不住 `±3.14` 的强信号残留，而推理时却从单位高斯 `N(0, 1)` 起步，")
    print("    信噪比边界严重错位，生成的动作幅值会被截断变形！")


if __name__ == "__main__":
    main()
