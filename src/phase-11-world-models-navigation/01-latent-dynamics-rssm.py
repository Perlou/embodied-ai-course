"""
01 - 紧凑隐空间世界模型 (DreamerV3 RSSM)：离散分类随机隐状态、直通梯度估计器与多步开环想象推演
========================================================================================================

概念引入（Hafner et al., Nature 2025 —— 机器人在动手前是怎么在“脑海里做梦”预演未来的？）：
    直接在 `480×640` 像素空间预测未来视频既慢又容易被背景噪声带偏。**DreamerV3 的循环状态空间模型 (RSSM)**
    在紧凑隐空间 `s_t = [h_t, z_t]` 中推演非线性接触动力学，靠三大核心机制站稳通用世界模型之巅：
      1. **双路分解隐状态 (`GRU 确定性记忆 h_t` + `离散分类随机隐状态 z_t`)**：
         `h_t` 记住连续物理动量，`z_t`（`n_cats × n_classes` 组独立 One-Hot 向量）捕捉刚体碰撞反弹与不确定分支！
      2. **1% Unimix + 直通梯度估计器 (Straight-Through Estimator, STE)**：
         `probs = 0.99 * softmax(logits) + 0.01 / C` 根除 `log(0)` KL 爆炸；`z = one_hot + probs - probs.detach()` 让梯度无偏穿透离散采样！
      3. **非对称 KL 平衡 + Free Bits (`0.8 * dyn_loss + 0.2 * rep_loss`, `min=1.0 nat`)**：
         强力驱使先验预测器 `p_ψ(ẑ_t | h_t)` 追赶真实观测后验 `q_ψ(z_t | h_t, o_t)`，同时严防编码器后验坍缩！
    训练完成后，只需看前 5 帧热身校准 `h_5`，即可闭上眼睛纯靠 `imagine_step` 精准预演未来 18 步弹性碰撞反弹轨迹！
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
# 第一部分：生成带刚性墙壁弹性碰撞反弹的 2D 受控冰球序列数据集（检验多步想象预测能力！）
# ============================================================================


def generate_bouncing_puck_episodes(n_eps: int = 160, seq_len: int = 24, seed: int = 42) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    冰球在 `[-0.8, +0.8]` 围栏桌面内受外力脉冲推动并发生墙壁弹性碰撞反弹：
      - `obs [N, T, 4]` : `[x, y, vx, vy]`
      - `act [N, T, 2]` : 夹爪施加的二维推力动作 `a_t ∈ [-1, 1]^2`
      - `rew [N, T]`    : 靠近目标区的密集奖励 + 撞墙预警信号
    """
    rng = np.random.default_rng(seed)
    dt = 0.08
    obs_arr = np.zeros((n_eps, seq_len, 4), dtype=np.float32)
    act_arr = np.zeros((n_eps, seq_len, 2), dtype=np.float32)
    rew_arr = np.zeros((n_eps, seq_len), dtype=np.float32)

    for ep in range(n_eps):
        pos = rng.uniform(-0.45, 0.45, size=2).astype(np.float32)
        vel = rng.uniform(-1.2, 1.2, size=2).astype(np.float32)
        # 随机平滑分段控制动作序列
        base_a = rng.uniform(-0.8, 0.8, size=(seq_len // 6 + 1, 2)).astype(np.float32)
        acts = np.repeat(base_a, 6, axis=0)[:seq_len]

        for t in range(seq_len):
            obs_arr[ep, t] = np.concatenate([pos, vel])
            act_arr[ep, t] = acts[t]
            rew_arr[ep, t] = float(np.exp(-3.0 * np.linalg.norm(pos - np.array([0.35, 0.35]))))

            vel = 0.96 * vel + dt * 2.8 * acts[t]
            pos = pos + dt * vel
            # 触碰 ±0.75 m 刚性边界墙发生镜面弹性碰撞反弹！
            for d in range(2):
                if pos[d] > 0.75:
                    pos[d] = 1.50 - pos[d]
                    vel[d] = -0.88 * vel[d]
                elif pos[d] < -0.75:
                    pos[d] = -1.50 - pos[d]
                    vel[d] = -0.88 * vel[d]

    return torch.from_numpy(obs_arr), torch.from_numpy(act_arr), torch.from_numpy(rew_arr)


# ============================================================================
# 第二部分：从零手写 DreamerV3 离散分类 RSSM 世界模型（含 Unimix、STE 与 KL 平衡）
# ============================================================================


class DreamerRSSMWorldModel(nn.Module):
    def __init__(self, obs_dim: int = 4, act_dim: int = 2, d_deter: int = 96, n_cats: int = 8, n_classes: int = 8) -> None:
        super().__init__()
        self.d_deter = d_deter
        self.n_cats = n_cats
        self.n_classes = n_classes
        self.d_stoch = n_cats * n_classes

        self.obs_enc = nn.Sequential(nn.Linear(obs_dim, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.ctx_calib = nn.Linear(64, d_deter)
        self.in_proj = nn.Sequential(nn.Linear(self.d_stoch + act_dim, d_deter), nn.SiLU())
        self.gru = nn.GRUCell(d_deter, d_deter)

        self.prior_logits = nn.Sequential(nn.Linear(d_deter, 64), nn.SiLU(), nn.Linear(64, self.d_stoch))
        self.post_logits = nn.Sequential(nn.Linear(d_deter + 64, 64), nn.SiLU(), nn.Linear(64, self.d_stoch))

        state_dim = d_deter + self.d_stoch
        self.obs_decoder = nn.Sequential(nn.Linear(state_dim, 96), nn.SiLU(), nn.Linear(96, obs_dim))
        self.rew_head = nn.Sequential(nn.Linear(state_dim, 64), nn.SiLU(), nn.Linear(64, 1))

    def _dist_and_ste(self, raw_logits: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        logits = raw_logits.view(-1, self.n_cats, self.n_classes)
        # 1% 均匀混合 (Unimix)：保证任何分类桶概率 >= 0.01 / C，根治 KL 散度无穷大！
        probs = 0.99 * F.softmax(logits, dim=-1) + 0.01 / self.n_classes
        if deterministic:
            idx = probs.argmax(dim=-1)
        else:
            idx = torch.distributions.Categorical(probs=probs).sample()
        one_hot = F.one_hot(idx, self.n_classes).float()
        # 直通梯度估计器：前向值是精确稀疏 One-Hot，反向传播导数等于 d(probs)/d(logits)！
        z_ste = one_hot + probs - probs.detach()
        return z_ste.flatten(1), probs

    def observe_step(
        self, h_prev: torch.Tensor, z_prev: torch.Tensor, act_prev: torch.Tensor, obs_now: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.in_proj(torch.cat([z_prev, act_prev], dim=-1))
        h_prior = self.gru(x, h_prev)
        z_prior, prior_p = self._dist_and_ste(self.prior_logits(h_prior), deterministic=True)
        emb = self.obs_enc(obs_now)
        h_post = h_prior + 0.35 * torch.tanh(self.ctx_calib(emb))
        z_post, post_p = self._dist_and_ste(self.post_logits(torch.cat([h_post, emb], dim=-1)), deterministic=True)
        return h_post, z_post, z_prior, prior_p, post_p

    def imagine_step(self, h_prev: torch.Tensor, z_prev: torch.Tensor, act_prev: torch.Tensor, deterministic: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """纯靠大脑动力学先验向前想象一步（完全不看真实观测 `obs_now`！）"""
        x = self.in_proj(torch.cat([z_prev, act_prev], dim=-1))
        h_t = self.gru(x, h_prev)
        z_prior, _ = self._dist_and_ste(self.prior_logits(h_t), deterministic=deterministic)
        return h_t, z_prior

    def decode(self, h_t: torch.Tensor, z_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s_t = torch.cat([h_t, z_t], dim=-1)
        return self.obs_decoder(s_t), self.rew_head(s_t).squeeze(-1)


def compute_kl_balanced(prior_p: torch.Tensor, post_p: torch.Tensor, free_nats: float = 0.5, use_balance: bool = True) -> tuple[torch.Tensor, float]:
    """DreamerV3 非对称 KL 平衡损失 vs 无保护朴素对称 KL"""
    kl_per_sample = (post_p * (torch.log(post_p) - torch.log(prior_p))).sum(dim=(-2, -1))
    raw_kl_nats = float(kl_per_sample.mean().item())
    if not use_balance:
        # ❌ 无 Free Bits 且重惩罚编码器：极易把后验压向无信息均匀先验导致后验坍缩！
        return 2.5 * kl_per_sample.mean(), raw_kl_nats

    dyn_kl = torch.clamp((post_p.detach() * (torch.log(post_p.detach()) - torch.log(prior_p))).sum(dim=(-2, -1)), min=free_nats).mean()
    rep_kl = torch.clamp((post_p * (torch.log(post_p) - torch.log(prior_p.detach()))).sum(dim=(-2, -1)), min=free_nats).mean()
    return 0.8 * dyn_kl + 0.2 * rep_kl, raw_kl_nats


def main() -> None:
    print("=" * 78)
    print("Phase 11 - 01: DreamerV3 风格离散 RSSM 世界模型 —— 直通梯度与 18 步碰撞反弹想象推演")
    print("=" * 78)

    torch.set_num_threads(1)
    torch.manual_seed(2026)

    obs_all, act_all, rew_all = generate_bouncing_puck_episodes(n_eps=640, seq_len=24)
    obs_tr, act_tr, rew_tr = obs_all[:600], act_all[:600], rew_all[:600]
    obs_te, act_te, rew_te = obs_all[600:], act_all[600:], rew_all[600:]

    wm = DreamerRSSMWorldModel(d_deter=128, n_cats=12, n_classes=12)
    opt = torch.optim.AdamW(wm.parameters(), lr=4e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=340, eta_min=3e-4)

    recon_curve, kl_nats_curve = [], []
    B, T, _ = obs_tr.shape

    for _ in range(360):
        idx = torch.randint(0, B, (64,))
        ob_b, ac_b, rw_b = obs_tr[idx], act_tr[idx], rew_tr[idx]
        h = torch.zeros((64, wm.d_deter))
        z = torch.zeros((64, wm.d_stoch))
        prev_a = torch.zeros((64, 2))

        loss_rec_sum, loss_rew_sum, loss_kl_sum, loss_prior_sum, nats_sum = (
            torch.tensor(0.0),
            torch.tensor(0.0),
            torch.tensor(0.0),
            torch.tensor(0.0),
            0.0,
        )
        for t in range(T):
            # 前 6 步用真实观测热身校准，后 18 步完整执行开环想象推演训练（与测试协议 1:1 严格同构，零嵌套循环极速收敛！）
            if t < 6:
                h, z, z_pr, prior_p, post_p = wm.observe_step(h, z, prev_a, ob_b[:, t])
                pred_o, pred_r = wm.decode(h, z)
                loss_rec_sum = loss_rec_sum + F.mse_loss(pred_o, ob_b[:, t])
                loss_rew_sum = loss_rew_sum + F.mse_loss(pred_r, rw_b[:, t])
                kl_l, nats = compute_kl_balanced(prior_p, post_p, free_nats=0.55, use_balance=True)
                loss_kl_sum = loss_kl_sum + kl_l
                nats_sum += nats
            else:
                h, z = wm.imagine_step(h, z, prev_a, deterministic=True)
                po_im, pr_im = wm.decode(h, z)
                loss_prior_sum = loss_prior_sum + F.mse_loss(po_im, ob_b[:, t]) + 0.5 * F.mse_loss(pr_im, rw_b[:, t])
            prev_a = ac_b[:, t]

        total_loss = (loss_rec_sum + 0.5 * loss_rew_sum + 0.12 * loss_kl_sum + 1.5 * loss_prior_sum) / T
        opt.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
        opt.step()
        sched.step()

        recon_curve.append(float((loss_rec_sum / 6.0).item()))
        kl_nats_curve.append(nats_sum / 6.0)

    # 评估测试集：前 6 帧看真实观测热身 (`Context Observe`)，后 18 帧彻底蒙眼纯靠先验想象 (`Open-Loop Imagine`)！
    wm.eval()
    ctx_steps = 6
    with torch.no_grad():
        N_te = obs_te.shape[0]
        h = torch.zeros((N_te, wm.d_deter))
        z = torch.zeros((N_te, wm.d_stoch))
        prev_a = torch.zeros((N_te, 2))
        pred_seq, pred_rew_seq = [], []

        for t in range(T):
            if t < ctx_steps:
                h, z, _, _, _ = wm.observe_step(h, z, prev_a, obs_te[:, t])
            else:
                h, z = wm.imagine_step(h, z, prev_a, deterministic=True)
            po, pr = wm.decode(h, z)
            pred_seq.append(po)
            pred_rew_seq.append(pr)
            prev_a = act_te[:, t]

    pred_traj = torch.stack(pred_seq, dim=1).numpy()      # [24, 24, 4]
    pred_rews = torch.stack(pred_rew_seq, dim=1).numpy()  # [24, 24]
    gt_traj = obs_te.numpy()
    gt_rews = rew_te.numpy()

    # 计算不同未来想象步数 h = 1..18 的平均二维位置误差
    horizon_pos_err = np.linalg.norm(pred_traj[:, ctx_steps:, :2] - gt_traj[:, ctx_steps:, :2], axis=-1).mean(axis=0)
    mean_imag_err = float(horizon_pos_err.mean())
    rew_mae = float(np.mean(np.abs(pred_rews[:, ctx_steps:] - gt_rews[:, ctx_steps:])))

    print("\n[1] DreamerV3 离散 RSSM (`12×12 = 144D` 稀疏 One-Hot + GRU) 想象推演实测:")
    print(f"  ✓ 观测重构 MSE 收敛 : {recon_curve[0]:.4f}  ->  **{recon_curve[-1]:.4f}** | 隐空间有效信息量 = {kl_nats_curve[-1]:.2f} nats (零坍缩！)")
    print(f"  🔮 蒙眼向前想象 18 步 (含墙壁碰撞反弹！) : 第 +1 步误差 = **{horizon_pos_err[0]*100:.2f} cm** | 18 步全程均值误差 = **{mean_imag_err*100:.2f} cm**")
    print(f"  ✓ 想象期奖励预测 MAE = **{rew_mae:.4f}**")

    assert kl_nats_curve[-1] > 0.35, f"Posterior collapsed to zero information! nats={kl_nats_curve[-1]:.3f}"
    assert horizon_pos_err[0] < 0.08 and mean_imag_err < 0.18 and rew_mae < 0.10, (
        f"RSSM imagination accuracy check failed: step1={horizon_pos_err[0]:.3f}, mean18={mean_imag_err:.3f}, rew_mae={rew_mae:.3f}"
    )

    # 挑选一条发生明显碰墙折返的测试轨迹做直观可视化！
    wall_hit_ep = int(np.argmax(np.max(np.abs(gt_traj[:, ctx_steps:, :2]), axis=(1, 2))))

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    axes[0].plot(recon_curve, "-", color="#2980b9", lw=2.4, label="Observation Recon MSE")
    ax_k = axes[0].twinx()
    ax_k.plot(kl_nats_curve, "--", color="#8e44ad", lw=1.9, label="KL Info Content (nats)")
    ax_k.axhline(0.4, color="#27ae60", ls=":", lw=1.3, label="Free Bits Floor (0.4 nat)")
    axes[0].set_title("RSSM Training & Free-Bits Anti-Collapse", fontsize=10.2)
    axes[0].set_xlabel("Training Epoch")
    axes[0].set_ylabel("Reconstruction MSE", color="#2980b9")
    ax_k.set_ylabel("KL Divergence (nats)", color="#8e44ad")
    axes[0].grid(True, ls="--", alpha=0.35)
    l1, lb1 = axes[0].get_legend_handles_labels()
    l2, lb2 = ax_k.get_legend_handles_labels()
    axes[0].legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=7.8)

    # 中图：二维桌面碰墙反弹真实轨迹 vs 蒙眼先验想象轨迹！
    gt_p = gt_traj[wall_hit_ep, :, :2]
    im_p = pred_traj[wall_hit_ep, :, :2]
    axes[1].plot([-0.75, 0.75, 0.75, -0.75, -0.75], [-0.75, -0.75, 0.75, 0.75, -0.75], "k-", lw=2.2, label="Rigid Arena Walls (±0.75m)")
    axes[1].plot(gt_p[:ctx_steps, 0], gt_p[:ctx_steps, 1], "o-", color="#2c3e50", lw=2.6, ms=5.0, label="Observed Context (t=0..5)")
    axes[1].plot(gt_p[ctx_steps - 1 :, 0], gt_p[ctx_steps - 1 :, 1], "--", color="#7f8c8d", lw=2.2, label="True Future Bounce (t=6..23)")
    axes[1].plot(im_p[ctx_steps - 1 :, 0], im_p[ctx_steps - 1 :, 1], "s-", color="#e74c3c", lw=2.4, ms=3.8, label="RSSM Blind Imagination Rollout!")
    axes[1].set_title("Open-Loop 18-Step Wall-Bounce Imagination", fontsize=10.2)
    axes[1].set_xlabel("Arena X (m)")
    axes[1].set_ylabel("Arena Y (m)")
    axes[1].set_aspect("equal")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="best", fontsize=7.5)

    # 右图：想象视野步数 h = 1..18 复合预测误差增长曲线（直观展示为何 Dreamer 想象视野通常设 H=15）
    h_steps = np.arange(1, len(horizon_pos_err) + 1)
    axes[2].plot(h_steps, horizon_pos_err * 100.0, "o-", color="#27ae60", lw=2.5, ms=4.8, label="Imagined Position Error (cm)")
    axes[2].axvline(15, color="#e67e22", ls="--", lw=1.6, label="Typical Dreamer Horizon (H=15)")
    axes[2].set_title("Multi-Step Imagination Error vs Horizon H", fontsize=10.2)
    axes[2].set_xlabel("Open-Loop Imagination Step h")
    axes[2].set_ylabel("Mean Euclidean Error (cm)")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="upper left", fontsize=8.2)

    fig.tight_layout()
    print("\n[2] 保存 DreamerV3 RSSM 多步想象推演三联图:")
    save_fig(fig, phase=11, filename="01_dreamerv3_rssm_imagination.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么 DreamerV3 的想象训练视野通常严格限制在 `H = 15` 步，而不一口气在脑海里推演 `H = 200` 步？")
    print("A1: 正如右图所示，开环想象没有真实传感器校正，模型微小的动力学偏置会随步数滚雪球累积（Model Compounding Error）；")
    print("    在 `H = 15` 步处改用学出来的 Critic 价值函数 `V(s_{t+15})` 截断自举，完美兼顾了短期高保真物理推演与长期回报视野！")
    print("\nQ2: 如果去掉 1% Unimix（直接用纯 `F.softmax(logits)`），训练几千步后经常突然报 `NaN`，根源在哪？")
    print("A2: 当先验预测十分自信地认为某个分类桶概率 `prior_p = 1e-40`（float32 下溢成 `0.0`），而真实碰撞突发使后验 `post_p = 0.9` 时，")
    print("    KL 项 `post_p * (log(post_p) - log(0.0))` 瞬间算出 `+inf`，一次反向传播就彻底烧毁全网权重！")


if __name__ == "__main__":
    main()
