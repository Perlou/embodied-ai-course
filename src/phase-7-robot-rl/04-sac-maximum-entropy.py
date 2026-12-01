"""
04 - 最大熵 Off-Policy SAC 单文件实现：双 Critic 防过估计、重参数化与自动温度调节 (Soft Actor-Critic)
========================================================================================================

概念引入（真机样本效率之王 —— 为什么真机微调与离线数据融合首选 SAC 而非 PPO？）：
    PPO 每更新一轮就要把刚采到的珍贵交互数据全部扔进垃圾桶（On-Policy），在单台物理真机上根本采不起几千万步！
    **Soft Actor-Critic (SAC)** 凭借三大精妙设计把样本效率提升了整整一个数量级：
      1. **经验回放池 (Replay Buffer)**：历史几十万步真实交互反复重用几百次；
      2. **截断双 Q 网络 (`min(Q1, Q2)`) + Polyak 软目标网络**：彻底扼杀连续动作下的 Q 值虚高自激爆炸；
      3. **最大熵目标与拉格朗日对偶自动温度调节 (`log_alpha`)**：
         当策略探索不足 (`-log π < H_target`) 时自动升温鼓励探索；当策略学会技能后自动降温收敛到毫米级精度！
"""

from __future__ import annotations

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
# 第一部分：轻量级连续机械臂末端控制环境与张量环形经验回放池 (ReplayBuffer)
# ============================================================================


class PlanarReachSingleEnv:
    """用于高样本效率 Off-Policy SAC 测试的 2D 受控末端随机追点环境"""

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.dt = 0.05
        self.max_steps = 45
        self.pos = np.zeros(2, dtype=np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.goal = np.zeros(2, dtype=np.float32)
        self.steps = 0

    def reset(self) -> np.ndarray:
        self.pos = self.rng.uniform(-0.28, 0.28, size=2).astype(np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.goal = self.rng.uniform(-0.30, 0.30, size=2).astype(np.float32)
        self.steps = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        return np.concatenate([self.pos - self.goal, self.vel * 0.3, self.goal]).astype(np.float32)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, float]:
        a = np.clip(action, -1.0, 1.0).astype(np.float32)
        acc = 5.5 * a - 2.4 * self.vel
        self.vel = np.clip(self.vel + self.dt * acc, -2.5, 2.5)
        self.pos = np.clip(self.pos + self.dt * self.vel, -0.5, 0.5)
        self.steps += 1

        dist = float(np.linalg.norm(self.pos - self.goal))
        reward = float(1.2 * math.exp(-5.5 * dist) + 0.8 * math.exp(-28.0 * dist) - 0.01 * np.sum(a**2))
        truncated = self.steps >= self.max_steps
        return self._obs(), reward, False, truncated, dist


class ReplayBuffer:
    def __init__(self, capacity: int, obs_dim: int, act_dim: int) -> None:
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.term = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def add(self, o: np.ndarray, a: np.ndarray, r: float, no: np.ndarray, term: bool) -> None:
        self.obs[self.ptr] = o
        self.act[self.ptr] = a
        self.rew[self.ptr] = r
        self.next_obs[self.ptr] = no
        self.term[self.ptr] = float(term)
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
        idx = rng.integers(0, self.size, size=batch_size)
        return (
            torch.from_numpy(self.obs[idx]),
            torch.from_numpy(self.act[idx]),
            torch.from_numpy(self.rew[idx]),
            torch.from_numpy(self.next_obs[idx]),
            torch.from_numpy(self.term[idx]),
        )


# ============================================================================
# 第二部分：Tanh-Squashed Gaussian Actor + 双 Q Critic + 自动温度对偶调节器
# ============================================================================


class SquashedGaussianActor(nn.Module):
    LOG_STD_MIN, LOG_STD_MAX = -5.0, 2.0

    def __init__(self, obs_dim: int = 6, act_dim: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.mu_head = nn.Linear(64, act_dim)
        self.log_std_head = nn.Linear(64, act_dim)

    def sample(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(obs)
        mu = self.mu_head(h)
        if deterministic:
            return torch.tanh(mu), torch.zeros(obs.shape[0])
        log_std = torch.clamp(self.log_std_head(h), self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = log_std.exp()
        # 重参数化技巧 (rsample)：使梯度能穿透随机采样流回 mu 和 log_std！
        u = mu + std * torch.randn_like(mu)
        action = torch.tanh(u)
        base_lp = -0.5 * (((u - mu) / std).pow(2) + 2.0 * log_std + math.log(2.0 * math.pi))
        log_det = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))
        log_prob = (base_lp - log_det).sum(dim=-1)
        return action, log_prob


class TwinQCritic(nn.Module):
    def __init__(self, obs_dim: int = 6, act_dim: int = 2) -> None:
        super().__init__()
        self.q1 = nn.Sequential(nn.Linear(obs_dim + act_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
        self.q2 = nn.Sequential(nn.Linear(obs_dim + act_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xu = torch.cat([obs, act], dim=-1)
        return self.q1(xu).squeeze(-1), self.q2(xu).squeeze(-1)


def main() -> None:
    print("=" * 78)
    print("Phase 7 - 04: 最大熵 SAC 单文件实现 —— 仅仅 4500 步环境交互学会随机点位跟踪！")
    print("=" * 78)

    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    obs_dim, act_dim = 6, 2
    env = PlanarReachSingleEnv(seed=42)
    rb = ReplayBuffer(capacity=20000, obs_dim=obs_dim, act_dim=act_dim)

    actor = SquashedGaussianActor(obs_dim, act_dim)
    critic = TwinQCritic(obs_dim, act_dim)
    critic_target = TwinQCritic(obs_dim, act_dim)
    critic_target.load_state_dict(critic.state_dict())

    # 自动温度系数 α = exp(log_alpha)，目标熵 H_target = -dim(A) = -2.0
    target_entropy = -float(act_dim)
    log_alpha = torch.tensor(math.log(0.25), requires_grad=True)

    q_opt = torch.optim.Adam(critic.parameters(), lr=3e-3)
    pi_opt = torch.optim.Adam(actor.parameters(), lr=2.5e-3)
    alpha_opt = torch.optim.Adam([log_alpha], lr=3e-3)

    gamma, tau_polyak = 0.96, 0.02
    total_env_steps = 4500
    warmup_steps = 300
    batch_size = 128

    obs = env.reset()
    ep_return = 0.0
    ep_returns, ep_steps_x, alpha_hist, entropy_hist, q_bias_diff_hist = [], [], [], [], []

    for step in range(1, total_env_steps + 1):
        if step <= warmup_steps:
            act = rng.uniform(-1.0, 1.0, size=act_dim).astype(np.float32)
        else:
            with torch.no_grad():
                act_t, _ = actor.sample(torch.from_numpy(obs).unsqueeze(0))
                act = act_t.squeeze(0).numpy()

        next_obs, rew, term, trunc, _ = env.step(act)
        # 严格注意：仅 `term=True` 时 Q 目标才乘 0；超时 `trunc=True` 必须保留 Q 自举！
        rb.add(obs, act, rew, next_obs, term)
        ep_return += rew
        obs = next_obs

        if term or trunc:
            ep_returns.append(ep_return)
            ep_steps_x.append(step)
            ep_return = 0.0
            obs = env.reset()

        if step > warmup_steps and step % 2 == 0:
            for _ in range(2):
                b_o, b_a, b_r, b_no, b_term = rb.sample(batch_size, rng)
                alpha = log_alpha.exp().detach()

                with torch.no_grad():
                    next_a, next_lp = actor.sample(b_no)
                    q1_t, q2_t = critic_target(b_no, next_a)
                    min_q_t = torch.min(q1_t, q2_t) - alpha * next_lp
                    y = b_r + gamma * (1.0 - b_term) * min_q_t
                    max_vs_min_gap = float((torch.max(q1_t, q2_t) - torch.min(q1_t, q2_t)).mean().item())

                q1, q2 = critic(b_o, b_a)
                q_loss = F.mse_loss(q1, y) + F.mse_loss(q2, y)
                q_opt.zero_grad()
                q_loss.backward()
                q_opt.step()

                # 更新 Actor：最大化 E[min(Q1, Q2) - α log π(a|s)]
                pi_a, pi_lp = actor.sample(b_o)
                q1_pi, q2_pi = critic(b_o, pi_a)
                min_q_pi = torch.min(q1_pi, q2_pi)
                pi_loss = (alpha * pi_lp - min_q_pi).mean()
                pi_opt.zero_grad()
                pi_loss.backward()
                pi_opt.step()

                # 对偶梯度更新温度系数 α：J(α) = E[-α * (log π + H_target)]
                alpha_loss = -(log_alpha.exp() * (pi_lp.detach() + target_entropy)).mean()
                alpha_opt.zero_grad()
                alpha_loss.backward()
                alpha_opt.step()

                # Polyak 指数移动平均软更新 Target Critic
                with torch.no_grad():
                    for p, p_targ in zip(critic.parameters(), critic_target.parameters()):
                        p_targ.data.mul_(1.0 - tau_polyak).add_(tau_polyak * p.data)

            alpha_hist.append(float(log_alpha.exp().item()))
            entropy_hist.append(float(-pi_lp.mean().item()))
            q_bias_diff_hist.append(max_vs_min_gap)

    # 评估 40 个未见随机目标点：仅仅 4500 步交互（不到 PPO 的 1/70 样本量！）即达到厘米级精度！
    eval_env = PlanarReachSingleEnv(seed=999)
    eval_dists = []
    for _ in range(40):
        eo = eval_env.reset()
        d_last = 1.0
        for _ in range(eval_env.max_steps):
            with torch.no_grad():
                ea, _ = actor.sample(torch.from_numpy(eo).unsqueeze(0), deterministic=True)
            eo, _, _, _, d_last = eval_env.step(ea.squeeze(0).numpy())
        eval_dists.append(d_last)

    mean_eval_cm = float(np.mean(eval_dists) * 100.0)
    succ_rate = float(np.mean(np.array(eval_dists) < 0.03) * 100.0)
    assert mean_eval_cm < 2.2 and succ_rate >= 90.0, f"SAC failed: err={mean_eval_cm:.2f}cm, succ={succ_rate:.1f}%"
    assert alpha_hist[-1] < alpha_hist[0], "Temperature alpha should automatically anneal down as policy converges!"

    print("\n[1] Off-Policy SAC 极高样本效率实测报告 (总计仅 4,500 步环境交互！):")
    print(f"  ✓ 回合总回报跃升 : 首 5 回合均值 {np.mean(ep_returns[:5]):.2f}  ->  末 10 回合均值 {np.mean(ep_returns[-10:]):.2f}")
    print(f"  ✓ 自动温度系数自适应退火 : 初始 α = {alpha_hist[0]:.3f}  ->  收敛期 α = {alpha_hist[-1]:.4f}")
    print(f"  ✓ 40 组未见随机目标确定性评估 : 稳态误差 = **{mean_eval_cm:.2f} cm** | 成功率 (<3cm) = **{succ_rate:.1f}%**")

    # 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.8))

    axes[0].plot(ep_steps_x, ep_returns, "o-", color="#27ae60", ms=3.0, lw=1.6, alpha=0.85, label="Episode Return")
    axes[0].axvline(warmup_steps, color="#7f8c8d", ls=":", lw=1.4, label="Random Warmup End (300 steps)")
    axes[0].set_title("SAC Sample Efficiency (Converges in <4,500 Steps!)", fontsize=10.2)
    axes[0].set_xlabel("Total Environment Steps")
    axes[0].set_ylabel("Episode Return")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=8.2)

    ax_a = axes[1]
    ax_a.plot(alpha_hist, "-", color="#e67e22", lw=2.3, label="Temperature alpha (Auto-Annealed)")
    ax_a.set_title("Dual Automatic Temperature & Policy Entropy", fontsize=10.2)
    ax_a.set_xlabel("Gradient Update Pair")
    ax_a.set_ylabel("Temperature alpha", color="#e67e22")
    ax_a.grid(True, ls="--", alpha=0.35)
    ax_ent = ax_a.twinx()
    ax_ent.plot(entropy_hist, "-", color="#2980b9", lw=1.4, alpha=0.65, label="Policy Entropy H(pi)")
    ax_ent.axhline(target_entropy, color="#2980b9", ls="--", lw=1.3, label=f"Target Entropy ({target_entropy:.1f})")
    ax_ent.set_ylabel("Entropy -E[log pi]", color="#2980b9")
    lines1, labels1 = ax_a.get_legend_handles_labels()
    lines2, labels2 = ax_ent.get_legend_handles_labels()
    ax_a.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=7.6)

    axes[2].plot(q_bias_diff_hist, "-", color="#8e44ad", lw=1.8, label="E[max(Q1,Q2) - min(Q1,Q2)] Suppressed Bias")
    axes[2].set_title("Clipped Double-Q Overestimation Suppression", fontsize=10.2)
    axes[2].set_xlabel("Gradient Update Pair")
    axes[2].set_ylabel("Twin Critic Discrepancy")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    print("\n[2] 保存 SAC 样本效率、自动温度退火与双 Q 抑制图:")
    save_fig(fig, phase=7, filename="04_sac_maximum_entropy.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 既然 SAC 仅需 4500 步就收敛（比 PPO 省 70 倍采样），为什么人形/四足仿真训练依然清一色用 PPO 而不用 SAC？")
    print("A1: 因为在 GPU 并行仿真器（`MJX` / `Isaac Lab` 4096 环境）中，物理采样近乎免费（每秒 50 万步），")
    print("    此时 SAC 维护巨型 `ReplayBuffer` 加上高 UTD 多步串行梯度更新反而成了挂钟时间瓶颈；")
    print("    相反，在**真实物理机械臂在线微调**（采样极贵、每秒仅 20 步）时，SAC / RLPD 则是无可替代的唯一选择！")
    print("\nQ2: 在更新 Actor 时，为什么不能用 `torch.no_grad()` 采动作，也不能直接用 `dist.sample()`？")
    print("A2: SAC 的策略梯度是路径导数（Pathwise Derivative）`∇_θ Q(s, tanh(μ_θ(s) + σ_θ(s) ξ))`，")
    print("    必须通过重参数化 `rsample` 保留计算图，让 Critic 对动作的梯度 `∂Q/∂a` 直接反向传播回 Actor 参数 θ！")


if __name__ == "__main__":
    main()
