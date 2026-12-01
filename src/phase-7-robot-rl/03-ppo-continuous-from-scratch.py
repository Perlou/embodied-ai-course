"""
03 - 连续动作 PPO + GAE 从零纯 PyTorch 单文件实现：正交初始化、超时价值自举与双连杆机械臂随机追点
====================================================================================================

概念引入（机器人强化学习的绝对工业霸主 —— Proximal Policy Optimization）：
    从宇树 G1 人形行走、ANYmal 四足越野到灵巧手掌内转魔方，95% 仿真训练产线背后跑的都是同一套连续 PPO 骨架：
      1. **广义优势估计 (GAE-λ)**：`A_t = δ_t + γλ (1 - term_t) A_{t+1}`，
         ⚠️ **核心红线**：超时截断 (`truncated=True`) 绝不是死亡 (`terminated=True`)！必须在环境重置前对超时末态用
         `γ * V(s_{t+1})` 做价值自举，否则 Critic 误以为每到第 T 步天塌归零，策略在超时前疯狂摆烂！
      2. **正交权重初始化 (Orthogonal Init)**：隐藏层增益 `sqrt(2)`，策略均值输出层增益缩小 100 倍 (`gain=0.01`)，
         确保第 0 轮初始策略各方向探索对称零偏置；
      3. **PPO-Clip 近端裁剪目标**：`min(r_t(θ) A_t, clip(r_t(θ), 1-ε, 1+ε) A_t)` 搭配小批次优势重归一化与目标 KL 早停保护！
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
# 第一部分：高并发 2-DoF 旋转关节机械臂随机目标追踪环境（带精确超时自动重置与末态观测保留）
# ============================================================================


class BatchedPlanarArmReachEnv:
    """支持 N_env 并行的 2-DoF 机械臂关节 PD 随机追点环境，严格区分 `terminated` 与 `truncated`"""

    def __init__(self, num_envs: int = 128) -> None:
        self.num_envs = num_envs
        self.l1, self.l2 = 0.28, 0.24
        self.dt = 0.04
        self.max_steps = 50
        self.q_default = torch.tensor([0.55, 0.95])

        self.q = torch.zeros((num_envs, 2))
        self.qd = torch.zeros((num_envs, 2))
        self.goal_xy = torch.zeros((num_envs, 2))
        self.steps = torch.zeros(num_envs, dtype=torch.long)
        self.reset_mask(torch.ones(num_envs, dtype=torch.bool))

    def _fk(self, q: torch.Tensor) -> torch.Tensor:
        q1, q12 = q[:, 0], q[:, 0] + q[:, 1]
        x = self.l1 * torch.cos(q1) + self.l2 * torch.cos(q12)
        y = self.l1 * torch.sin(q1) + self.l2 * torch.sin(q12)
        return torch.stack([x, y], dim=-1)

    def reset_mask(self, mask: torch.Tensor) -> None:
        n = int(mask.sum().item())
        if n == 0:
            return
        self.q[mask] = self.q_default + 0.25 * (2.0 * torch.rand((n, 2)) - 1.0)
        self.qd[mask] = 0.0
        # 在扇形可达工作空间采样随机二维目标点 (r ∈ [0.22, 0.46] m, θ ∈ [0.35, 1.95] rad)
        r = 0.22 + 0.24 * torch.rand(n)
        ang = 0.35 + 1.60 * torch.rand(n)
        self.goal_xy[mask] = torch.stack([r * torch.cos(ang), r * torch.sin(ang)], dim=-1)
        self.steps[mask] = 0

    def get_obs(self) -> torch.Tensor:
        ee = self._fk(self.q)
        return torch.cat([torch.cos(self.q), torch.sin(self.q), self.qd * 0.2, ee - self.goal_xy, self.goal_xy], dim=-1)

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        act = torch.clamp(action, -1.0, 1.0)
        q_des = self.q_default + 1.15 * act
        # 内部 4 子步高频 PD 阻尼积分
        sub_dt = self.dt / 4.0
        for _ in range(4):
            qdd = 42.0 * (q_des - self.q) - 7.5 * self.qd
            self.qd = torch.clamp(self.qd + sub_dt * qdd, -8.0, 8.0)
            self.q = torch.clamp(self.q + sub_dt * self.qd, -2.6, 2.6)

        self.steps += 1
        ee = self._fk(self.q)
        dist = torch.linalg.norm(ee - self.goal_xy, dim=-1)
        reward = 0.55 * torch.exp(-4.5 * dist) + 0.45 * torch.exp(-26.0 * dist) - 0.005 * act.pow(2).sum(dim=-1)

        terminated = torch.zeros(self.num_envs, dtype=torch.bool)  # 点位跟踪无碰撞死亡，仅超时截断
        truncated = self.steps >= self.max_steps

        # 关键细节：先保存重置前的真实末态观测 `terminal_obs` 供 GAE 计算超时自举价值 V(s_T)！
        terminal_obs = self.get_obs().clone()
        done = terminated | truncated
        self.reset_mask(done)
        return self.get_obs(), reward, terminated, truncated, terminal_obs, dist


# ============================================================================
# 第二部分：CleanRL 级正交初始化 Actor-Critic 与 GAE 超时自举引擎
# ============================================================================


def layer_init(layer: nn.Linear, std: float = math.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ContinuousActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 10, act_dim: int = 2) -> None:
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, 64)),
            nn.Tanh(),
            layer_init(nn.Linear(64, act_dim), std=0.01),  # 0.01 增益保证初始均值接近 0！
        )
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -0.4))

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor_mean(x)
        logstd = self.actor_logstd.expand_as(mean)
        std = torch.exp(logstd)
        if action is None:
            action = mean + std * torch.randn_like(mean)
        logprob = -0.5 * (((action - mean) / std).pow(2) + 2.0 * logstd + math.log(2.0 * math.pi)).sum(dim=-1)
        entropy = (0.5 + 0.5 * math.log(2.0 * math.pi) + logstd).sum(dim=-1)
        return action, logprob, entropy, self.get_value(x)


def compute_gae_with_truncation(
    rewards: torch.Tensor,
    values: torch.Tensor,
    terminated: torch.Tensor,
    truncated: torch.Tensor,
    bootstrap_next_values: torch.Tensor,
    gamma: float = 0.98,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    严格区分 `terminated` 与 `truncated` 的广义优势估计 (GAE)：
        - 若 `terminated[t] == 1`（真死亡）：未来价值为 0，GAE 递推截断；
        - 若 `truncated[t] == 1`（超时重置）：一步 TD 残差加上超时末态自举价值 `γ * V(s_{terminal})`，随后截断跨回合递推！
    """
    T, N = rewards.shape
    advantages = torch.zeros_like(rewards)
    lastgaelam = torch.zeros(N)
    for t in reversed(range(T)):
        non_term = 1.0 - terminated[t].float()
        non_done = 1.0 - (terminated[t] | truncated[t]).float()
        delta = rewards[t] + gamma * bootstrap_next_values[t] * non_term - values[t]
        lastgaelam = delta + gamma * gae_lambda * non_done * lastgaelam
        advantages[t] = lastgaelam
    returns = advantages + values
    return advantages, returns


def main() -> None:
    print("=" * 78)
    print("Phase 7 - 03: 从零手写连续控制 PPO + GAE —— 正交初始化、超时自举与双连杆追点训练")
    print("=" * 78)

    torch.manual_seed(2026)
    np.random.seed(2026)

    # 1. 单元测试：严格验证 GAE 在 `truncated=True` 时包含 γ*V(s_T) 而在 `terminated=True` 时归零
    r_test = torch.tensor([[1.0, 1.0]])
    v_test = torch.tensor([[2.0, 2.0]])
    v_next_test = torch.tensor([[10.0, 10.0]])
    term_test = torch.tensor([[True, False]])
    trunc_test = torch.tensor([[False, True]])
    adv_test, _ = compute_gae_with_truncation(r_test, v_test, term_test, trunc_test, v_next_test, gamma=0.9)
    # 环境 0 真死亡：δ = 1 + 0 - 2 = -1；环境 1 超时截断：δ = 1 + 0.9*10 - 2 = +8.0！
    assert torch.allclose(adv_test, torch.tensor([[-1.0, 8.0]]), atol=1e-6)

    # 2. 训练 128 并行机械臂 85 轮 PPO（总交互步数 128 * 32 * 85 ≈ 34.8 万步，CPU 仅需 ~2 秒！）
    num_envs, rollout_steps, num_updates = 128, 32, 85
    env = BatchedPlanarArmReachEnv(num_envs=num_envs)
    agent = ContinuousActorCritic(obs_dim=10, act_dim=2)
    optimizer = torch.optim.Adam(agent.parameters(), lr=3e-3, eps=1e-5)

    obs = env.get_obs()
    reward_hist, err_cm_hist, kl_hist = [], [], []

    for _ in range(num_updates):
        b_obs = torch.zeros((rollout_steps, num_envs, 10))
        b_act = torch.zeros((rollout_steps, num_envs, 2))
        b_logp = torch.zeros((rollout_steps, num_envs))
        b_rew = torch.zeros((rollout_steps, num_envs))
        b_val = torch.zeros((rollout_steps, num_envs))
        b_next_val = torch.zeros((rollout_steps, num_envs))
        b_term = torch.zeros((rollout_steps, num_envs), dtype=torch.bool)
        b_trunc = torch.zeros((rollout_steps, num_envs), dtype=torch.bool)
        step_dists = []

        for t in range(rollout_steps):
            b_obs[t] = obs
            with torch.no_grad():
                act, lp, _, val = agent.get_action_and_value(obs)
            next_obs, rew, term, trunc, term_obs, dist = env.step(act)

            with torch.no_grad():
                # 若发生超时重置，取重置前真实末态 `term_obs` 的价值做自举！
                real_next_obs = torch.where(trunc.unsqueeze(-1), term_obs, next_obs)
                next_val = agent.get_value(real_next_obs)

            b_act[t], b_logp[t], b_rew[t], b_val[t], b_next_val[t] = act, lp, rew, val, next_val
            b_term[t], b_trunc[t] = term, trunc
            step_dists.append(float(dist.mean().item()) * 100.0)
            obs = next_obs

        advantages, returns = compute_gae_with_truncation(b_rew, b_val, b_term, b_trunc, b_next_val)

        # 展平为 (T*N, ...) 做 4 个 Epoch 小批次裁剪优化
        flat_obs = b_obs.reshape(-1, 10)
        flat_act = b_act.reshape(-1, 2)
        flat_logp = b_logp.reshape(-1)
        flat_adv = advantages.reshape(-1)
        flat_ret = returns.reshape(-1)

        batch_size = flat_obs.shape[0]
        minibatch_size = 512
        approx_kl_val = 0.0
        for _ in range(4):
            perm = torch.randperm(batch_size)
            for start in range(0, batch_size, minibatch_size):
                mb_idx = perm[start : start + minibatch_size]
                _, newlogp, entropy, newval = agent.get_action_and_value(flat_obs[mb_idx], flat_act[mb_idx])
                logratio = newlogp - flat_logp[mb_idx]
                ratio = logratio.exp()

                with torch.no_grad():
                    approx_kl_val = float(((ratio - 1.0) - logratio).mean().item())

                mb_adv = flat_adv[mb_idx]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 0.8, 1.2)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = 0.5 * (newval - flat_ret[mb_idx]).pow(2).mean()
                loss = pg_loss + 0.5 * v_loss - 0.004 * entropy.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()
            if approx_kl_val > 0.03:
                break

        reward_hist.append(float(b_rew.mean().item()))
        err_cm_hist.append(float(np.mean(step_dists)))
        kl_hist.append(approx_kl_val)

    # 3. 确定性评估：测试 64 个随机未见目标点的稳态到达误差与成功率 (< 2.5 cm)
    eval_env = BatchedPlanarArmReachEnv(num_envs=64)
    eval_obs = eval_env.get_obs()
    sample_trajs = [[] for _ in range(4)]
    for _ in range(eval_env.max_steps):
        for k in range(4):
            sample_trajs[k].append(eval_env._fk(eval_env.q)[k].numpy().copy())
        with torch.no_grad():
            act_det = agent.actor_mean(eval_obs)
        eval_obs, _, _, _, _, final_dists = eval_env.step(act_det)

    final_err_cm = float(final_dists.mean().item() * 100.0)
    succ_rate = float((final_dists < 0.028).float().mean().item() * 100.0)
    assert final_err_cm < 2.2 and succ_rate >= 90.0, f"PPO failed to converge: err={final_err_cm:.2f}cm, succ={succ_rate:.1f}%"

    print("\n[1] 连续控制 PPO (128 并行环境 × 85 轮更新 = 34.8 万步) 收敛报告:")
    print(f"  ✓ 第 1 轮平均跟踪误差 : {err_cm_hist[0]:.2f} cm  ->  第 85 轮训练期误差 : {err_cm_hist[-1]:.2f} cm")
    print(f"  ✓ 64 组未见随机目标确定性评估 : 稳态平均误差 = **{final_err_cm:.2f} cm** | 达标成功率 (<2.8cm) = **{succ_rate:.1f}%**")

    # 4. 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.8))

    axes[0].plot(reward_hist, "-", color="#27ae60", lw=2.4, label="Mean Step Reward")
    axes[0].set_title("PPO Training Return Curve (128 Envs)", fontsize=10.5)
    axes[0].set_xlabel("PPO Update Iteration")
    axes[0].set_ylabel("Mean Step Reward")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="lower right")

    ax_err = axes[1]
    ax_err.plot(err_cm_hist, "-", color="#2980b9", lw=2.4, label="Tracking Error (cm)")
    ax_err.axhline(final_err_cm, color="#e74c3c", ls="--", lw=1.6, label=f"Final Eval Steady Error ({final_err_cm:.2f} cm)")
    ax_err.set_title("End-Effector Tracking Error Convergence", fontsize=10.5)
    ax_err.set_xlabel("PPO Update Iteration")
    ax_err.set_ylabel("Mean Euclidean Distance (cm)")
    ax_err.grid(True, ls="--", alpha=0.35)
    ax_err.legend(loc="upper right", fontsize=8.4)

    colors = ["#e74c3c", "#2980b9", "#27ae60", "#8e44ad"]
    eval_goals = eval_env.goal_xy[:4].numpy()
    # 注意最后一帧刚触发自动重置，所以目标点从轨迹收敛终点旁验证或单独回放 4 条无重置轨迹
    demo_env = BatchedPlanarArmReachEnv(num_envs=4)
    demo_obs = demo_env.get_obs()
    demo_goals = demo_env.goal_xy.numpy().copy()
    demo_paths = [[] for _ in range(4)]
    for _ in range(45):
        ee_now = demo_env._fk(demo_env.q).numpy()
        for k in range(4):
            demo_paths[k].append(ee_now[k])
        with torch.no_grad():
            demo_obs, _, _, _, _, _ = demo_env.step(agent.actor_mean(demo_obs))

    for k in range(4):
        pth = np.array(demo_paths[k])
        axes[2].plot(pth[:, 0], pth[:, 1], "-", color=colors[k], lw=2.3, label=f"Rollout #{k + 1}")
        axes[2].scatter(pth[0, 0], pth[0, 1], s=45, color=colors[k], alpha=0.6)
        axes[2].scatter(demo_goals[k, 0], demo_goals[k, 1], marker="*", s=190, color=colors[k], edgecolors="black", zorder=6)
    axes[2].set_title("Trained PPO Policy Multi-Goal Trajectories", fontsize=10.5)
    axes[2].set_xlabel("Workspace X (m)")
    axes[2].set_ylabel("Workspace Y (m)")
    axes[2].set_aspect("equal")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="lower left", fontsize=8.2)

    fig.tight_layout()
    print("\n[2] 保存连续 PPO + GAE 训练收敛与轨迹图:")
    save_fig(fig, phase=7, filename="03_ppo_continuous_arm_reach.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么 PPO 的 Actor 输出层正交初始化标准差要设成 `0.01`（比隐藏层 `sqrt(2)` 小 140 倍）？")
    print("A1: 若输出层用默认 `sqrt(2)` 初始化，未经训练的网络面对不同状态会直接输出偏向 `+2` 或 `-2` 的强固执均值，")
    print("    使策略在开局就死锁在关节限位角落；设为 `0.01` 能保证初始均值恒在 `0` 附近，各方向探索概率完全均等！")
    print("\nQ2: 如果小批次更新中监控到 `approx_kl` 经常飙升超过 `0.05`，说明什么？该如何保护？")
    print("A2: 说明学习率偏大或 Epoch 过多导致新旧策略分布偏离过远（即使有 Clip 也会在多轮更新后滑出信任域）；")
    print("    工业库（如 `rsl_rl`）会开启 Early Stopping 或自适应学习率：当 `KL > 1.5 * target_kl` 时自动将 lr 除以 1.5！")


if __name__ == "__main__":
    main()
