"""
05 - 目标条件策略与事后经验回放：用 HER (`future` 重标记) 攻克纯稀疏奖励推物块难题 (Hindsight Experience Replay)
====================================================================================================================

概念引入（如果不想苦苦调几十个奖励权重，能不能只给 `成功=0 / 未成功=-1` 纯稀疏奖励？）：
    在三维空间推物块 (Planar Object Pushing) 中，如果仅当物块进入目标圆（半径 3.5cm）才给 `0` 分、其余每步全给 `-1` 分：
      • ❌ **普通 Off-Policy 算法 (DDPG / TD3)**：随机乱挥的夹爪碰巧把物块推到指定目标圆的概率低于千分之一，
           经验池里 99.9% 全是清一色 `-1` 分，Critic 梯度恒为零，训练彻底死水一潭！
      • ✅ **事后经验回放 (HER, Andrychowicz et al. 2017)**：虽然这次把物块从 A 推歪到了 B（没进目标 G），
           但事后回看——**“假如当初老板下达的目标本来就是 B 呢？那我刚才这顿操作岂不是满分神操作！”**
           用轨迹未来时刻实际达到的物块位置 `ag_{t + Δ}` 替换原始目标 `g`（`future` 策略，`k=4`），瞬间把零分废片变废为宝！
      • ⚠️ **工业必防深坑**：若一整局夹爪根本没碰到物块（`ag_t` 原地未动），盲目重标记会让网络学出“原地躺平就能拿满分”的幻觉！
           工程上必须只对物块发生有效位移的片段优先激发交互探索！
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
# 第一部分：纯稀疏奖励 2D 桌面推物块环境 (FetchPush 精简物理复刻版)
# ============================================================================


class SparsePlanarPushEnv:
    """
    夹爪 (gripper) 在桌面上推动圆盘物块 (puck) 到随机目标点 (desired_goal)：
      - 状态 s ∈ R^4 : [gripper_xy, puck_xy]
      - 达成目标 ag ∈ R^2 : puck_xy
      - 稀疏奖励 r(ag, g) : 若 ||ag - g|| < 0.045 m 则为 `0.0`，否则恒为 `-1.0`！（零稠密距离引导！）
    """

    SUCCESS_THRESH = 0.045

    def __init__(self, seed: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.max_steps = 28
        self.gripper = np.zeros(2, dtype=np.float32)
        self.puck = np.zeros(2, dtype=np.float32)
        self.goal = np.zeros(2, dtype=np.float32)
        self.steps = 0

    @classmethod
    def compute_sparse_reward(cls, achieved_goal: np.ndarray, desired_goal: np.ndarray) -> np.ndarray:
        dist = np.linalg.norm(achieved_goal - desired_goal, axis=-1)
        return np.where(dist < cls.SUCCESS_THRESH, 0.0, -1.0).astype(np.float32)

    def reset(self) -> dict[str, np.ndarray]:
        self.gripper = np.array([0.0, 0.0], dtype=np.float32)
        # 物块出生在夹爪附近 (半径 5~8cm)，使随机探索约有 ~35% 概率碰动它，但碰进随机目标点概率 < 2%！
        ang_p = self.rng.uniform(0.0, 2.0 * np.pi)
        r_p = self.rng.uniform(0.045, 0.075)
        self.puck = np.array([r_p * np.cos(ang_p), r_p * np.sin(ang_p)], dtype=np.float32)

        ang_g = self.rng.uniform(0.0, 2.0 * np.pi)
        r_g = self.rng.uniform(0.10, 0.22)
        self.goal = np.array([r_g * np.cos(ang_g), r_g * np.sin(ang_g)], dtype=np.float32)
        self.steps = 0
        return self._get_dict()

    def _get_dict(self) -> dict[str, np.ndarray]:
        obs = np.concatenate([self.gripper, self.puck, self.puck - self.gripper]).astype(np.float32)
        return {
            "obs": obs,
            "achieved_goal": self.puck.copy(),
            "desired_goal": self.goal.copy(),
        }

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool]:
        delta = np.clip(action, -1.0, 1.0).astype(np.float32) * 0.032
        new_grip = np.clip(self.gripper + delta, -0.32, 0.32)

        # 非抓握接触推挪物理：当夹爪与物块圆心距 < 接触半径 0.038m 时，沿连线方向把物块推出去！
        diff = self.puck - new_grip
        dist_gp = float(np.linalg.norm(diff))
        contact_r = 0.038
        if dist_gp < contact_r:
            normal = diff / (dist_gp + 1e-6)
            push_disp = (contact_r - dist_gp) * normal + 0.55 * delta
            self.puck = np.clip(self.puck + push_disp, -0.30, 0.30)
        self.gripper = new_grip
        self.steps += 1

        d_dict = self._get_dict()
        rew = float(self.compute_sparse_reward(d_dict["achieved_goal"][None, :], d_dict["desired_goal"][None, :])[0])
        done = self.steps >= self.max_steps
        return d_dict, rew, done


# ============================================================================
# 第二部分：按整条 Episode 存储并支持 `future` 事后重标记的 HER Replay Buffer
# ============================================================================


class EpisodicHERBuffer:
    def __init__(self, max_episodes: int = 1200, use_her: bool = True, k_future: int = 4) -> None:
        self.max_episodes = max_episodes
        self.use_her = use_her
        self.k_future = k_future
        self.her_prob = 1.0 - 1.0 / (1.0 + k_future)  # k=4 => 80% 样本使用事后目标重标记！
        self.episodes: list[dict[str, np.ndarray]] = []

    def add_episode(self, ep: dict[str, np.ndarray]) -> None:
        if len(self.episodes) >= self.max_episodes:
            self.episodes.pop(0)
        self.episodes.append(ep)

    def sample(self, batch_size: int, rng: np.random.Generator) -> tuple[torch.Tensor, ...]:
        ep_indices = rng.integers(0, len(self.episodes), size=batch_size)
        T = self.episodes[0]["act"].shape[0]
        t_samples = rng.integers(0, T, size=batch_size)

        obs_b, act_b, next_obs_b, goal_b, ag_next_b = [], [], [], [], []
        for i, (ep_i, t) in enumerate(zip(ep_indices, t_samples)):
            ep = self.episodes[ep_i]
            obs_b.append(ep["obs"][t])
            act_b.append(ep["act"][t])
            next_obs_b.append(ep["obs"][t + 1])
            ag_next = ep["ag"][t + 1]
            ag_next_b.append(ag_next)

            # 防坑保护：检测该局物块是否被真正推动过（排除原地未碰假阳性）
            moved = np.linalg.norm(ep["ag"][-1] - ep["ag"][0]) > 0.012
            if self.use_her and moved and rng.random() < self.her_prob:
                future_t = rng.integers(t + 1, T + 1)
                goal_b.append(ep["ag"][future_t])
            else:
                goal_b.append(ep["g"][t])

        obs_arr = np.array(obs_b, dtype=np.float32)
        act_arr = np.array(act_b, dtype=np.float32)
        next_obs_arr = np.array(next_obs_b, dtype=np.float32)
        goal_arr = np.array(goal_b, dtype=np.float32)
        ag_next_arr = np.array(ag_next_b, dtype=np.float32)

        # 用重标记后的新目标 `goal_arr` 实时重算稀疏奖励！
        rew_arr = SparsePlanarPushEnv.compute_sparse_reward(ag_next_arr, goal_arr)
        return (
            torch.from_numpy(np.concatenate([obs_arr, goal_arr], axis=-1)),
            torch.from_numpy(act_arr),
            torch.from_numpy(rew_arr),
            torch.from_numpy(np.concatenate([next_obs_arr, goal_arr], axis=-1)),
        )


# ============================================================================
# 第三部分：目标条件 DDPG/TD3 风格 Actor-Critic 对比实验（无 HER vs 开启 HER）
# ============================================================================


class GoalActor(nn.Module):
    def __init__(self, in_dim: int = 8, act_dim: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.ReLU(),
            nn.Linear(96, 96),
            nn.ReLU(),
            nn.Linear(96, act_dim),
            nn.Tanh(),
        )

    def forward(self, og: torch.Tensor) -> torch.Tensor:
        return self.net(og)


class GoalCritic(nn.Module):
    def __init__(self, in_dim: int = 8, act_dim: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim + act_dim, 96),
            nn.ReLU(),
            nn.Linear(96, 96),
            nn.ReLU(),
            nn.Linear(96, 1),
        )

    def forward(self, og: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([og, act], dim=-1)).squeeze(-1)


def run_push_training(use_her: bool, n_epochs: int = 32, seed: int = 7) -> tuple[list[float], GoalActor]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    env = SparsePlanarPushEnv(seed=seed)
    buf = EpisodicHERBuffer(max_episodes=1500, use_her=use_her, k_future=4)

    actor = GoalActor()
    actor_targ = GoalActor()
    actor_targ.load_state_dict(actor.state_dict())
    critic = GoalCritic()
    critic_targ = GoalCritic()
    critic_targ.load_state_dict(critic.state_dict())

    a_opt = torch.optim.Adam(actor.parameters(), lr=2.2e-3)
    c_opt = torch.optim.Adam(critic.parameters(), lr=2.5e-3)
    gamma, tau = 0.95, 0.04
    succ_curve: list[float] = []

    for epoch in range(n_epochs):
        # 每轮收集 18 条真实交互轨迹
        for _ in range(18):
            d = env.reset()
            obs_l, ag_l, g_l, act_l = [d["obs"]], [d["achieved_goal"]], [], []
            for _ in range(env.max_steps):
                if len(buf.episodes) < 25 or rng.random() < 0.22:
                    a = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
                else:
                    og = torch.from_numpy(np.concatenate([d["obs"], d["desired_goal"]])).unsqueeze(0)
                    with torch.no_grad():
                        a = actor(og).squeeze(0).numpy()
                    a = np.clip(a + rng.normal(0.0, 0.22, size=2).astype(np.float32), -1.0, 1.0)
                g_l.append(d["desired_goal"])
                act_l.append(a)
                d, _, _ = env.step(a)
                obs_l.append(d["obs"])
                ag_l.append(d["achieved_goal"])

            buf.add_episode(
                {
                    "obs": np.array(obs_l, dtype=np.float32),
                    "ag": np.array(ag_l, dtype=np.float32),
                    "g": np.array(g_l, dtype=np.float32),
                    "act": np.array(act_l, dtype=np.float32),
                }
            )

        # 执行 40 步小批次 TD + 确定性策略梯度更新
        for _ in range(40):
            b_og, b_a, b_r, b_nog = buf.sample(128, rng)
            with torch.no_grad():
                next_a = actor_targ(b_nog)
                y = torch.clamp(b_r + gamma * critic_targ(b_nog, next_a), -1.0 / (1.0 - gamma), 0.0)
            q_pred = critic(b_og, b_a)
            c_loss = F.mse_loss(q_pred, y)
            c_opt.zero_grad()
            c_loss.backward()
            c_opt.step()

            pi_a = actor(b_og)
            a_loss = -critic(b_og, pi_a).mean() + 0.02 * pi_a.pow(2).mean()
            a_opt.zero_grad()
            a_loss.backward()
            a_opt.step()

            with torch.no_grad():
                for p, pt in zip(actor.parameters(), actor_targ.parameters()):
                    pt.data.mul_(1.0 - tau).add_(tau * p.data)
                for p, pt in zip(critic.parameters(), critic_targ.parameters()):
                    pt.data.mul_(1.0 - tau).add_(tau * p.data)

        # 确定性评估 30 局随机桌面推物块成功率
        eval_env = SparsePlanarPushEnv(seed=1000 + epoch)
        succ = 0
        for _ in range(30):
            ed = eval_env.reset()
            for _ in range(eval_env.max_steps):
                og = torch.from_numpy(np.concatenate([ed["obs"], ed["desired_goal"]])).unsqueeze(0)
                with torch.no_grad():
                    ea = actor(og).squeeze(0).numpy()
                ed, _, _ = eval_env.step(ea)
            if np.linalg.norm(ed["achieved_goal"] - ed["desired_goal"]) < eval_env.SUCCESS_THRESH:
                succ += 1
        succ_curve.append(succ / 30.0 * 100.0)

    return succ_curve, actor


def main() -> None:
    print("=" * 78)
    print("Phase 7 - 05: 目标条件策略与事后经验回放 (HER) —— 零手工距离塑形攻克稀疏推物块")
    print("=" * 78)

    curve_vanilla, _ = run_push_training(use_her=False)
    curve_her, her_actor = run_push_training(use_her=True)

    final_vanilla = float(np.mean(curve_vanilla[-4:]))
    final_her = float(np.mean(curve_her[-4:]))
    assert final_vanilla < 25.0 and final_her > 75.0, f"Unexpected HER comparison: vanilla={final_vanilla:.1f}%, her={final_her:.1f}%"

    print("\n[1] 纯稀疏奖励 (`r ∈ {-1, 0}`) 平面推物块 32 轮训练对比:")
    print(f"  ⚠️ 普通目标条件 DDPG (`use_her=False`) : 末 4 轮平均成功率 = **{final_vanilla:5.1f}%** (淹没在 -1 稀疏荒漠中)")
    print(f"  ✓ 事后经验回放 +HER (`future, k=4`)   : 末 4 轮平均成功率 = **{final_her:5.1f}%** (废片变教材，成功率飙升！)")

    # 采集一条 HER 训练好的推物块演示轨迹用于出图
    demo_env = SparsePlanarPushEnv(seed=2028)
    d = demo_env.reset()
    grip_path, puck_path = [demo_env.gripper.copy()], [demo_env.puck.copy()]
    target_goal = demo_env.goal.copy()
    for _ in range(demo_env.max_steps):
        og = torch.from_numpy(np.concatenate([d["obs"], d["desired_goal"]])).unsqueeze(0)
        with torch.no_grad():
            ea = her_actor(og).squeeze(0).numpy()
        d, _, _ = demo_env.step(ea)
        grip_path.append(demo_env.gripper.copy())
        puck_path.append(demo_env.puck.copy())
    grip_arr, puck_arr = np.array(grip_path), np.array(puck_path)

    # 双联对比可视化
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    epochs = np.arange(1, len(curve_her) + 1)
    axes[0].plot(epochs, curve_vanilla, "o--", color="#e74c3c", ms=4.0, lw=2.0, label=f"Without HER (Sparse DDPG: {final_vanilla:.1f}%)")
    axes[0].plot(epochs, curve_her, "s-", color="#27ae60", ms=4.2, lw=2.5, label=f"With HER 'future' k=4 ({final_her:.1f}%)")
    axes[0].set_title("Sparse-Reward Object Pushing Success Rate", fontsize=11)
    axes[0].set_xlabel("Training Epoch (18 Episodes / Epoch)")
    axes[0].set_ylabel("Evaluation Success Rate (%)")
    axes[0].set_ylim(-3, 103)
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="center right", fontsize=9.0)

    axes[1].plot(grip_arr[:, 0], grip_arr[:, 1], "--", color="#2980b9", lw=1.8, label="Gripper Approach & Push Path")
    axes[1].plot(puck_arr[:, 0], puck_arr[:, 1], "o-", color="#e67e22", ms=4.0, lw=2.5, label="Pushed Puck Trajectory")
    goal_circle = plt.Circle(target_goal, demo_env.SUCCESS_THRESH, color="#27ae60", alpha=0.22, label="Sparse Reward Goal Zone (r=4.5cm)")
    axes[1].add_patch(goal_circle)
    axes[1].scatter([puck_arr[0, 0]], [puck_arr[0, 1]], s=90, color="#d35400", zorder=5, label="Initial Puck")
    axes[1].scatter([target_goal[0]], [target_goal[1]], marker="*", s=220, color="#27ae60", edgecolors="black", zorder=6, label="Desired Goal g")
    axes[1].set_title("HER Policy Non-Prehensile Pushing Rollout", fontsize=11)
    axes[1].set_xlabel("Tabletop X (m)")
    axes[1].set_ylabel("Tabletop Y (m)")
    axes[1].set_aspect("equal")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="best", fontsize=8.2)

    fig.tight_layout()
    print("\n[2] 保存 HER 稀疏奖励推物块破局对比图:")
    save_fig(fig, phase=7, filename="05_goal_conditioned_her_push.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么 HER 只能无缝嵌入 Off-Policy 算法（DDPG / TD3 / SAC），而不能直接用于纯 On-Policy 的 PPO？")
    print("A1: 当我们事后把目标 `g` 偷换成 `g' = ag_{t+Δ}` 时，原动作 `a_t` 是在旧目标 `π(·|s_t, g)` 下采出来的，")
    print("    对于新条件分布 `π(·|s_t, g')` 而言属于极度偏离分布的异策略样本（重要性采样权重 `π(a|s,g') / π(a|s,g)` 极不稳定）！")
    print("\nQ2: `future` 采样参数 `k = 4` 代表什么物理意义？如果把 `k` 设成 `100` 会有什么副作用？")
    print("A2: `k = 4` 表示每采样 1 条真实目标转移，对应配比 4 条事后重标记转移（即 80% HER + 20% 原始目标）；")
    print("    若 `k` 过大（99% 全是重标记虚拟目标），Critic 几乎再也见不到真实远距离未达成目标的 `-1` 负样本，")
    print("    对远距离真实任务的价值估计反而会退化失真！")


if __name__ == "__main__":
    main()
