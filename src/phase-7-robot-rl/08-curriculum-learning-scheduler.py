"""
08 - 基于成功率的自动课程学习调度器：带迟滞防抖的目标范围渐进扩张 (Automatic Curriculum Learning Scheduler)
================================================================================================================

概念引入（为什么直接把刚出生的策略扔进全工作空间稀疏奖励里必死无疑？）：
    想象教小学生投篮：第一天就把他拉到 NBA 三分线外蒙眼投篮（全空间 `R_max = 0.42 m` 稀疏达标奖励），
    投 1000 次全空心脱靶，梯度全是零！
    工业界（如 `Isaac Lab` 四足地形等级课程、灵巧手转魔方角度课程）的标准解法是**成功率驱动自动课程调度器**：
      • **起点 (`Stage 0`)**：目标只刷在距离初始末端 `5 cm` 以内的极易区域，随机探索几步就能蒙中拿分，迅速建立“向目标靠拢”基础表征！
      • **晋级条件 (`EMA Success > 0.78`)**：当指数滑动平均成功率稳定突破 78% 时，自动解锁下一难度档位，将目标采样半径向外扩张！
      • **降级防崩护栏 (`EMA Success < 0.28`)**：若难度跨步太猛导致策略灾难性遗忘，自动退回上一档稳住基本盘（带双阈值迟滞防震荡）！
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
# 第一部分：带双阈值迟滞 (Hysteresis) 的成功率驱动课程学习调度器
# ============================================================================


class SuccessRateCurriculumScheduler:
    """工业级自动课程调度器：维护成功率 EMA，支持晋级扩张、降级回退与最小驻留轮数冷却"""

    def __init__(
        self,
        r_min: float = 0.055,
        r_max: float = 0.38,
        num_levels: int = 8,
        promote_thresh: float = 0.78,
        demote_thresh: float = 0.25,
        ema_alpha: float = 0.35,
        cooldown_updates: int = 3,
    ) -> None:
        self.radii = np.linspace(r_min, r_max, num_levels)
        self.num_levels = num_levels
        self.promote_thresh = promote_thresh
        self.demote_thresh = demote_thresh
        self.ema_alpha = ema_alpha
        self.cooldown_updates = cooldown_updates

        self.level = 0
        self.ema_success = 0.0
        self._initialized = False
        self._since_change = 0

    @property
    def current_radius(self) -> float:
        return float(self.radii[self.level])

    def update(self, batch_success_rate: float) -> int:
        if not self._initialized:
            self.ema_success = batch_success_rate
            self._initialized = True
        else:
            self.ema_success = (1.0 - self.ema_alpha) * self.ema_success + self.ema_alpha * batch_success_rate

        self._since_change += 1
        if self._since_change >= self.cooldown_updates:
            if self.ema_success >= self.promote_thresh and self.level < self.num_levels - 1:
                self.level += 1
                self._since_change = 0
            elif self.ema_success <= self.demote_thresh and self.level > 0:
                self.level -= 1
                self._since_change = 0
        return self.level


# ============================================================================
# 第二部分：全稀疏达标奖励 (`||p - g|| < 3.2cm` 才得分！) 机械臂末端导航环境
# ============================================================================


class SparseRadiusReachEnv:
    """
    极具挑战性的远端窄环纯稀疏达标任务：
      - 只有当末端进入目标点 `2.2 cm` 窄圈内才获得 `+1.0` 奖励，圈外任何位置奖励恒为 `0.0`（零距离梯度提示！）
      - 终极任务目标分布在远端外环 `r ∈ [0.34, 0.38] m`；若无课程一上来只刷远端目标，随机游走 22 步命中率近乎为 0%，梯度彻底饿死！
    """

    HIT_RADIUS = 0.022

    def __init__(self, num_envs: int = 256) -> None:
        self.num_envs = num_envs
        self.max_steps = 24
        self.pos = torch.zeros((num_envs, 2))
        self.goal = torch.zeros((num_envs, 2))
        self.steps = torch.zeros(num_envs, dtype=torch.long)

    def reset_with_radius(self, goal_radius: float, outer_shell_only: bool = False) -> torch.Tensor:
        self.pos.zero_()
        r_low = max(0.03, goal_radius - 0.04) if outer_shell_only else max(0.03, 0.35 * goal_radius)
        r = r_low + (goal_radius - r_low) * torch.rand(self.num_envs)
        ang = 2.0 * math.pi * torch.rand(self.num_envs)
        self.goal = torch.stack([r * torch.cos(ang), r * torch.sin(ang)], dim=-1)
        self.steps.zero_()
        return self._obs()

    def _obs(self) -> torch.Tensor:
        return torch.cat([self.pos, self.goal, self.goal - self.pos], dim=-1)

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        delta = torch.clamp(action, -1.0, 1.0) * 0.024
        self.pos = torch.clamp(self.pos + delta, -0.45, 0.45)
        self.steps += 1
        dist = torch.linalg.norm(self.pos - self.goal, dim=-1)
        # 100% 纯稀疏奖励：进圈 +1，圈外全 0！
        hit = (dist < self.HIT_RADIUS).float()
        reward = hit - 0.004 * action.pow(2).sum(dim=-1)
        return self._obs(), reward, hit


class PolicyValueNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(6, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((1, 2), -0.35))
        self.critic = nn.Sequential(nn.Linear(6, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))


def evaluate_full_workspace(net: PolicyValueNet, r_eval: float = 0.38) -> float:
    env = SparseRadiusReachEnv(num_envs=256)
    obs = env.reset_with_radius(r_eval, outer_shell_only=True)
    for _ in range(env.max_steps):
        with torch.no_grad():
            act = net.actor(obs)
        obs, _, hit = env.step(act)
    return float(hit.mean().item() * 100.0)


def run_experiment(use_curriculum: bool, n_iters: int = 85, seed: int = 21) -> dict[str, list[float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = SparseRadiusReachEnv(num_envs=256)
    net = PolicyValueNet()
    opt = torch.optim.Adam(net.parameters(), lr=3.5e-3)
    sched = SuccessRateCurriculumScheduler(r_min=0.055, r_max=0.38, num_levels=8)

    radius_hist, train_succ_hist, full_eval_hist = [], [], []
    for _ in range(n_iters):
        r_cur = sched.current_radius if use_curriculum else 0.38
        obs = env.reset_with_radius(r_cur, outer_shell_only=(not use_curriculum))

        b_obs, b_act, b_lp, b_rew, b_val = [], [], [], [], []
        ever_hit = torch.zeros(env.num_envs)
        for _ in range(env.max_steps):
            mu = net.actor(obs)
            std = net.log_std.expand_as(mu).exp()
            act = mu + std * torch.randn_like(mu)
            lp = -0.5 * (((act - mu) / std).pow(2) + 2.0 * net.log_std + math.log(2.0 * math.pi)).sum(dim=-1)
            val = net.critic(obs).squeeze(-1)

            next_obs, rew, hit = env.step(act.detach())
            ever_hit = torch.maximum(ever_hit, hit)

            b_obs.append(obs)
            b_act.append(act.detach())
            b_lp.append(lp.detach())
            b_rew.append(rew)
            b_val.append(val.detach())
            obs = next_obs

        # 计算 GAE 并执行 3 个 Epoch PPO 更新
        T = len(b_rew)
        rew_t = torch.stack(b_rew)
        val_t = torch.stack(b_val)
        with torch.no_grad():
            last_v = net.critic(obs).squeeze(-1)
        adv = torch.zeros_like(rew_t)
        gae = torch.zeros(env.num_envs)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else val_t[t + 1]
            delta = rew_t[t] + 0.96 * nv - val_t[t]
            gae = delta + 0.96 * 0.94 * gae
            adv[t] = gae
        ret = adv + val_t

        fo = torch.stack(b_obs).reshape(-1, 6)
        fa = torch.stack(b_act).reshape(-1, 2)
        flp = torch.stack(b_lp).reshape(-1)
        fadv = adv.reshape(-1)
        fret = ret.reshape(-1)

        for _ in range(3):
            perm = torch.randperm(fo.shape[0])
            for s in range(0, fo.shape[0], 1024):
                idx = perm[s : s + 1024]
                mu = net.actor(fo[idx])
                std = net.log_std.expand_as(mu).exp()
                nlp = -0.5 * (((fa[idx] - mu) / std).pow(2) + 2.0 * net.log_std + math.log(2.0 * math.pi)).sum(dim=-1)
                ratio = (nlp - flp[idx]).exp()
                m_adv = (fadv[idx] - fadv[idx].mean()) / (fadv[idx].std() + 1e-8)
                pg = -torch.min(ratio * m_adv, torch.clamp(ratio, 0.8, 1.2) * m_adv).mean()
                vl = 0.5 * (net.critic(fo[idx]).squeeze(-1) - fret[idx]).pow(2).mean()
                loss = pg + 0.5 * vl
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                opt.step()

        batch_succ = float(ever_hit.mean().item())
        if use_curriculum:
            sched.update(batch_succ)

        radius_hist.append(r_cur)
        train_succ_hist.append(batch_succ * 100.0)
        full_eval_hist.append(evaluate_full_workspace(net, r_eval=0.38))

    return {"radius": radius_hist, "train_succ": train_succ_hist, "full_eval": full_eval_hist}


def main() -> None:
    print("=" * 78)
    print("Phase 7 - 08: 自动课程学习调度器 —— 从 5.5cm 新手村一路晋升通关 38cm 全空间稀疏奖励")
    print("=" * 78)

    # 1. 单元测试：校验迟滞晋级与防崩降级逻辑
    test_sched = SuccessRateCurriculumScheduler(num_levels=5, promote_thresh=0.75, demote_thresh=0.25, ema_alpha=1.0, cooldown_updates=1)
    assert test_sched.update(0.85) == 1
    assert test_sched.update(0.85) == 2
    assert test_sched.update(0.15) == 1  # 跌破降级线自动退回稳住基本盘！

    # 2. 对比实验：无课程硬刚全工作空间 (`R=0.38m`) vs 成功率驱动自动课程 (`0.055m -> 0.38m`)
    res_direct = run_experiment(use_curriculum=False)
    res_curric = run_experiment(use_curriculum=True)

    final_direct = float(np.mean(res_direct["full_eval"][-5:]))
    final_curric = float(np.mean(res_curric["full_eval"][-5:]))
    max_radius_reached = max(res_curric["radius"])

    assert max_radius_reached >= 0.379, f"Curriculum must reach top difficulty R=0.38m, got {max_radius_reached:.3f}m"
    assert final_curric > 85.0 and final_curric > final_direct + 45.0, (
        f"Curriculum advantage check failed: curric={final_curric:.1f}%, direct={final_direct:.1f}%"
    )

    print("\n[1] 全空间 (`R = 38 cm`) 纯稀疏奖励 (`r_hit = +1, else 0`) 终极考核对决:")
    print(f"  ⚠️ 无课程直接训练 (`Fixed R=38cm`)    : 全空间评估成功率 = **{final_direct:5.1f}%** (开局命中率 <1%，梯度饥饿停滞)")
    print(f"  ✓ 自动课程渐进扩张 (`5.5cm -> 38cm`) : 满级通关最高半径 **{max_radius_reached*100:.1f} cm** | 全空间成功率 = **{final_curric:5.1f}%**！")

    # 3. 双图可视化
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9))

    iters = np.arange(1, len(res_curric["full_eval"]) + 1)
    axes[0].plot(iters, res_direct["full_eval"], "--", color="#e74c3c", lw=2.1, label=f"No Curriculum (Direct R=38cm -> {final_direct:.1f}%)")
    axes[0].plot(iters, res_curric["full_eval"], "-", color="#27ae60", lw=2.6, label=f"Auto-Curriculum (5.5->38cm -> {final_curric:.1f}%)")
    axes[0].set_title("Full-Workspace (R=38cm) Sparse-Reward Eval Success", fontsize=10.8)
    axes[0].set_xlabel("PPO Training Iteration")
    axes[0].set_ylabel("Full-Workspace Success Rate (%)")
    axes[0].set_ylim(-3, 103)
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="center right", fontsize=8.8)

    ax_r = axes[1]
    ax_r.step(iters, np.array(res_curric["radius"]) * 100.0, where="post", color="#8e44ad", lw=2.6, label="Goal Sampling Radius (cm)")
    ax_r.set_title("Automatic Curriculum Level Progression & EMA Success", fontsize=10.5)
    ax_r.set_xlabel("PPO Training Iteration")
    ax_r.set_ylabel("Unlocked Goal Radius (cm)", color="#8e44ad")
    ax_r.grid(True, ls="--", alpha=0.35)

    ax_s = ax_r.twinx()
    ax_s.plot(iters, res_curric["train_succ"], "-", color="#2980b9", lw=1.5, alpha=0.65, label="Current Level Hit Rate (%)")
    ax_s.axhline(78.0, color="#27ae60", ls=":", lw=1.4, label="Promotion Threshold (78%)")
    ax_s.set_ylabel("Current Level Success (%)", color="#2980b9")
    ax_s.set_ylim(0, 105)
    l1, lb1 = ax_r.get_legend_handles_labels()
    l2, lb2 = ax_s.get_legend_handles_labels()
    ax_r.legend(l1 + l2, lb1 + lb2, loc="lower right", fontsize=8.0)

    fig.tight_layout()
    print("\n[2] 保存自动课程学习阶梯晋级与全空间成功率对比图:")
    save_fig(fig, phase=7, filename="08_curriculum_learning_scheduler.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 在最高等级解锁 (`R = 38 cm`) 后，采样目标时应该只采 `r ≈ 38 cm` 的外环，还是均匀采 `[2 cm, 38 cm]` 整个圆盘？")
    print("A1: 必须均匀覆盖**整个圆盘 `[2 cm, 38 cm]`**（或者保留 20% 历史简单距离回放）！如果升级后只练最外圈，神经网络会")
    print("    迅速发生**灾难性遗忘 (Catastrophic Forgetting)**，反而连眼皮底下 5cm 的简单近处目标都不会停了！")
    print("\nQ2: 在 `Isaac Lab` 四足崎岖地形训练中，课程学习是如何为 4096 台机器人“因材施教”的？")
    print("A2: 地面被划分为 10×20 的难度地形矩阵（平地 -> 5cm 台阶 -> 20cm 高台）；每台机器人独立维护个人成绩：")
    print("    走完当前格子的机器人单独晋升到下一行更陡台阶，摔倒的退回上一行，4096 个环境自动分布在整个能力前沿上！")


if __name__ == "__main__":
    main()
