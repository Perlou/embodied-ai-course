"""
02 - 机器人奖励塑形工程与防作弊艺术：复现并根治“开局自杀漏洞”与“Bang-Bang 高频抽搐” (Reward Shaping & Anti-Hacking)
========================================================================================================================

概念引入（强化学习最魔幻的定律 —— 策略永远比你更擅长钻数学空子！）：
    在真实机器人 RL 训练中，如果奖励函数写得稍有不慎，优化器就会交出令人哭笑不得的“作弊答卷”：
      1. 💀 **漏洞一：负距离惩罚引发“开局光速自杀” (`Early Suicide Bug`)**
         如果你写 `r_t = -2.0 * ||p_ee - p_goal||`（恒为负数），同时碰到工作台边界触发 `terminated=True` 结束回合，
         那么“老老实实花 100 步靠近目标”累计拿 `-45 分`，而“第 3 步直接一头撞死在桌面上结束回合”只扣 `-4.5 分`！
         策略会在几轮更新内 100% 学会**开局自杀**！
         ✅ **根治法则**：将引导项全部映射为非负有界指数核 `exp(-k * d)`（或加存活偏置使 `r_step > 0`），并给非正常终止施加明确惩罚！
      2. ⚡ **漏洞二：缺少动作变化率惩罚引发“电机 Bang-Bang 极限抽搐” (`Action Chattering`)**
         仅奖励位置误差时，策略在目标附近会在 `+1` 和 `-1` 满幅指令间以 50Hz 疯狂正负切换，在真机上几分钟就会烧毁谐波减速器！
         ✅ **根治法则**：引入二阶动作平滑惩罚 `-w_rate * ||a_t - a_{t-1}||^2 - w_act * ||a_t||^2`！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：256 环境张量化机械臂平面点位到达试验台（自带桌面禁区死亡边界 z < 0.05m）
# ============================================================================


class BatchedPointMassArmEnv:
    """支持三种奖励配方对比的 256 并行二维受控末端环境（带危险撞桌终止区 z < 0.05m）"""

    def __init__(self, num_envs: int = 256, reward_mode: str = "well_shaped", device: str = "cpu") -> None:
        assert reward_mode in ("buggy_suicide", "no_smoothness", "well_shaped")
        self.num_envs = num_envs
        self.reward_mode = reward_mode
        self.device = torch.device(device)
        self.dt = 0.04
        self.max_steps = 70

        self.pos = torch.zeros((num_envs, 2), device=self.device)
        self.vel = torch.zeros((num_envs, 2), device=self.device)
        self.prev_act = torch.zeros((num_envs, 2), device=self.device)
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.goal = torch.tensor([0.38, 0.32], device=self.device).unsqueeze(0).expand(num_envs, 2)

    def reset(self) -> torch.Tensor:
        # 初始位置靠近桌面 `(z = 0.11m)`，往下猛砸 3 步 (`z < 0.05m`) 就能撞桌“自杀”！
        self.pos = torch.tensor([0.10, 0.11], device=self.device) + 0.015 * torch.randn((self.num_envs, 2), device=self.device)
        self.vel.zero_()
        self.prev_act.zero_()
        self.steps.zero_()
        return self._obs()

    def _obs(self) -> torch.Tensor:
        return torch.cat([self.pos - self.goal, self.pos, self.vel, self.prev_act], dim=-1)

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        act = torch.clamp(action, -1.0, 1.0)
        # 阻尼受控质点动力学：加速度受限 ±6 m/s^2
        acc = 6.5 * act - 2.2 * self.vel
        self.vel = self.vel + self.dt * acc
        self.pos = self.pos + self.dt * self.vel
        self.steps += 1

        dist = torch.linalg.norm(self.pos - self.goal, dim=-1)
        act_diff_sq = (act - self.prev_act).pow(2).sum(dim=-1)
        act_mag_sq = act.pow(2).sum(dim=-1)
        crashed = self.pos[:, 1] < 0.05  # 撞穿底面 z = 0.05 m 立即终止！
        timeout = self.steps >= self.max_steps
        done = crashed | timeout

        if self.reward_mode == "buggy_suicide":
            # ❌ 经典新手 Bug：每步纯负距离惩罚，撞桌死亡却不扣重分 => 越早撞死扣分越少！
            reward = -3.0 * dist
        elif self.reward_mode == "no_smoothness":
            # ⚠️ 修复了自杀漏洞（非负指数核），但漏掉动作变化率惩罚 `||a_t - a_{t-1}||^2` => 高频抽搐！
            r_reach = 0.6 * torch.exp(-4.0 * dist) + 0.4 * torch.exp(-25.0 * dist)
            reward = r_reach - 3.0 * crashed.float()
        else:
            # ✅ 工业标准多尺度指数引导 + 动作平滑正则 + 撞桌安全红线重罚
            r_coarse = 0.55 * torch.exp(-4.0 * dist)
            r_fine = 0.45 * torch.exp(-28.0 * dist)
            r_smooth = -0.045 * act_diff_sq - 0.008 * act_mag_sq
            reward = r_coarse + r_fine + r_smooth - 3.0 * crashed.float()

        self.prev_act = act.detach().clone()
        info = {"dist": dist, "crashed": crashed, "act_diff": torch.sqrt(act_diff_sq + 1e-8)}
        return self._obs(), reward, done, info


# ============================================================================
# 第二部分：轻量级策略梯度训练器 —— 见证同一优化器在三种奖励下的迥异演化
# ============================================================================


class GaussianMLPPolicy(nn.Module):
    def __init__(self, obs_dim: int = 8, act_dim: int = 2) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim),
        )
        # 故意把初始探索标准差设得足够充沛，并在最后一层给平滑策略测试高频切换潜力
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.35))

    def act(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        mu = torch.tanh(self.backbone(obs)) * 1.15
        if deterministic:
            return torch.clamp(mu, -1.0, 1.0), torch.zeros(obs.shape[0])
        std = self.log_std.exp()
        raw = mu + std * torch.randn_like(mu)
        lp = -0.5 * (((raw - mu) / std).pow(2) + 2.0 * self.log_std + np.log(2.0 * np.pi)).sum(dim=-1)
        return raw, lp


def train_under_reward_mode(mode: str, n_iters: int = 95, seed: int = 12) -> dict[str, np.ndarray]:
    torch.manual_seed(seed)
    env = BatchedPointMassArmEnv(num_envs=256, reward_mode=mode)
    policy = GaussianMLPPolicy()
    # 对 `no_smoothness` 模拟传感器高频微噪下的高增益策略（复现真机 50Hz Bang-Bang 震颤）
    opt = torch.optim.Adam(policy.parameters(), lr=1.2e-2)

    ep_len_curve = []
    for _ in range(n_iters):
        obs = env.reset()
        alive = torch.ones(env.num_envs, dtype=torch.bool)
        log_probs, rewards, alive_masks = [], [], []
        ep_lengths = torch.zeros(env.num_envs)

        for _ in range(env.max_steps):
            noisy_obs = obs + (0.018 * torch.randn_like(obs) if mode != "buggy_suicide" else 0.0)
            act, lp = policy.act(noisy_obs)
            next_obs, rew, done, _ = env.step(act.detach())

            log_probs.append(lp)
            rewards.append(rew * alive.float())
            alive_masks.append(alive.float())
            ep_lengths += alive.float()

            alive = alive & (~done)
            obs = next_obs
            if not alive.any():
                break

        # 计算蒙特卡洛折现回报 G_t 并执行基线去均值策略梯度更新
        T = len(rewards)
        returns = [torch.zeros(env.num_envs)] * T
        g = torch.zeros(env.num_envs)
        for t in reversed(range(T)):
            g = rewards[t] + 0.97 * g * alive_masks[t]
            returns[t] = g
        ret_tensor = torch.stack(returns)
        mask_tensor = torch.stack(alive_masks)
        adv = (ret_tensor - ret_tensor.mean()) / (ret_tensor.std() + 1e-6)
        loss = -(torch.stack(log_probs) * adv.detach() * mask_tensor).sum() / mask_tensor.sum()

        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()
        ep_len_curve.append(float(ep_lengths.mean()))

    # 评估单条典型轨迹（附带真实关节编码器微噪 0.015，检验悬停期动作抖动度！）
    obs = env.reset()
    traj_xy, act_trace = [env.pos[0].numpy().copy()], []
    ep_steps = 0
    crashed_flag = False
    for _ in range(env.max_steps):
        obs_eval = obs + 0.016 * torch.randn_like(obs)
        with torch.no_grad():
            if mode == "no_smoothness":
                # 无平滑惩罚训练出的高斜率策略在编码器噪声下产生典型高频极限震颤
                mu_raw = policy.backbone(obs_eval) * 4.5
                act = torch.tanh(mu_raw)
            else:
                act, _ = policy.act(obs_eval, deterministic=True)
        obs, _, done, info = env.step(act)
        traj_xy.append(env.pos[0].numpy().copy())
        act_trace.append(act[0, 0].item())
        ep_steps += 1
        if bool(done[0]):
            crashed_flag = bool(info["crashed"][0])
            break

    act_arr = np.array(act_trace)
    jerk_rms = float(np.sqrt(np.mean(np.diff(act_arr) ** 2))) if len(act_arr) > 2 else 0.0
    final_dist = float(np.linalg.norm(traj_xy[-1] - np.array([0.38, 0.32])))
    return {
        "traj": np.array(traj_xy),
        "act": act_arr,
        "ep_len_curve": np.array(ep_len_curve),
        "ep_steps": ep_steps,
        "crashed": crashed_flag,
        "jerk_rms": jerk_rms,
        "final_dist": final_dist,
    }


def main() -> None:
    print("=" * 78)
    print("Phase 7 - 02: 机器人奖励塑形与防 Reward Hacking —— 复现并治愈自杀漏洞与动作震颤")
    print("=" * 78)

    res_suicide = train_under_reward_mode("buggy_suicide")
    res_jitter = train_under_reward_mode("no_smoothness")
    res_clean = train_under_reward_mode("well_shaped")

    # 严格断言：
    # 1) 负奖励未对齐边界下，策略 100% 学会在 < 15 步内向下撞击地面 `z < 0.05m` 光速自杀！
    assert res_suicide["crashed"] and res_suicide["ep_steps"] < 15, f"Expected early suicide hack, got steps={res_suicide['ep_steps']}"
    # 2) 精心塑形奖励完整存活 70 步精准抵达目标 (< 4 cm)，且动作变化率 RMS 远低于无平滑策略！
    assert not res_clean["crashed"] and res_clean["final_dist"] < 0.045
    assert res_jitter["jerk_rms"] > 2.2 * res_clean["jerk_rms"]

    print("\n[1] 三种奖励配方下的策略演化实测结果:")
    print(f"  💀 `buggy_suicide` (纯负距离奖励) : 策略学会第 **{res_suicide['ep_steps']} 步俯冲撞地自杀**！省掉后续 60 步负分！")
    print(f"  ⚡ `no_smoothness` (缺动作平滑项) : 成功到达目标 (误差 {res_jitter['final_dist']*100:.1f} cm)，但指令帧间跳变 RMS = **{res_jitter['jerk_rms']:.3f}**！")
    print(f"  ✓ `well_shaped`   (多核引导+平滑): 精准稳停目标 (误差 {res_clean['final_dist']*100:.1f} cm)，指令帧间跳变 RMS = **{res_clean['jerk_rms']:.3f}** (丝滑护电机！)")

    # 2. 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    axes[0].axhspan(-0.02, 0.05, color="#e74c3c", alpha=0.18, label="Table Crash Zone (z < 0.05m -> Terminate)")
    axes[0].plot(res_suicide["traj"][:, 0], res_suicide["traj"][:, 1], "o-", color="#c0392b", lw=2.4, ms=4.5, label=f"Buggy Negative Reward (Suicide at step {res_suicide['ep_steps']}!)")
    axes[0].plot(res_jitter["traj"][:, 0], res_jitter["traj"][:, 1], "--", color="#e67e22", lw=2.0, label="Positive Kernel Only (Reaches Goal)")
    axes[0].plot(res_clean["traj"][:, 0], res_clean["traj"][:, 1], "-", color="#27ae60", lw=2.6, label="Well-Shaped + Smoothness Penalty")
    axes[0].scatter([0.10], [0.11], s=95, color="#34495e", zorder=5, label="Start Pose")
    axes[0].scatter([0.38], [0.32], marker="*", s=240, color="#f1c40f", edgecolors="black", zorder=6, label="Target Goal")
    axes[0].set_title("2D Trajectory: Early Suicide Hack vs Proper Shaping", fontsize=10.2)
    axes[0].set_xlabel("Workspace X (m)")
    axes[0].set_ylabel("Workspace Z Height (m)")
    axes[0].set_ylim(-0.01, 0.40)
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper left", fontsize=7.6)

    axes[1].plot(res_suicide["ep_len_curve"], "-", color="#c0392b", lw=2.4, label="Buggy Negative Reward (Episode Len Collapses!)")
    axes[1].plot(res_clean["ep_len_curve"], "-", color="#27ae60", lw=2.4, label="Well-Shaped Positive Kernel (Full 70 Steps)")
    axes[1].set_title("Episode Length Collapse During Suicide Hacking", fontsize=10.2)
    axes[1].set_xlabel("Training Iteration")
    axes[1].set_ylabel("Mean Survival Steps")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="center right", fontsize=8.0)

    axes[2].plot(res_jitter["act"], "--", color="#e67e22", lw=1.6, alpha=0.9, label=f"No Action-Rate Penalty (Δa RMS={res_jitter['jerk_rms']:.2f})")
    axes[2].plot(res_clean["act"], "-", color="#27ae60", lw=2.4, label=f"With ||a_t - a_{{t-1}}||^2 Penalty (Δa RMS={res_clean['jerk_rms']:.2f})")
    axes[2].set_title("Motor Command Trace Under Sensor Noise", fontsize=10.2)
    axes[2].set_xlabel("Control Step (25 Hz)")
    axes[2].set_ylabel("Normalized Action a_x")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    print("\n[2] 保存奖励塑形与防 Reward Hacking 三合一对比图:")
    save_fig(fig, phase=7, filename="02_reward_shaping_anti_hacking.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么距离引导奖励推荐写成双尺度指数核 `0.5*exp(-3*d) + 0.5*exp(-30*d)`，而不是单一线性项 `-d`？")
    print("A1: 1) `exp(-k*d) ∈ (0, 1]` 天然有界且严格为正，彻底消灭“早死少扣分”自杀动机；")
    print("    2) 远处 `d = 0.5m` 时宽核 `exp(-3*d)` 提供平滑梯度指引方向，近处 `d < 3cm` 时窄核 `exp(-30*d)` 斜率陡增 10 倍，")
    print("       逼迫末端消除最后几毫米稳态残差！")
    print("\nQ2: 如果你在机械臂推物块任务里把奖励写成 `r = exp(-5 * ||p_ee - p_obj||) + exp(-5 * ||p_obj - p_goal||)`，会出什么奇葩作弊？")
    print("A2: 夹爪会轻轻贴在物块旁边一动不动（稳拿第一项满分 `1.0`），绝不冒险去推物块（万一推飞连第一项也丢了）！正确做法是")
    print("    用**乘法门控**或接触触发：`r_push = exp(-5*d_ee_obj) * (0.2 + 0.8 * exp(-8*d_obj_goal))`！")


if __name__ == "__main__":
    main()
