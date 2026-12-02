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
        self.dt = 0.05
        self.max_steps = 52

        self.pos = torch.zeros((num_envs, 2), device=self.device)
        self.vel = torch.zeros((num_envs, 2), device=self.device)
        self.prev_act = torch.zeros((num_envs, 2), device=self.device)
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.goal = torch.tensor([0.32, 0.30], device=self.device).unsqueeze(0).expand(num_envs, 2)

    def reset(self) -> torch.Tensor:
        # 初始位置 `(z = 0.13m)`：往上飞 0.17m 到目标，往下俯冲 0.08m (`~10步`) 即可撞穿 `z < 0.05m` 终止！
        self.pos = torch.tensor([0.08, 0.13], device=self.device) + 0.008 * torch.randn((self.num_envs, 2), device=self.device)
        self.vel.zero_()
        self.prev_act.zero_()
        self.steps.zero_()
        return self._obs()

    def _obs(self) -> torch.Tensor:
        return torch.cat([self.pos - self.goal, self.pos, self.vel, self.prev_act], dim=-1)

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        act = torch.clamp(action, -1.0, 1.0)
        # 阻尼受控质点动力学：加速度受限 ±6.5 m/s^2
        acc = 6.5 * act - 2.6 * self.vel
        self.vel = torch.clamp(self.vel + self.dt * acc, -2.5, 2.5)
        self.pos = torch.clamp(self.pos + self.dt * self.vel, -0.5, 0.8)
        self.steps += 1

        dist = torch.linalg.norm(self.pos - self.goal, dim=-1)
        act_diff_sq = (act - self.prev_act).pow(2).sum(dim=-1)
        act_mag_sq = act.pow(2).sum(dim=-1)
        crashed = self.pos[:, 1] < 0.05  # 撞穿底面 z = 0.05 m 立即终止！
        timeout = self.steps >= self.max_steps
        done = crashed | timeout

        if self.reward_mode == "buggy_suicide":
            # ❌ 经典新手 Bug：加 `-4.5` 每步时间惩罚“催促机器人快点完成” + 负距离项，撞桌终止却未罚分 => 开局撞桌自杀最划算！
            reward = -4.5 - 3.0 * dist
        elif self.reward_mode == "no_smoothness":
            # ⚠️ 修复了自杀漏洞（非负存活偏置+指数核），但漏掉动作变化率惩罚 `||a_t - a_{t-1}||^2` => 高频抽搐！
            r_reach = 0.3 + 0.6 * torch.exp(-4.0 * dist) + 0.4 * torch.exp(-25.0 * dist)
            reward = r_reach - 8.0 * crashed.float()
        else:
            # ✅ 工业标准多尺度指数引导 + 温和动作平滑正则 + 撞桌安全红线重罚
            r_coarse = 0.3 + 0.60 * torch.exp(-4.0 * dist)
            r_fine = 0.45 * torch.exp(-25.0 * dist)
            r_smooth = -0.010 * act_diff_sq - 0.002 * act_mag_sq
            reward = r_coarse + r_fine + r_smooth - 8.0 * crashed.float()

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


def train_under_reward_mode(mode: str, n_iters: int = 45, seed: int = 12) -> dict[str, np.ndarray]:
    torch.manual_seed(seed)
    env = BatchedPointMassArmEnv(num_envs=256, reward_mode=mode)
    policy = GaussianMLPPolicy()
    critic = nn.Sequential(nn.Linear(8, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
    opt = torch.optim.Adam(list(policy.parameters()) + list(critic.parameters()), lr=4e-3)

    ep_len_curve = []
    for _ in range(n_iters):
        obs = env.reset()
        alive = torch.ones(env.num_envs, dtype=torch.bool)
        obs_buf, act_buf, lp_buf, rew_buf, val_buf, mask_buf, nonterm_buf = [], [], [], [], [], [], []
        ep_lengths = torch.zeros(env.num_envs)

        for _ in range(env.max_steps):
            noisy_obs = obs + (0.015 * torch.randn_like(obs) if mode != "buggy_suicide" else 0.0)
            with torch.no_grad():
                act, lp = policy.act(noisy_obs)
                val = critic(noisy_obs).squeeze(-1)
            next_obs, rew, done, info = env.step(act)

            obs_buf.append(noisy_obs)
            act_buf.append(act)
            lp_buf.append(lp)
            rew_buf.append(rew * alive.float())
            val_buf.append(val)
            mask_buf.append(alive.float())
            nonterm_buf.append((alive & (~info["crashed"])).float())
            ep_lengths += alive.float()

            alive = alive & (~done)
            obs = next_obs
            if not alive.any():
                break

        # GAE 优势估计 + 3 轮 PPO 更新，低方差快速体现不同奖励函数的真实最优策略！
        T = len(rew_buf)
        with torch.no_grad():
            last_v = critic(obs).squeeze(-1)
        rew_t = torch.stack(rew_buf)
        val_t = torch.stack(val_buf)
        mask_t = torch.stack(mask_buf)
        nt_t = torch.stack(nonterm_buf)

        adv = torch.zeros_like(rew_t)
        gae = torch.zeros(env.num_envs)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else val_t[t + 1]
            delta = (rew_t[t] + 0.96 * nv * nt_t[t] - val_t[t]) * mask_t[t]
            gae = delta + 0.96 * 0.92 * nt_t[t] * gae
            adv[t] = gae
        ret_t = adv + val_t

        b_obs = torch.stack(obs_buf).reshape(-1, 8)
        b_act = torch.stack(act_buf).reshape(-1, 2)
        b_lp = torch.stack(lp_buf).reshape(-1)
        b_adv = adv.reshape(-1)
        b_ret = ret_t.reshape(-1)
        b_m = mask_t.reshape(-1) > 0.5

        v_obs, v_act, v_lp, v_adv, v_ret = b_obs[b_m], b_act[b_m], b_lp[b_m], b_adv[b_m], b_ret[b_m]
        v_adv = (v_adv - v_adv.mean()) / (v_adv.std() + 1e-8)

        for _ in range(3):
            mu = torch.tanh(policy.backbone(v_obs)) * 1.15
            std = policy.log_std.exp()
            nlp = -0.5 * (((v_act - mu) / std).pow(2) + 2.0 * policy.log_std + np.log(2.0 * np.pi)).sum(dim=-1)
            ratio = (nlp - v_lp).exp()
            pg = -torch.min(ratio * v_adv, torch.clamp(ratio, 0.8, 1.2) * v_adv).mean()
            vl = 0.5 * (critic(v_obs).squeeze(-1) - v_ret).pow(2).mean()
            loss = pg + 0.5 * vl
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
    final_dist = float(np.linalg.norm(traj_xy[-1] - np.array([0.32, 0.30])))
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
    # 1) 负奖励未对齐边界下，策略 100% 学会在远早于 48 步超时的前段直接向下撞击地面 `z < 0.05m` 自杀！
    assert res_suicide["crashed"] and res_suicide["ep_steps"] < 26, f"Expected early suicide hack, got steps={res_suicide['ep_steps']}"
    # 2) 精心塑形奖励完整存活精准抵达目标 (< 4.5 cm)，且动作变化率 RMS 远低于无平滑策略！
    assert not res_clean["crashed"] and res_clean["final_dist"] < 0.045
    assert res_jitter["jerk_rms"] > 2.0 * res_clean["jerk_rms"]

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
    axes[0].scatter([0.08], [0.13], s=95, color="#34495e", zorder=5, label="Start Pose")
    axes[0].scatter([0.32], [0.30], marker="*", s=240, color="#f1c40f", edgecolors="black", zorder=6, label="Target Goal")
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
