"""
02 - 无解码器隐空间在线规划 (TD-MPC2 思想)：SimNorm 单纯形防坍缩表征与 MPPI 路径积分滚动控制
====================================================================================================

概念引入（Hansen et al., ICLR 2024 —— 彻底扔掉像素重建解码器，怎么保证编码器不把所有观测全映射成常数 `0`？）：
    Dreamer 还要训练一个图像解码器，而 **TD-MPC2** 证明了在复杂连续控制中**完全不需要重建原始观测**！
      1. **为什么无解码器 (`||d_ψ(s_t, a_t) - sg(h_ψ(o_{t+1}))||^2`) 不会坍缩成全零常数？**
         • 同一隐状态 `s_t` 必须同时线性支撑**瞬时奖励预测 `R(s_t, a_t)`** 与 **长期动作价值预测 `Q(s_t, a_t)`**（不同状态价值不同，无法塌缩为同一点！）；
         • 引入 **SimNorm (Simplicial Normalization)**：将隐向量切分为 `G` 个块并在每块内过温度 Softmax，强迫所有隐状态落在固定范数单纯形乘积流形上，彻底杜绝隐状态范数无限缩小或爆炸！
      2. **在线 MPPI (Model Predictive Path Integral) 规划超越纯反应式策略**：
         每步并行在隐空间展开 `N=256` 条长度 `H=6` 的候选动作序列，叠加终端价值 `γ^H Q(s_H, π(s_H))` 迭代 5 轮交叉熵加权择优，
         轻松绕开局部陷阱精准抵达目标！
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
# 第一部分：TD-MPC2 标志性组件 SimNorm 与无解码器隐式世界模型 (Decoder-Free Latent WM)
# ============================================================================


class SimplicialNorm(nn.Module):
    """TD-MPC2 SimNorm：将维度 D 拆分为 D/V 个单纯形组并施加温度 Softmax，使 L1 范数恒定为 D/V！"""

    def __init__(self, group_size: int = 8, temperature: float = 1.0) -> None:
        super().__init__()
        self.V = group_size
        self.tau = temperature

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        shape = z.shape
        assert shape[-1] % self.V == 0
        grouped = z.view(*shape[:-1], shape[-1] // self.V, self.V)
        return F.softmax(grouped / self.tau, dim=-1).reshape(shape)


class MiniTDMPC2WorldModel(nn.Module):
    """包含五大联合学习头：`h` (观测编码)、`d` (隐转移)、`R` (奖励)、`Q` (终端价值)、`π` (反应式策略先验)"""

    def __init__(self, obs_dim: int = 6, act_dim: int = 2, latent_dim: int = 64) -> None:
        super().__init__()
        self.act_dim = act_dim
        self.encoder = nn.Sequential(nn.Linear(obs_dim, 64), nn.SiLU(), nn.Linear(64, latent_dim), SimplicialNorm(8))
        self.dynamics = nn.Sequential(nn.Linear(latent_dim + act_dim, 96), nn.SiLU(), nn.Linear(96, latent_dim), SimplicialNorm(8))
        self.reward_head = nn.Sequential(nn.Linear(latent_dim + act_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.q_head = nn.Sequential(nn.Linear(latent_dim + act_dim, 64), nn.SiLU(), nn.Linear(64, 1))
        self.policy_prior = nn.Sequential(nn.Linear(latent_dim, 64), nn.SiLU(), nn.Linear(64, act_dim), nn.Tanh())

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def step_latent(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.dynamics(torch.cat([z, a], dim=-1))

    def pred_reward(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.reward_head(torch.cat([z, a], dim=-1)).squeeze(-1)

    def pred_q(self, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        return self.q_head(torch.cat([z, a], dim=-1)).squeeze(-1)


@torch.no_grad()
def mppi_latent_planner(
    wm: MiniTDMPC2WorldModel,
    obs_now: torch.Tensor,
    horizon: int = 7,
    num_samples: int = 256,
    num_iters: int = 5,
    temp: float = 0.15,
    gamma: float = 0.96,
) -> tuple[np.ndarray, float]:
    """
    TD-MPC2 在线 MPPI 混合策略先验规划器：
      - 将 15% 采样名额分给 `policy_prior` 滚动提议，85% 采样自迭代收敛的高斯分布 `N(μ, σ^2)`
      - 按指数优势温度权重 `w_i ∝ exp((J_i - max J) / temp)` 软更新均值与标准差！
    """
    z0 = wm.encode(obs_now.unsqueeze(0))  # [1, D]
    d_a = wm.act_dim
    mu = torch.zeros((horizon, d_a))
    std = torch.ones((horizon, d_a)) * 0.85

    # 生成 32 条带微噪的反应式策略先验轨迹热启动 MPPI
    n_prior = 32
    n_gauss = num_samples - n_prior
    z_p = z0.expand(n_prior, -1)
    prior_seqs = []
    for _ in range(horizon):
        ap = torch.clamp(wm.policy_prior(z_p) + 0.15 * torch.randn(n_prior, d_a), -1.0, 1.0)
        prior_seqs.append(ap)
        z_p = wm.step_latent(z_p, ap)
    prior_trajs = torch.stack(prior_seqs, dim=1)  # [n_prior, H, d_a]

    best_return = 0.0
    for _ in range(num_iters):
        gauss_trajs = torch.clamp(mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(n_gauss, horizon, d_a), -1.0, 1.0)
        cand_actions = torch.cat([prior_trajs, gauss_trajs], dim=0)  # [N, H, d_a]

        z = z0.expand(num_samples, -1)
        total_ret = torch.zeros(num_samples)
        for t in range(horizon):
            at = cand_actions[:, t]
            total_ret = total_ret + (gamma**t) * wm.pred_reward(z, at)
            z = wm.step_latent(z, at)
        # 终端第 H 步自举长期 Q 价值！
        total_ret = total_ret + (gamma**horizon) * wm.pred_q(z, wm.policy_prior(z))

        topk_vals, topk_idx = torch.topk(total_ret, k=48)
        best_return = float(topk_vals[0].item())
        elites = cand_actions[topk_idx]
        weights = F.softmax((topk_vals - topk_vals.max()) / temp, dim=0).view(-1, 1, 1)
        mu = (weights * elites).sum(dim=0)
        std = torch.sqrt((weights * (elites - mu.unsqueeze(0)).pow(2)).sum(dim=0) + 1e-6).clamp(0.05, 1.0)

    return mu[0].numpy(), best_return


# ============================================================================
# 第二部分：带中心强排斥漩涡阱的 2D 机械臂导航环境（检验多步前瞻 MPPI vs 短视单步策略！）
# ============================================================================


class HazardWellControlEnv:
    """起点 (-0.42, -0.42) -> 目标 (+0.42, +0.42)，正中心 (0, 0) 存在半径 0.24m 的高惩罚减速泥潭！"""

    def __init__(self) -> None:
        self.dt = 0.08
        self.goal = np.array([0.42, 0.42], dtype=np.float32)

    def get_obs(self, pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
        return np.concatenate([pos, vel, self.goal - pos]).astype(np.float32)

    def step_physics(self, pos: np.ndarray, vel: np.ndarray, act: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        a = np.clip(act, -1.0, 1.0).astype(np.float32)
        n_vel = np.clip(0.85 * vel + 1.15 * a, -1.2, 1.2)
        n_pos = np.clip(pos + self.dt * n_vel, -0.65, 0.65)

        dist_goal = float(np.linalg.norm(n_pos - self.goal))
        dist_hazard = float(np.linalg.norm(n_pos))
        # 掉入中心半径 0.24m 危险区扣除剧烈惩罚 -2.2！
        hazard_pen = 2.2 * math.exp(-((dist_hazard / 0.19) ** 2)) if dist_hazard < 0.32 else 0.0
        rew = float(1.5 * np.exp(-3.5 * dist_goal) - hazard_pen - 0.02 * np.sum(a**2))
        return n_pos, n_vel, rew


import math  # noqa: E402


def collect_mixed_experience(n_eps: int = 220, ep_len: int = 20) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(42)
    env = HazardWellControlEnv()
    obs_l, act_l, rew_l, ret_l = [], [], [], []

    for _ in range(n_eps):
        p = rng.uniform(-0.55, 0.50, size=2).astype(np.float32)
        v = rng.uniform(-0.4, 0.4, size=2).astype(np.float32)
        ep_o, ep_a, ep_r = [], [], []
        for _ in range(ep_len):
            ep_o.append(env.get_obs(p, v))
            # 混合随机探索动作与粗糙向目标推力，覆盖安全走廊与泥潭惩罚全空间！
            rough_dir = (env.goal - p) / (np.linalg.norm(env.goal - p) + 1e-6)
            a = np.clip(0.45 * rough_dir + rng.normal(0.0, 0.75, size=2), -1.0, 1.0).astype(np.float32)
            p, v, r = env.step_physics(p, v, a)
            ep_a.append(a)
            ep_r.append(r)
        ep_o.append(env.get_obs(p, v))

        # 计算蒙特卡洛折扣回报用于监督 Q 头与次优反应式先验
        g = 0.0
        ep_ret = [0.0] * ep_len
        for t in reversed(range(ep_len)):
            g = ep_r[t] + 0.96 * g
            ep_ret[t] = g

        obs_l.append(np.array(ep_o))
        act_l.append(np.array(ep_a))
        rew_l.append(np.array(ep_r))
        ret_l.append(np.array(ep_ret))

    return {
        "obs": torch.from_numpy(np.array(obs_l, dtype=np.float32)),   # [N, T+1, 6]
        "act": torch.from_numpy(np.array(act_l, dtype=np.float32)),   # [N, T, 2]
        "rew": torch.from_numpy(np.array(rew_l, dtype=np.float32)),   # [N, T]
        "ret": torch.from_numpy(np.array(ret_l, dtype=np.float32)),   # [N, T]
    }


def main() -> None:
    print("=" * 78)
    print("Phase 11 - 02: TD-MPC2 无解码器隐空间规划 —— SimNorm 防坍缩与 MPPI 实时避险")
    print("=" * 78)

    torch.set_num_threads(1)
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. 验证 SimNorm 严格单纯形范数守恒性质：`sum(z) == D / V` 恒成立！
    sn = SimplicialNorm(group_size=8)
    z_raw = torch.randn(16, 64) * 50.0
    z_sim = sn(z_raw)
    assert torch.allclose(z_sim.sum(dim=-1), torch.full((16,), 8.0), atol=1e-5)

    ds = collect_mixed_experience(n_eps=220, ep_len=20)
    wm = MiniTDMPC2WorldModel(obs_dim=6, act_dim=2, latent_dim=64)
    opt = torch.optim.AdamW(wm.parameters(), lr=3.5e-3, weight_decay=1e-4)

    consist_curve, rew_loss_curve = [], []
    N_ep = ds["act"].shape[0]
    unroll_k = 5

    for _ in range(220):
        ep_i = torch.randint(0, N_ep, (64,))
        t0 = torch.randint(0, 20 - unroll_k, (64,))
        z_cur = wm.encode(ds["obs"][ep_i, t0])

        loss_cons, loss_r, loss_q, loss_pi = torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0), torch.tensor(0.0)
        for h in range(unroll_k):
            a_h = ds["act"][ep_i, t0 + h]
            r_gt = ds["rew"][ep_i, t0 + h]
            ret_gt = ds["ret"][ep_i, t0 + h]
            next_obs = ds["obs"][ep_i, t0 + h + 1]

            # 无解码器隐空间自监督一致性损失：预测下一隐状态逼近真实下一帧编码 (stop_grad)！
            with torch.no_grad():
                z_next_target = wm.encode(next_obs)

            r_pred = wm.pred_reward(z_cur, a_h)
            q_pred = wm.pred_q(z_cur, a_h)
            z_next_pred = wm.step_latent(z_cur, a_h)

            loss_cons = loss_cons + F.mse_loss(z_next_pred, z_next_target)
            loss_r = loss_r + F.mse_loss(r_pred, r_gt)
            loss_q = loss_q + F.mse_loss(q_pred, ret_gt)
            # 优势加权克隆训练一个粗糙反应式先验（短视倾向走对角捷径）
            adv_w = F.softmax(ret_gt * 0.5, dim=0).detach()
            loss_pi = loss_pi + (adv_w * (wm.policy_prior(z_cur.detach()) - a_h).pow(2).sum(dim=-1)).sum()
            z_cur = z_next_pred

        total = (2.0 * loss_cons + loss_r + 0.25 * loss_q + 0.5 * loss_pi) / unroll_k
        opt.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(wm.parameters(), 2.0)
        opt.step()

        consist_curve.append(float((loss_cons / unroll_k).item()))
        rew_loss_curve.append(float((loss_r / unroll_k).item()))

    # 2. 闭环对比：1) 仅用单步粗糙反应式策略 `wm.policy_prior(z)` vs 2) 在线 `MPPI (H=7, N=256)` 隐空间前瞻规划！
    wm.eval()
    env = HazardWellControlEnv()

    def eval_controller(use_mppi: bool) -> dict[str, np.ndarray | float]:
        p = np.array([-0.42, -0.42], dtype=np.float32)
        v = np.zeros(2, dtype=np.float32)
        path = [p.copy()]
        ep_ret = 0.0
        min_hazard_d = 999.0
        for _ in range(28):
            ob_t = torch.from_numpy(env.get_obs(p, v))
            if use_mppi:
                act, _ = mppi_latent_planner(wm, ob_t, horizon=7, num_samples=256, num_iters=5)
            else:
                with torch.no_grad():
                    act = wm.policy_prior(wm.encode(ob_t.unsqueeze(0))).squeeze(0).numpy()
            p, v, r = env.step_physics(p, v, act)
            path.append(p.copy())
            ep_ret += r
            min_hazard_d = min(min_hazard_d, float(np.linalg.norm(p)))
        return {"path": np.array(path), "return": ep_ret, "min_d": min_hazard_d, "final_err": float(np.linalg.norm(p - env.goal))}

    res_prior = eval_controller(use_mppi=False)
    res_mppi = eval_controller(use_mppi=True)

    # 检验编码器表征多样性（绝未坍缩到同一向量！）与 MPPI 显著超越单步反应先验！
    with torch.no_grad():
        sample_z = wm.encode(ds["obs"][:32, 0])
        latent_pairwise_dist = float(torch.pdist(sample_z).mean().item())
    assert latent_pairwise_dist > 0.35, f"Encoder collapsed! pairwise dist={latent_pairwise_dist}"
    assert float(res_mppi["return"]) > float(res_prior["return"]) + 2.5 and float(res_mppi["final_err"]) < 0.08, (
        f"MPPI planning did not outperform prior: mppi_ret={res_mppi['return']:.2f}, prior_ret={res_prior['return']:.2f}, err={res_mppi['final_err']:.3f}"
    )

    print("\n[1] 无解码器表征防坍缩与动力学一致性校验:")
    print(f"  ✓ SimNorm 单纯形特征平均成对距离 = **{latent_pairwise_dist:.3f}** (零像素解码器依然保持丰富几何区分度！)")
    print(f"  ✓ 5 步隐转移一致性 MSE : {consist_curve[0]:.4f} -> **{consist_curve[-1]:.4f}** | 奖励预测 MSE -> **{rew_loss_curve[-1]:.4f}**")

    print("\n[2] 在线测试时算力对比 (穿越中心危险惩罚场):")
    print(f"  ⚠️ 纯反应式策略先验 (`policy_prior`) : 累积回报 = {float(res_prior['return']):6.2f} | 距危险心最近 = {float(res_prior['min_d'])*100:.1f} cm")
    print(f"  🚀 TD-MPC2 在线 MPPI (`H=7, N=256`)  : 累积回报 = **{float(res_mppi['return']):6.2f}** | 绕开危险心净空 = **{float(res_mppi['min_d'])*100:.1f} cm** | 终点误差 = {float(res_mppi['final_err'])*100:.1f} cm！")

    # 双联对比可视化
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))

    axes[0].plot(consist_curve, "-", color="#8e44ad", lw=2.4, label="Latent Consistency MSE ||d(z,a) - sg(h(o'))||^2")
    axes[0].plot(rew_loss_curve, "--", color="#27ae60", lw=2.2, label="Multi-Step Reward Prediction MSE")
    axes[0].set_title("Decoder-Free TD-MPC2 Latent World Model Convergence", fontsize=10.5)
    axes[0].set_xlabel("Training Iteration")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8.4)

    gx, gy = np.meshgrid(np.linspace(-0.6, 0.6, 80), np.linspace(-0.6, 0.6, 80))
    hazard_map = 2.2 * np.exp(-((gx**2 + gy**2) / (0.19**2)))
    axes[1].contourf(gx, gy, hazard_map, levels=18, cmap="Reds", alpha=0.55)
    p_pr = np.asarray(res_prior["path"])
    p_mp = np.asarray(res_mppi["path"])
    axes[1].plot(p_pr[:, 0], p_pr[:, 1], "o--", color="#e67e22", ms=3.8, lw=2.1, label=f"1-Step Policy Prior (Ret={float(res_prior['return']):.1f})")
    axes[1].plot(p_mp[:, 0], p_mp[:, 1], "s-", color="#27ae60", ms=4.2, lw=2.6, label=f"TD-MPC2 Latent MPPI (Ret={float(res_mppi['return']):.1f})")
    axes[1].scatter([-0.42], [-0.42], s=95, color="#2c3e50", zorder=6, label="Start (-0.42, -0.42)")
    axes[1].scatter([0.42], [0.42], marker="*", s=240, color="#f1c40f", edgecolors="black", zorder=6, label="Goal (+0.42, +0.42)")
    axes[1].set_title("Latent MPPI Planning Dodges Central Hazard Well", fontsize=10.5)
    axes[1].set_xlabel("Workspace X (m)")
    axes[1].set_ylabel("Workspace Y (m)")
    axes[1].set_aspect("equal")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    print("\n[3] 保存 TD-MPC2 无解码器学习与隐空间 MPPI 规划对比图:")
    save_fig(fig, phase=11, filename="02_tdmpc2_simnorm_mppi_planning.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 在隐空间一致性损失 `||d_ψ(z_t, a_t) - sg(h_ψ(o_{t+1}))||^2` 中，如果漏掉了目标端的 `stop_gradient` (`detach()`)，会发生什么？")
    print("A1: 即使加了奖励头，编码器 `h_ψ` 也会受到巨大捷径压力把所有时刻的隐状态挤压到少数低秩方向上降低预测难度；")
    print("    加上 `sg(h_ψ(o_{t+1}))`（以及 EMA 目标编码器）能确保只有动力学预测器在追赶锚定特征，表征稳定性大幅跃升！")
    print("\nQ2: 为什么 MPPI 第 H 步末尾一定要加一项 `γ^H Q(s_H, π(s_H))`，如果只累加前 `H=5` 步瞬时奖励会怎样？")
    print("A2: 变成“鼠目寸光的贪心鬼”！如果绕开大障碍物需要先往侧面走 8 步（前 5 步距离目标反而变远），没有终端长期价值 `Q` 指引方向，")
    print("    短视的 5 步规划器会宁可卡在障碍物正面原地不动也不肯绕路！")


if __name__ == "__main__":
    main()
