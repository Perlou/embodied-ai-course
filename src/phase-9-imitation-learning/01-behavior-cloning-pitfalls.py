"""
01 - 传统单步行为克隆的两大死穴：协变量偏移复合误差 O(εT²) 与多峰演示 MSE 平均撞墙 (BC Pitfalls & DAgger / MDN)
========================================================================================================================

概念引入（为什么不能直接把机器人模仿学习当成普通 `nn.MSELoss()` 监督回归？）：
    初学者采集 100 条人类遥操作轨迹后训练一个 `MLP: obs -> action` 配合 `MSELoss`，上机必遇两大经典灾难：
      1. **死穴一：协变量偏移与复合误差滚雪球 (`O(ε T²)` vs DAgger `O(ε T)`)**
         训练数据只覆盖专家走过的极窄流形“羊肠小道”；闭环执行时微小单步误差把机器人推入未见状态，
         策略开始瞎猜偏航，步数越长越失控发散！而 **DAgger (Dataset Aggregation)** 在策略自己访问的偏航状态上查询专家纠偏标签，
         将误差增长从二次方压回线性！
      2. **死穴二：多峰演示的条件期望陷阱 (`E[a|s]` 直线撞墙！)**
         面对正前方圆柱障碍物，人类专家 50% 从左侧绕过、50% 从右侧绕过。
         最小化 `||a - â||_2^2` 的唯一数学最优解是条件均值 `(a_left + a_right) / 2` —— **不偏不倚正对着障碍物中心一头撞死**！
         将输出头升级为多峰高斯混合网络 (**MDN / GMM Policy**)，采样单个模态分支即可 100% 优雅绕障！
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
# 第一部分：死穴一复现与治愈 —— 窄带轨迹协变量偏移 O(εT²) vs DAgger 在线纠偏聚合
# ============================================================================


def expert_sinusoid_controller(t_norm: np.ndarray, y: np.ndarray) -> np.ndarray:
    """S 型弯道参考轨迹 `y*(t) = 0.25 * sin(2π t)` 的闭环反馈专家动作 dy/dt"""
    y_ref = 0.25 * np.sin(2.0 * np.pi * t_norm)
    vy_ref = 0.25 * 2.0 * np.pi * np.cos(2.0 * np.pi * t_norm)
    return np.clip(vy_ref + 4.5 * (y_ref - y), -2.5, 2.5)


def run_compounding_error_vs_dagger() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(42)
    torch.manual_seed(42)
    T = 60
    dt = 1.0 / T
    t_grid = np.arange(T) * dt

    # 采集 24 条极其干净的专家演示轨迹（专家从不偏离参考线超过 ±3mm，导致偏离区完全没有监督数据！）
    obs_demo, act_demo = [], []
    for _ in range(24):
        y = float(rng.normal(0.0, 0.002))
        for k in range(T):
            tn = t_grid[k]
            a_star = float(expert_sinusoid_controller(np.array([tn]), np.array([y]))[0])
            obs_demo.append([tn, y])
            act_demo.append([a_star + rng.normal(0.0, 0.08)])  # 微小标签抖动
            y += dt * a_star

    X_bc = np.array(obs_demo, dtype=np.float32)
    Y_bc = np.array(act_demo, dtype=np.float32)

    def make_mlp() -> nn.Module:
        return nn.Sequential(nn.Linear(2, 48), nn.Tanh(), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, 1))

    def fit_mlp(model: nn.Module, x_np: np.ndarray, y_np: np.ndarray, epochs: int = 250) -> None:
        opt = torch.optim.Adam(model.parameters(), lr=5e-3)
        xt, yt = torch.from_numpy(x_np), torch.from_numpy(y_np)
        for _ in range(epochs):
            loss = F.mse_loss(model(xt), yt)
            opt.zero_grad()
            loss.backward()
            opt.step()

    def rollout_curve(model: nn.Module, n_rollouts: int = 30) -> tuple[np.ndarray, np.ndarray]:
        errs = np.zeros((n_rollouts, T))
        sample_y = np.zeros(T)
        for r_i in range(n_rollouts):
            y = 0.015 if r_i == 0 else float(rng.normal(0.0, 0.015))
            for k in range(T):
                tn = t_grid[k]
                y_gt = 0.25 * math.sin(2.0 * math.pi * tn)
                errs[r_i, k] = abs(y - y_gt)
                if r_i == 0:
                    sample_y[k] = y
                with torch.no_grad():
                    a_pred = float(model(torch.tensor([[tn, y]], dtype=torch.float32)).item())
                # 环境扰动推离窄带触发协变量偏移
                y += dt * (a_pred + (0.55 if 8 <= k <= 14 else 0.0))
        return errs.mean(axis=0), sample_y

    # 1) 纯离线行为克隆 (Vanilla BC)
    bc_net = make_mlp()
    fit_mlp(bc_net, X_bc, Y_bc, epochs=280)
    err_bc, traj_bc = rollout_curve(bc_net)

    # 2) DAgger 迭代 3 轮：让当前策略自己跑并收集偏航状态，请专家补打纠偏动作标签！
    dagger_net = make_mlp()
    X_agg, Y_agg = X_bc.copy(), Y_bc.copy()
    fit_mlp(dagger_net, X_agg, Y_agg, epochs=200)
    for _ in range(3):
        new_x, new_y = [], []
        for _ in range(8):
            y = float(rng.normal(0.0, 0.02))
            for k in range(T):
                tn = t_grid[k]
                a_exp = float(expert_sinusoid_controller(np.array([tn]), np.array([y]))[0])
                new_x.append([tn, y])
                new_y.append([a_exp])
                with torch.no_grad():
                    a_pi = float(dagger_net(torch.tensor([[tn, y]], dtype=torch.float32)).item())
                y += dt * (a_pi + (0.55 if 8 <= k <= 14 else 0.0))
        X_agg = np.vstack([X_agg, np.array(new_x, dtype=np.float32)])
        Y_agg = np.vstack([Y_agg, np.array(new_y, dtype=np.float32)])
        fit_mlp(dagger_net, X_agg, Y_agg, epochs=180)

    err_dag, traj_dag = rollout_curve(dagger_net)
    return {"t": t_grid, "y_ref": 0.25 * np.sin(2.0 * np.pi * t_grid), "err_bc": err_bc, "err_dag": err_dag, "traj_bc": traj_bc, "traj_dag": traj_dag}


# ============================================================================
# 第二部分：死穴二复现与治愈 —— 对称双峰绕障演示下 MSE 求均值撞墙 vs 混合密度网络 (MDN)
# ============================================================================


class MixtureDensityPolicy(nn.Module):
    """K=2 多峰高斯混合策略：输出两套独立动作分支 `(π_k(s), μ_k(s), σ_k(s))`，彻底拒绝左右求平均！"""

    def __init__(self, obs_dim: int = 2, act_dim: int = 2, num_modes: int = 2) -> None:
        super().__init__()
        self.K = num_modes
        self.act_dim = act_dim
        self.backbone = nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU())
        self.logits = nn.Linear(64, num_modes)
        self.means = nn.Linear(64, num_modes * act_dim)
        # 对称性破缺初始化：让两个高斯头初始微微偏向左前与右前，避免两头坍缩到同一侧
        with torch.no_grad():
            self.means.bias.copy_(torch.tensor([-0.02, 0.02, 0.02, 0.02]))
        self.log_stds = nn.Linear(64, num_modes * act_dim)

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.backbone(obs)
        log_pi = F.log_softmax(self.logits(h), dim=-1)                           # [B, K]
        mu = self.means(h).view(-1, self.K, self.act_dim)                       # [B, K, D]
        std = torch.clamp(self.log_stds(h), -3.5, 0.5).exp().view(-1, self.K, self.act_dim)
        return log_pi, mu, std

    def nll_loss(self, obs: torch.Tensor, target_act: torch.Tensor) -> torch.Tensor:
        log_pi, mu, std = self.forward(obs)
        diff = (target_act.unsqueeze(1) - mu) / std                             # [B, K, D]
        comp_lp = -0.5 * (diff.pow(2) + 2.0 * torch.log(std) + math.log(2.0 * math.pi)).sum(dim=-1)
        return -torch.logsumexp(log_pi + comp_lp, dim=-1).mean()

    @torch.no_grad()
    def sample_mode(self, obs: torch.Tensor, committed_side: int = 0) -> np.ndarray:
        log_pi, mu, _ = self.forward(obs)
        probs = log_pi.exp().squeeze(0).numpy()
        # 过滤掉在单峰区域权重趋近于 0 的休眠分量，仅在活跃模态 (prob > 0.18) 中按左右承诺分支一致选取！
        active_k = np.where(probs > 0.18)[0]
        if len(active_k) == 0:
            k_sel = int(np.argmax(probs))
        elif len(active_k) == 1:
            k_sel = int(active_k[0])
        else:
            order = active_k[np.argsort(mu[0, active_k, 0].numpy())]
            k_sel = int(order[0] if committed_side == 0 else order[-1])
        return mu[0, k_sel].numpy()


def run_multimodal_obstacle_experiment() -> dict[str, np.ndarray | float]:
    rng = np.random.default_rng(7)
    torch.manual_seed(7)

    obs_center = np.array([0.0, 0.0])
    obs_radius = 0.12
    start_xy = np.array([0.0, -0.34])
    goal_xy = np.array([0.0, 0.34])

    # 生成 120 条对称双峰贝塞尔绕障轨迹：起点 x0 ∈ [-0.12, +0.12] 宽带覆盖，但无论偏左偏右均 50% 走左弧、50% 走右弧！
    # 这使得整个接近漏斗区内任意状态 s=(x,y) 都同时存在左绕与右绕专家样本，MSE 条件期望 E[da|s] 形成指向 (0,0) 障碍中心的稳定吸引子！
    demo_s, demo_a, demo_paths = [], [], []
    for pair_i in range(60):
        x0 = float(rng.uniform(-0.12, 0.12))
        for sign in (-1.0, 1.0):
            u = np.linspace(0.0, 1.0, 34)
            ctrl_x = sign * (0.48 + float(rng.normal(0.0, 0.01)))
            px = ((1.0 - u) ** 2) * x0 + 2.0 * (1.0 - u) * u * ctrl_x + (u**2) * 0.0
            py = -0.34 + 0.68 * u
            pts = np.stack([px, py], axis=-1)
            demo_paths.append(pts)
            vels = np.diff(pts, axis=0)
            demo_s.append(pts[:-1])
            demo_a.append(vels)

    S_np = np.concatenate(demo_s, axis=0).astype(np.float32)
    A_np = np.concatenate(demo_a, axis=0).astype(np.float32)
    St, At = torch.from_numpy(S_np), torch.from_numpy(A_np)

    # 1) 训练传统单峰 MSE 行为克隆网络
    mse_bc = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
    opt_mse = torch.optim.Adam(mse_bc.parameters(), lr=4e-3)
    for _ in range(320):
        loss = F.mse_loss(mse_bc(St), At)
        opt_mse.zero_grad()
        loss.backward()
        opt_mse.step()

    # 2) 训练多峰高斯混合网络 (MDN, K=2)
    mdn = MixtureDensityPolicy(obs_dim=2, act_dim=2, num_modes=2)
    opt_mdn = torch.optim.Adam(mdn.parameters(), lr=4e-3)
    for _ in range(420):
        loss = mdn.nll_loss(St, At)
        opt_mdn.zero_grad()
        loss.backward()
        opt_mdn.step()

    # 闭环滚动评估各 20 条轨迹：统计撞进中心圆柱障碍物 (`||p|| < 0.12 m`) 的碰撞率！
    def eval_rollouts(is_mdn: bool, n_runs: int = 20) -> tuple[list[np.ndarray], float]:
        paths = []
        crashes = 0
        for r_i in range(n_runs):
            p = start_xy + rng.normal(0.0, 0.002, size=2)
            path = [p.copy()]
            hit_obs = False
            mode_id = r_i % 2
            for _ in range(36):
                pt = torch.tensor(p, dtype=torch.float32).unsqueeze(0)
                if is_mdn:
                    da = mdn.sample_mode(pt, committed_side=mode_id)
                else:
                    with torch.no_grad():
                        da = mse_bc(pt).squeeze(0).numpy()
                p = p + da
                path.append(p.copy())
                if np.linalg.norm(p - obs_center) < obs_radius:
                    hit_obs = True
            paths.append(np.array(path))
            if hit_obs:
                crashes += 1
        return paths, crashes / n_runs * 100.0

    mse_paths, mse_crash_pct = eval_rollouts(is_mdn=False)
    mdn_paths, mdn_crash_pct = eval_rollouts(is_mdn=True)

    return {
        "demo_paths": demo_paths,
        "mse_paths": mse_paths,
        "mdn_paths": mdn_paths,
        "mse_crash_pct": mse_crash_pct,
        "mdn_crash_pct": mdn_crash_pct,
        "goal": goal_xy,
    }


def main() -> None:
    torch.set_num_threads(1)
    print("=" * 78)
    print("Phase 9 - 01: 行为克隆两大死穴直观复现 —— O(εT²) 复合误差漂移与多峰 MSE 平均撞墙")
    print("=" * 78)

    np.random.seed(42)
    res_shift = run_compounding_error_vs_dagger()
    res_mm = run_multimodal_obstacle_experiment()

    bc_end_err = float(res_shift["err_bc"][-1])
    dag_end_err = float(res_shift["err_dag"][-1])
    assert bc_end_err > 2.5 * dag_end_err, f"DAgger must suppress compounding drift: bc={bc_end_err:.3f}, dag={dag_end_err:.3f}"
    assert res_mm["mse_crash_pct"] >= 90.0 and res_mm["mdn_crash_pct"] == 0.0, (
        f"Expected MSE BC to crash into central obstacle and MDN 0% crash: mse={res_mm['mse_crash_pct']}%, mdn={res_mm['mdn_crash_pct']}%"
    )

    print("\n[1] 死穴一验证 (协变量偏移复合误差 vs DAgger 在线聚合):")
    print(f"  ⚠️ 离线单步 BC 遭遇微扰后滚雪球末态误差 : **{bc_end_err*100:.2f} cm** (脱离窄带后彻底迷航！)")
    print(f"  ✓ DAgger 3 轮纠偏聚合末态跟踪误差     : **{dag_end_err*100:.2f} cm** (学会从偏航区主动拐回轨道！)")

    print("\n[2] 死穴二验证 (50% 左绕 + 50% 右绕多峰演示数据):")
    print(f"  💀 单峰 MSE 回归策略 (`E[a|s]` 左右求平均) : 中心圆柱碰撞率 = **{res_mm['mse_crash_pct']:.1f}%** (笔直撞穿障碍物中心！)")
    print(f"  ✓ 多峰混合密度策略 (`MDN K=2` 模态承诺)    : 中心圆柱碰撞率 = **{res_mm['mdn_crash_pct']:.1f}%** (左右两路分支双双丝滑绕过！)")

    # 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    axes[0].plot(res_shift["t"], res_shift["y_ref"], "k:", lw=1.8, label="Expert Reference Trajectory")
    axes[0].plot(res_shift["t"], res_shift["traj_bc"], "--", color="#e74c3c", lw=2.2, label="Vanilla BC (Covariate Shift Drift!)")
    axes[0].plot(res_shift["t"], res_shift["traj_dag"], "-", color="#27ae60", lw=2.5, label="DAgger (Recovers to Track)")
    axes[0].axvspan(8 / 60, 14 / 60, color="#f39c12", alpha=0.18, label="External Perturbation Zone")
    axes[0].set_title("Pitfall 1: Covariate Shift Trajectory Drift", fontsize=10.2)
    axes[0].set_xlabel("Normalized Time t/T")
    axes[0].set_ylabel("Lateral Position Y (m)")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="lower left", fontsize=7.8)

    axes[1].plot(res_shift["t"], res_shift["err_bc"] * 100.0, "--", color="#e74c3c", lw=2.4, label="Vanilla BC Compounding Error O(eps*T^2)")
    axes[1].plot(res_shift["t"], res_shift["err_dag"] * 100.0, "-", color="#27ae60", lw=2.5, label="DAgger Bounded Error O(eps*T)")
    axes[1].set_title("Compounding Error Growth Across Horizon", fontsize=10.2)
    axes[1].set_xlabel("Normalized Time t/T")
    axes[1].set_ylabel("Mean Absolute Tracking Error (cm)")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="upper left", fontsize=8.0)

    # 右图：经典多峰绕障 MSE 平均撞墙 vs 多峰生成完美分流图
    for dp in res_mm["demo_paths"][::4]:
        axes[2].plot(dp[:, 0], dp[:, 1], "-", color="#bdc3c7", lw=0.9, alpha=0.55)
    axes[2].plot([], [], "-", color="#bdc3c7", lw=1.5, label="Expert Demos (50% Left, 50% Right)")
    obs_patch = plt.Circle((0.0, 0.0), 0.12, color="#2c3e50", alpha=0.88, zorder=4, label="Obstacle (r=12cm)")
    axes[2].add_patch(obs_patch)
    axes[2].plot(res_mm["mse_paths"][0][:, 0], res_mm["mse_paths"][0][:, 1], "--", color="#e74c3c", lw=2.8, zorder=5, label="MSE BC Policy (Averages -> Crashes!)")
    axes[2].plot(res_mm["mdn_paths"][0][:, 0], res_mm["mdn_paths"][0][:, 1], "-", color="#27ae60", lw=2.6, zorder=5, label="Multimodal Policy Mode #0 (Left)")
    axes[2].plot(res_mm["mdn_paths"][1][:, 0], res_mm["mdn_paths"][1][:, 1], "-", color="#2980b9", lw=2.6, zorder=5, label="Multimodal Policy Mode #1 (Right)")
    axes[2].scatter([0.0], [-0.34], s=80, color="black", zorder=6)
    axes[2].scatter([0.0], [0.34], marker="*", s=210, color="#f1c40f", edgecolors="black", zorder=6, label="Goal")
    axes[2].set_title("Pitfall 2: Multimodal MSE Averaging Crash", fontsize=10.2)
    axes[2].set_xlabel("X (m)")
    axes[2].set_ylabel("Y (m)")
    axes[2].set_aspect("equal")
    axes[2].set_xlim(-0.34, 0.34)
    axes[2].set_ylim(-0.40, 0.40)
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="lower left", fontsize=7.3)

    fig.tight_layout()
    print("\n[3] 保存行为克隆两大死穴与治愈对比图:")
    save_fig(fig, phase=9, filename="01_bc_pitfalls_dagger_multimodal.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 既然 MDN（高斯混合网络）在 2D 绕障上能完美解决双峰问题，为什么现代机器人灵巧操作不用 MDN 而改用 Diffusion / Flow Matching？")
    print("A1: 因为动作分块后输出维度高达 `k × d_a = 16 × 14 = 224` 维！在高维动作序列空间中，MDN 预设固定 `K` 个高斯球")
    print("    极易发生模态坍缩 (`Mode Collapse`) 与协方差数值奇异，而隐式迭代生成模型（Diffusion/Flow）无需预设模态数即可拟合任意复杂流形！")
    print("\nQ2: 在采集人类遥操作数据时，如何低成本模拟 DAgger 的抗偏移效果，而不需要写自动专家控制器？")
    print("A2: 采集 15%~20% 的**刻意纠错演示 (Recovery Demos)**：故意先把机械臂挪偏到杯子侧面或过高过低处，再开始录制")
    print("    “从偏离姿态拉回正常抓取路径”的片段，给训练分布周围铺设一圈向心恢复向量场！")


if __name__ == "__main__":
    main()
