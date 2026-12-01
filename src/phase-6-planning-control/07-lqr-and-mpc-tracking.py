"""
07 - 最优控制双璧：离散 LQR 黎卡提方程求解与滚动时域模型预测控制 (Discrete LQR & MPC)
========================================================================================

概念引入（连接经典最优控制与现代具身 Diffusion Policy / TD-MPC2 世界模型的桥梁！）：
    1. **离散线性二次调节器 (`LQR`)**：通过求解离散代数黎卡提方程 (DARE)，自动给出权衡跟踪误差 `x^T Q x` 与能耗 `u^T R u`
       的全局最优线性反馈增益 `u* = -K x`。但它的致命软肋是**看不见未来的硬力矩饱和与前方障碍物**！
    2. **模型预测控制 (`MPC`, Receding Horizon Optimization)**：
       每一步测量当前真实状态 `x_t`，在内部模型上向前推演 `H` 步，显式把「电机最大推力 `|u| <= u_max`」与「动态障碍物禁区」
       写进优化约束，解出 `[u_0*, ..., u_{H-1}*]` 后**只执行第 1 步 `u_0*`**，下一拍重新测量再算！
       本脚本直观展示：高速冲向障碍区时，短视控制器刹车不及撞墙，而长视野 MPC 提前 0.5 秒主动预判减速并贴边优雅绕过！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.optimize import minimize

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从零求解离散代数黎卡提方程 (DARE) 与带硬约束滚动时域 MPC 控制器
# ============================================================================


def solve_dare_lqr(
    A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray, max_iters: int = 1000, tol: float = 1e-10
) -> tuple[np.ndarray, np.ndarray]:
    """值迭代求解离散代数黎卡提方程 P = Q + A^T P A - A^T P B (R + B^T P B)^-1 B^T P A，返回 (K, P)"""
    P = Q.copy().astype(np.float64)
    for _ in range(max_iters):
        BtP = B.T @ P
        K = np.linalg.solve(R + BtP @ B, BtP @ A)
        P_next = Q + A.T @ P @ (A - B @ K)
        if float(np.max(np.abs(P_next - P))) < tol:
            P = P_next
            break
        P = P_next
    K_opt = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K_opt, P


def build_double_integrator_2d(dt: float = 0.05, mass: float = 1.2) -> tuple[np.ndarray, np.ndarray]:
    """二维平面全向移动底盘/末端质点离散状态方程 x = [px, py, vx, vy]^T, u = [fx, fy]^T"""
    A = np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    b_p = 0.5 * (dt**2) / mass
    b_v = dt / mass
    B = np.array(
        [
            [b_p, 0.0],
            [0.0, b_p],
            [b_v, 0.0],
            [0.0, b_v],
        ],
        dtype=np.float64,
    )
    return A, B


def rollout_linear(A: np.ndarray, B: np.ndarray, x0: np.ndarray, u_seq: np.ndarray) -> np.ndarray:
    """给定初始状态 x0 [4] 与控制序列 u_seq [H, 2]，前向推演未来状态序列 X [H+1, 4]"""
    H = len(u_seq)
    X = np.zeros((H + 1, len(x0)), dtype=np.float64)
    X[0] = x0
    for k in range(H):
        X[k + 1] = A @ X[k] + B @ u_seq[k]
    return X


def mpc_step_obstacle_avoidance(
    A: np.ndarray,
    B: np.ndarray,
    x_curr: np.ndarray,
    x_goal: np.ndarray,
    horizon: int,
    u_max: float,
    obs_center: np.ndarray,
    obs_safe_r: float,
    u_warmstart: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    求解未来 H 步受控动力学轨迹优化：
      - 目标函数：阶段位置/速度跟踪代价 + 控制平滑与能耗代价 + 终端代价；
      - 硬盒约束：每拍推力严格受限于 `[-u_max, +u_max]`；
      - 非凸避障硬约束：预测视野内每一步位置均须留在圆形障碍禁区之外 `||p_k - p_obs||^2 >= r_safe^2`！
    返回：立即执行的第 1 步控制 `u_0*`、完整最优控制序列 `U*`（供下一拍移位热启动！）及想象的未来轨迹 `X*`。
    """
    if u_warmstart is None:
        u_init = np.zeros((horizon, 2))
        # 微小偏置打破完全对称直线穿心奇异鞍点
        u_init[:, 1] = 0.5
    else:
        u_init = np.vstack([u_warmstart[1:], u_warmstart[-1:]])

    Q_diag = np.array([18.0, 18.0, 1.5, 1.5])
    Qf_diag = np.array([65.0, 65.0, 8.0, 8.0])
    r_weight = 0.04

    def cost_fn(u_flat: np.ndarray) -> float:
        U = u_flat.reshape(horizon, 2)
        X = rollout_linear(A, B, x_curr, U)
        err = X[:-1] - x_goal
        stage_cost = float(np.sum((err**2) * Q_diag)) + r_weight * float(np.sum(U**2))
        if horizon > 1:
            stage_cost += 0.08 * float(np.sum(np.diff(U, axis=0) ** 2))
        term_err = X[-1] - x_goal
        term_cost = float(np.sum((term_err**2) * Qf_diag))
        return stage_cost + term_cost

    def obs_ineq_constraints(u_flat: np.ndarray) -> np.ndarray:
        U = u_flat.reshape(horizon, 2)
        X = rollout_linear(A, B, x_curr, U)
        diffs = X[1:, :2] - obs_center
        return np.sum(diffs**2, axis=1) - (obs_safe_r**2)

    bounds = [(-u_max, u_max)] * (2 * horizon)
    res = minimize(
        cost_fn,
        x0=u_init.ravel(),
        method="SLSQP",
        bounds=bounds,
        constraints=[{"type": "ineq", "fun": obs_ineq_constraints}],
        options={"maxiter": 75, "ftol": 1e-5},
    )
    U_opt = res.x.reshape(horizon, 2)
    X_pred = rollout_linear(A, B, x_curr, U_opt)
    return U_opt[0].copy(), U_opt, X_pred


def main() -> None:
    print("=" * 78)
    print("Phase 6 - 07: 最优控制 —— 离散黎卡提 LQR 能量权衡与滚动时域避障 MPC 实战")
    print("=" * 78)

    dt = 0.05
    A, B = build_double_integrator_2d(dt=dt, mass=1.0)

    # 1. 验证从零实现的 DARE 求解器与 SciPy `solve_discrete_are` 机器精度一致，并对比 R 权重对控制峰值的影响！
    from scipy.linalg import solve_discrete_are

    Q_lqr = np.diag([20.0, 20.0, 2.0, 2.0])
    K_aggr, P_aggr = solve_dare_lqr(A, B, Q_lqr, R=0.05 * np.eye(2))   # 昂贵误差 / 廉价能量 -> 激进高增益
    K_gentle, P_gentle = solve_dare_lqr(A, B, Q_lqr, R=2.00 * np.eye(2))  # 昂贵能量 -> 温和节能增益
    P_scipy = solve_discrete_are(A, B, Q_lqr, 0.05 * np.eye(2))
    assert np.allclose(P_aggr, P_scipy, atol=1e-8)

    # 校验闭环状态转移矩阵 (A - B K) 全部特征值严格落在单位圆内（离散渐近稳定充要条件 |λ_i| < 1）！
    eig_max = float(np.max(np.abs(np.linalg.eigvals(A - B @ K_aggr))))
    assert eig_max < 1.0
    print("\n[1] 离散代数黎卡提方程 (DARE) 求解与稳定性校验:")
    print(f"  ✓ 自研值迭代 DARE 与 SciPy 权威解残差 < 1e-8 | 闭环最大特征值模长 |λ|_max = {eig_max:.4f} < 1.0 (全局稳定)")
    print(f"  ✓ 激进权重 (R=0.05) 位置反馈增益 Kp={K_aggr[0,0]:.2f}  vs  节能权重 (R=2.0) Kp={K_gentle[0,0]:.2f}")

    # 2. 核心对决：起点 (-0.6, 0.05) -> 终点 (+0.6, 0.0)，正中间 (0.0, 0.0) 横亘一颗半径 0.22m 障碍区，且推力硬限幅 u_max = 3.5 N！
    #    对比：① 饱和裁剪 LQR（看不见障碍物直接撞穿！）vs ② 长视野滚动 MPC (H=16，含持续侧风未知扰动，展现闭环抗扰 + 前瞻绕障！)
    x_start = np.array([-0.65, 0.04, 0.45, 0.0])  # 带向右初速度冲向障碍物！
    x_goal = np.array([0.65, 0.0, 0.0, 0.0])
    obs_c = np.array([0.0, 0.0])
    obs_r = 0.22
    u_max = 3.5

    # (a) LQR 闭环仿真（力矩被执行器硬截断，且无障碍意识）
    x_lqr = x_start.copy()
    traj_lqr = [x_lqr.copy()]
    for _ in range(75):
        u_cmd = np.clip(-K_aggr @ (x_lqr - x_goal), -u_max, u_max)
        x_lqr = A @ x_lqr + B @ u_cmd
        traj_lqr.append(x_lqr.copy())
    traj_lqr_arr = np.array(traj_lqr)

    # (b) 滚动时域 MPC (H = 16 steps = 0.8s 前瞻视野)，同时在真实环境中注入未知恒定侧向风力扰动 f_wind = [0, -0.45] N！
    x_mpc = x_start.copy()
    traj_mpc = [x_mpc.copy()]
    u_mpc_hist = []
    horizon_dreams: list[np.ndarray] = []
    u_warm = None
    wind_disturb = np.array([0.0, -0.35])

    for step in range(75):
        u0, u_warm, x_dream = mpc_step_obstacle_avoidance(
            A, B, x_mpc, x_goal, horizon=16, u_max=u_max, obs_center=obs_c, obs_safe_r=obs_r, u_warmstart=u_warm
        )
        if step % 10 == 0:
            horizon_dreams.append(x_dream.copy())
        u_mpc_hist.append(u0)
        # 真实物理世界执行 u0 但叠加了内部模型不知道的侧风扰动 -> 靠每步重置起点 x_curr 闭环抵抗！
        x_mpc = A @ x_mpc + B @ (u0 + wind_disturb)
        traj_mpc.append(x_mpc.copy())

    traj_mpc_arr = np.array(traj_mpc)
    u_mpc_arr = np.array(u_mpc_hist)

    min_dist_lqr = float(np.min(np.linalg.norm(traj_lqr_arr[:, :2] - obs_c, axis=1)))
    min_dist_mpc = float(np.min(np.linalg.norm(traj_mpc_arr[:, :2] - obs_c, axis=1)))
    final_goal_err_cm = float(np.linalg.norm(traj_mpc_arr[-1, :2] - x_goal[:2]) * 100.0)

    assert min_dist_lqr < 0.08, "Expected blind LQR to crash deep through central obstacle!"
    assert min_dist_mpc >= obs_r - 0.012, f"MPC violated obstacle boundary: min_dist={min_dist_mpc:.3f} < {obs_r}"
    assert np.max(np.abs(u_mpc_arr)) <= u_max + 1e-6 and final_goal_err_cm < 4.0

    print("\n[2] 带推力硬上限 (|u|<=3.5N) 与未知侧风扰动的避障跟踪实测:")
    print(f"  ⚠️ 传统饱和 LQR 距障碍中心最近距离 : {min_dist_lqr*100:5.2f} cm < 安全半径 22.0 cm (一头撞穿障碍区！)")
    print(f"  ✓ 滚动时域 MPC (H=16) 最近距离     : **{min_dist_mpc*100:5.2f} cm** (提前预判打方向贴边绕过，终点误差 {final_goal_err_cm:.2f} cm！)")
    print(f"  ✓ MPC 控制力严格遵守物理限幅       : max |u| = {np.max(np.abs(u_mpc_arr)):.3f} N <= {u_max:.2f} N")

    # 3. 可视化：左图展示 LQR 穿墙 vs MPC 绕障轨迹 + 绿色前瞻想象扇面 (Dream Rollouts)，右图受限推力指令时序曲线
    fig = plt.figure(figsize=(14.6, 5.3))

    ax1 = fig.add_subplot(1, 2, 1)
    obs_patch = plt.Circle(obs_c, obs_r, color="#c0392b", alpha=0.80, label="Keep-Out Obstacle (r=0.22m)")
    ax1.add_patch(obs_patch)

    for idx_d, dream in enumerate(horizon_dreams):
        ax1.plot(
            dream[:, 0],
            dream[:, 1],
            "-",
            color="#2ecc71",
            lw=1.1,
            alpha=0.45,
            label="MPC H=16 Predicted Horizon" if idx_d == 0 else None,
        )
    ax1.plot(traj_lqr_arr[:, 0], traj_lqr_arr[:, 1], "--", color="#e74c3c", lw=2.2, label="Clipped LQR (Blind -> Crashes!)")
    ax1.plot(traj_mpc_arr[:, 0], traj_mpc_arr[:, 1], "-o", ms=3, color="#2980b9", lw=2.6, label="Closed-Loop MPC Trajectory")
    ax1.scatter(*x_start[:2], color="#2c3e50", s=65, zorder=5, label="Start (with +vx=0.45 m/s)")
    ax1.scatter(*x_goal[:2], color="#27ae60", marker="*", s=160, zorder=6, label="Goal")
    ax1.set_aspect("equal")
    ax1.set_xlim(-0.78, 0.78)
    ax1.set_ylim(-0.42, 0.52)
    ax1.set_title("Receding-Horizon MPC (with H=16 Dreams) vs Blind LQR", fontsize=10.8)
    ax1.set_xlabel("X Position (m)")
    ax1.set_ylabel("Y Position (m)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=7.8)

    ax2 = fig.add_subplot(1, 2, 2)
    t_u = np.arange(len(u_mpc_arr)) * dt
    ax2.step(t_u, u_mpc_arr[:, 0], where="post", color="#2980b9", lw=2.1, label="MPC Force u_x (N)")
    ax2.step(t_u, u_mpc_arr[:, 1], where="post", color="#8e44ad", lw=2.1, label="MPC Force u_y (Lateral Evade + Wind Comp)")
    ax2.axhline(u_max, color="#c0392b", ls="--", lw=1.4, label=f"Actuator Saturation (±{u_max} N)")
    ax2.axhline(-u_max, color="#c0392b", ls="--", lw=1.4)
    ax2.set_ylim(-4.3, 4.3)
    ax2.set_title("MPC Optimal Control Sequence Under Hard Box Constraints", fontsize=10.8)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Control Force (N)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout()
    print("\n[3] 保存 LQR vs 滚动时域避障 MPC 轨迹与受限控制力图:")
    save_fig(fig, phase=6, filename="07_lqr_dare_and_receding_horizon_mpc.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 在上面的 MPC 实验中，环境存在内部模型完全不知道的 `-0.35 N` 恒定侧风，为什么没有积分器的 MPC 依然没有被吹跑？")
    print("A1: 因为「每拍测量真实状态重置 `x_0 = x_curr` + 只执行第 1 步」本身就构成了强状态反馈闭环！即便内部预测轨迹微微低估了")
    print("    侧风下坠，50ms 后下一拍测量立刻发现偏下并自动加大 `u_y` 推力——这正是滚动时域抗模型失配的精髓。")
    print("\nQ2: 对比本章的 MPC 与 Phase 11 即将登场的 `TD-MPC2` 具身世界模型规划器，二者核心公式有什么异同？")
    print("A2: 滚动前瞻优化架构完全相同！区别仅在于：本章 MPC 使用手工推导的物理方程 `x_{t+1} = f(x_t, u_t)`，只能处理低维已知状态；")
    print("    而 `TD-MPC2` 用神经网络从图像/高维观测自监督学出紧凑潜空间世界模型 `z_{t+1} = d_θ(z_t, a_t)` 与终端价值函数 `Q_θ(z_H, a_H)`！")


if __name__ == "__main__":
    main()
