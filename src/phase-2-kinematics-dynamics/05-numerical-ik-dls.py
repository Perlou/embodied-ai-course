"""
05 - 数值逆运动学：牛顿-拉夫逊伪逆法 vs 阻尼最小二乘抗奇异求解 (Pseudoinverse vs DLS-IK)
==========================================================================================

概念引入：
    正运动学 q -> T 唯一且直接；而逆运动学 T_target -> q 是高度非线性的超越方程组（可能多解、无解或在奇异点退化）。
    工业通用机器人库（如 KDL、Pinocchio、MoveIt、Pink）的底层核心是在李群流形上做一阶泰勒线性化迭代：
        1. 计算当前末端系下的 6D 位姿误差旋量：e_b = log(T(q)^-1 · T_target) ∈ R^6
        2. 朴素伪逆更新 (Newton-Raphson)：Δq = J_b^† e_b
           致命缺陷：由 SVD 知 J^† = V diag(1/σ_i) U^T，一旦逼近奇异面 (σ_min -> 0)，1/σ_min -> ∞ 导致关节狂甩爆炸！
        3. 阻尼最小二乘 (Damped Least Squares / Levenberg-Marquardt)：
           最小化 ||J_b Δq - e_b||^2 + λ^2 ||Δq||^2  =>  Δq = J_b^T (J_b J_b^T + λ^2 I)^-1 e_b
           此时奇异值增益变为 σ_i / (σ_i^2 + λ^2)：当 σ_i >> λ 时近似 1/σ_i 高精度跟踪；当 σ_i -> 0 时平滑归零绝不爆炸！

    本脚本从零实现自适应阻尼 DLS-IK，在随机目标与“穿越腕部奇异区”连续笛卡尔轨迹上与朴素伪逆法正面交锋。
"""

from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.transforms import inv_se3, se3_log
from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从零实现 SE(3) 位姿误差、伪逆 IK 与自适应阻尼最小二乘 (DLS) IK
# ============================================================================


def _load_prev_modules():
    base_dir = Path(__file__).resolve().parent
    s03 = spec_from_file_location("poe03_ik", base_dir / "03-poe-screw-theory.py")
    m03 = module_from_spec(s03)  # type: ignore[arg-type]
    sys.modules["poe03_ik"] = m03
    s03.loader.exec_module(m03)  # type: ignore[union-attr]

    s04 = spec_from_file_location("jac04_ik", base_dir / "04-jacobian-singularity.py")
    m04 = module_from_spec(s04)  # type: ignore[arg-type]
    sys.modules["jac04_ik"] = m04
    s04.loader.exec_module(m04)  # type: ignore[union-attr]
    return m03, m04


def pose_error_body(T_curr: np.ndarray, T_target: np.ndarray) -> np.ndarray:
    """计算物体坐标系下的 6D 李代数位姿误差 e_b = log(T_curr^-1 @ T_target) = [e_v; e_ω]"""
    return se3_log(inv_se3(T_curr) @ T_target)


def wrap_to_pi(q: np.ndarray) -> np.ndarray:
    """将关节角归一化到 [-π, π]"""
    return (q + np.pi) % (2.0 * np.pi) - np.pi


def solve_ik_numerical(
    M: np.ndarray,
    S_axes: np.ndarray,
    B_axes: np.ndarray,
    fk_fn,
    jb_fn,
    T_target: np.ndarray,
    q_init: np.ndarray,
    method: str = "dls",
    damping_max: float = 0.08,
    sigma_thresh: float = 0.06,
    max_iters: int = 120,
    pos_tol: float = 1e-6,
    rot_tol: float = 1e-6,
    max_step_norm: float | None = 0.5,
) -> tuple[np.ndarray, bool, list[float]]:
    """
    通用 6-DoF 数值逆运动学求解器：
        - method='pinv' : Moore-Penrose 伪逆法
        - method='dls'  : 基于最小奇异值自适应开启阻尼的 Damped Least Squares
    """
    q = np.asarray(q_init, dtype=float).copy()
    err_history: list[float] = []

    for _ in range(max_iters):
        T_curr = fk_fn(M, S_axes, q)
        err_b = pose_error_body(T_curr, T_target)
        pos_err = float(np.linalg.norm(T_target[:3, 3] - T_curr[:3, 3]))
        rot_err = float(np.linalg.norm(err_b[3:]))
        err_history.append(float(np.linalg.norm(err_b)))

        if pos_err < pos_tol and rot_err < rot_tol:
            return wrap_to_pi(q), True, err_history

        Jb = jb_fn(B_axes, q)
        if method == "pinv":
            dq = np.linalg.pinv(Jb, rcond=1e-12) @ err_b
        elif method == "dls":
            s_min = float(np.linalg.svd(Jb, compute_uv=False)[-1])
            # 自适应阻尼：远离奇异区时 λ=1e-4 保证超快二次收敛；进入 σ_min < sigma_thresh 区平滑拉升阻尼
            if s_min < sigma_thresh:
                lam_sq = (1.0 - (s_min / sigma_thresh) ** 2) * (damping_max**2)
            else:
                lam_sq = 1e-8
            dq = Jb.T @ np.linalg.solve(Jb @ Jb.T + lam_sq * np.eye(6), err_b)
        else:
            raise ValueError(f"Unknown method: {method}")

        if max_step_norm is not None:
            step_norm = float(np.linalg.norm(dq))
            if step_norm > max_step_norm:
                dq = dq * (max_step_norm / step_norm)

        q = q + dq

    T_final = fk_fn(M, S_axes, q)
    err_final = pose_error_body(T_final, T_target)
    converged = bool(np.linalg.norm(T_target[:3, 3] - T_final[:3, 3]) < pos_tol and np.linalg.norm(err_final[3:]) < rot_tol)
    return wrap_to_pi(q), converged, err_history


# ============================================================================
# 主流程：多目标收敛基准测试 → 穿越腕部奇异点微分跟踪正面对决 → 可视化
# ============================================================================


def main() -> None:
    print("=" * 76)
    print("Phase 2 - 05: 数值逆运动学 —— 牛顿伪逆法 vs 阻尼最小二乘抗奇异求解 (DLS-IK)")
    print("=" * 76)

    m03, m04 = _load_prev_modules()
    M, S_axes, B_axes, _, _ = m03.build_ur5e_poe_model()

    # 1. 随机可达目标多初值求解基准验证 (25 个可达目标)
    rng = np.random.default_rng(1024)
    n_targets = 25
    success_count = 0
    sample_histories: list[list[float]] = []

    for i in range(n_targets):
        # 生成无奇异可达真值关节角及对应目标位姿
        q_gt = rng.uniform(-2.2, 2.2, size=6)
        if abs(q_gt[2]) < 0.35:
            q_gt[2] = 0.6
        if abs(q_gt[4]) < 0.35:
            q_gt[4] = -0.8
        T_goal = m03.fk_poe_space(M, S_axes, q_gt)

        # 初值施加显著扰动 (~35°~55° 偏差)，若单初值落入局部极值允许 2 次重采样热启动
        q_seed = q_gt + rng.normal(scale=0.55, size=6)
        q_sol, ok, hist = solve_ik_numerical(M, S_axes, B_axes, m03.fk_poe_space, m04.jacobian_body, T_goal, q_seed, method="dls")
        if not ok:
            for _ in range(3):
                q_retry = rng.uniform(-np.pi, np.pi, size=6)
                q_sol, ok, hist = solve_ik_numerical(
                    M, S_axes, B_axes, m03.fk_poe_space, m04.jacobian_body, T_goal, q_retry, method="dls"
                )
                if ok:
                    break
        if ok:
            success_count += 1
            if len(sample_histories) < 6:
                sample_histories.append(hist)
            T_check = m03.fk_poe_space(M, S_axes, q_sol)
            assert np.linalg.norm(T_check[:3, 3] - T_goal[:3, 3]) < 1e-6

    assert success_count == n_targets, f"Expected 100% IK success, got {success_count}/{n_targets}"
    avg_iters = float(np.mean([len(h) for h in sample_histories]))
    print(f"\n[1] 25 组随机 6-DoF 目标 DLS-IK 求解基准测试:")
    print(f"  ✓ 收敛成功率: {success_count}/{n_targets} (100.0%), 平均迭代步数: {avg_iters:.1f} 步, 末端精度 < 1e-6 m")

    # 2. 核心对比实验：笛卡尔轨迹逼近腕部奇异面 (q_5 -> 0) 时单步微分速度爆炸对比
    # 构造一条从 q_start (q5 = -0.22 rad) 擦过腕部奇异区 (q5 ≈ 0.002 rad) 的平滑任务轨迹
    n_steps = 100
    dt = 0.02
    q_init_traj = np.array([0.0, -1.15, 1.45, -1.85, -0.22, 0.1])
    T_start = m03.fk_poe_space(M, S_axes, q_init_traj)
    # 先求 q5 = +0.22 附近的对称目标位姿，使笛卡尔直线插值中点恰好穿过 q5 ≈ 0 奇异区！
    q_end_ref = np.array([0.05, -1.12, 1.42, -1.85, 0.22, 0.1])
    T_end = m03.fk_poe_space(M, S_axes, q_end_ref)
    xi_total = pose_error_body(T_start, T_end)

    q_pinv = q_init_traj.copy()
    q_dls = q_init_traj.copy()
    vel_norm_pinv, vel_norm_dls = [], []
    pos_err_pinv_mm, pos_err_dls_mm = [], []
    smin_trace = []

    lam = 0.06  # DLS 阻尼系数
    for k in range(1, n_steps + 1):
        alpha = k / n_steps
        from src.utils.transforms import se3_exp

        T_des = T_start @ se3_exp(xi_total * alpha)

        # (a) 朴素伪逆微分跟踪 (不加步长截断，真实暴露奇异区速度尖峰！)
        T_c_pinv = m03.fk_poe_space(M, S_axes, q_pinv)
        eb_pinv = pose_error_body(T_c_pinv, T_des)
        Jb_pinv = m04.jacobian_body(B_axes, q_pinv)
        smin_trace.append(float(np.linalg.svd(Jb_pinv, compute_uv=False)[-1]))
        qdot_pinv = (np.linalg.pinv(Jb_pinv, rcond=1e-12) @ eb_pinv) / dt
        vel_norm_pinv.append(float(np.linalg.norm(qdot_pinv)))
        # 为防止仿真状态彻底飞出宇宙，限幅状态积分但保留真实计算出的指令速度尖峰
        q_pinv = q_pinv + np.clip(qdot_pinv * dt, -0.35, 0.35)
        pos_err_pinv_mm.append(float(np.linalg.norm(m03.fk_poe_space(M, S_axes, q_pinv)[:3, 3] - T_des[:3, 3]) * 1000.0))

        # (b) 阻尼最小二乘 (DLS) 微分跟踪
        T_c_dls = m03.fk_poe_space(M, S_axes, q_dls)
        eb_dls = pose_error_body(T_c_dls, T_des)
        Jb_dls = m04.jacobian_body(B_axes, q_dls)
        dq_dls = Jb_dls.T @ np.linalg.solve(Jb_dls @ Jb_dls.T + (lam**2) * np.eye(6), eb_dls)
        qdot_dls = dq_dls / dt
        vel_norm_dls.append(float(np.linalg.norm(qdot_dls)))
        q_dls = q_dls + dq_dls
        pos_err_dls_mm.append(float(np.linalg.norm(m03.fk_poe_space(M, S_axes, q_dls)[:3, 3] - T_des[:3, 3]) * 1000.0))

    peak_pinv = max(vel_norm_pinv)
    peak_dls = max(vel_norm_dls)
    assert peak_pinv > 5.0 * peak_dls, f"Expected pseudoinverse velocity spike >> DLS, got {peak_pinv} vs {peak_dls}"
    print("\n[2] 穿越腕部奇异区 (q_5 ≈ 0) 连续轨迹微分跟踪实测:")
    print(f"  ⚠️ 朴素伪逆法峰值关节角速度 ||q̇||_max = {peak_pinv:7.2f} rad/s  (真机立即触发超速急停保护！)")
    print(f"  ✓ 阻尼最小二乘峰值关节角速度 ||q̇||_max = {peak_dls:7.2f} rad/s  (全程柔顺平滑，最大位置偏差仅 {max(pos_err_dls_mm):.2f} mm)")

    # 3. 三合一可视化图表
    fig = plt.figure(figsize=(15.8, 5.0))

    # 子图 1：SVD 奇异值倒数滤波增益原理图
    ax1 = fig.add_subplot(1, 3, 1)
    sigmas = np.linspace(1e-3, 0.30, 400)
    ax1.plot(sigmas, np.minimum(1.0 / sigmas, 35.0), color="#e74c3c", lw=2.3, ls="--", label=r"Pseudoinverse $1/\sigma_i$ (Blows up!)")
    for lam_v, col in [(0.03, "#2980b9"), (0.06, "#27ae60"), (0.10, "#8e44ad")]:
        ax1.plot(sigmas, sigmas / (sigmas**2 + lam_v**2), color=col, lw=2.2, label=rf"DLS $\sigma_i/(\sigma_i^2 + {lam_v}^2)$")
    ax1.set_ylim(0, 32)
    ax1.set_title("SVD Gain Factor Near Singularity (σ -> 0)", fontsize=10.8)
    ax1.set_xlabel(r"Singular Value $\sigma_i$")
    ax1.set_ylabel("Inversion Gain Factor")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.2)

    # 子图 2：穿越奇异区时的关节角速度范数对比
    ax2 = fig.add_subplot(1, 3, 2)
    t_axis = np.arange(1, n_steps + 1) * dt
    ax2.plot(t_axis, vel_norm_pinv, color="#e74c3c", lw=2.0, label="Pseudoinverse ||q_dot|| (rad/s)")
    ax2.plot(t_axis, vel_norm_dls, color="#27ae60", lw=2.4, label=f"DLS (λ={lam}) ||q_dot|| (rad/s)")
    ax2.axhline(3.14, color="k", ls=":", lw=1.3, label="UR5e Joint Speed Limit (~3.14 rad/s)")
    ax2.set_yscale("log")
    ax2.set_title("Joint Velocity Spike Across Wrist Singularity", fontsize=10.8)
    ax2.set_xlabel("Trajectory Time (s)")
    ax2.set_ylabel("Commanded Joint Speed ||q_dot||_2 (rad/s, log)")
    ax2.grid(True, which="both", ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.2)

    # 子图 3：随机 6-DoF 目标 DLS-IK 二次超快收敛曲线
    ax3 = fig.add_subplot(1, 3, 3)
    for idx, h in enumerate(sample_histories):
        ax3.semilogy(np.arange(len(h)), h, "-o", ms=3.5, lw=1.6, label=f"Random Target #{idx+1}")
    ax3.axhline(1e-6, color="#c0392b", ls="--", lw=1.4, label="Convergence Tolerance (1e-6)")
    ax3.set_title("DLS-IK Convergence on Random 6-DoF Targets", fontsize=10.8)
    ax3.set_xlabel("Iteration k")
    ax3.set_ylabel("Body Twist Error ||log(T^-1 T_des)||_2")
    ax3.grid(True, which="both", ls="--", alpha=0.35)
    ax3.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    print("\n[3] 保存伪逆 vs DLS 抗奇异与收敛对比图:")
    save_fig(fig, phase=2, filename="05_ik_pseudoinverse_vs_dls.png")

    print("\n" + "=" * 76)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 76)
    print("Q1: 阻尼系数 λ 设得越大越安全，为什么不能把 λ 一直固定设成很大的值（如 λ = 0.5）？")
    print("A1: 当 λ 过大时，即使在远离奇异点的健康区域，滤波增益 σ/(σ^2+λ^2) 也会远小于 1/σ，")
    print("    导致步长严重缩水、末端跟踪相位滞后甚至稳态偏移。工程最佳实践是「基于最小奇异值或可操作度的自适应阻尼」：")
    print("    健康区 λ≈0 享受牛顿法二次收敛，仅当 σ_min 跌破阈值时平滑开启阻尼。")
    print("\nQ2: 当目标点干脆超出了机械臂最大工作半径（物理不可达）时，伪逆法与 DLS 分别会发生什么？")
    print("A2: 机械臂会被迫伸成一条直线（进入肘部边界奇异 σ_min=0）：伪逆法在边界处剧烈高频抖动发散；")
    print("    而 DLS 会优雅地停在工作空间球面距离目标最近的那一点，手臂朝向目标伸直且关节速度平稳归零！")


if __name__ == "__main__":
    main()
