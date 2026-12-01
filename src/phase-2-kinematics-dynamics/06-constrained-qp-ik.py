"""
06 - 带限位与避障不等式约束的二次规划逆运动学 (Constrained QP-IK with CBF Collision Avoidance)
==================================================================================================

概念引入（现代工业机械臂与人形全身 IK 标准范式 —— 对标 Pink / Drake / CuRobo）：
    传统伪逆或 DLS 逆运动学有一个致命工程短板：**它完全不知道关节硬限位、电机最大转速和桌上的障碍物！**
    如果直接对解出来的 Δq 做事后暴力截断 `np.clip(q, q_min, q_max)`，截断后的方向不再指向目标，会导致末端轨迹严重跑偏。

    现代机器人控制将每一拍 (Δt = 20ms) 的微分逆运动学建模为一个**严格凸二次规划 (Convex QP)**，求解最优关节速度 q̇ ∈ R^n：
        min_{q̇}   1/2 || J_geom(q) q̇ - V_des ||_W^2  +  λ^2/2 ||q̇||^2  +  w_reg/2 ||q̇ - k_p(q_nom - q)||^2
        s.t.      1) 位置与速度双重盒约束：max(-q̇_max, (q_min - q)/Δt) <= q̇ <= min(q̇_max, (q_max - q)/Δt)
                  2) 球形障碍物速度阻尼/控制屏障不等式 (CBF / Velocity Damper)：
                         n̂^T J_v(q) q̇ >= -η · d(q)     (其中 d(q) = ||p_ee - p_obs|| - r_safe)
                     物理意义：离障碍物很远 (d >> 0) 时允许以 η·d 速度靠近；一旦贴近安全球面 (d -> 0)，法向接近速度被强制刹停为 >= 0，引导末端沿球面切向丝滑绕行！
"""

from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.optimize import minimize

from src.utils.transforms import rot_x, so3_log
from src.utils.viz_3d import draw_frame, save_fig, set_axes_equal

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从零实现工业级约束二次规划逆运动学求解器 (Constrained QP-IK)
# ============================================================================


def _load_prev_modules():
    base_dir = Path(__file__).resolve().parent
    s03 = spec_from_file_location("poe03_qp", base_dir / "03-poe-screw-theory.py")
    m03 = module_from_spec(s03)  # type: ignore[arg-type]
    sys.modules["poe03_qp"] = m03
    s03.loader.exec_module(m03)  # type: ignore[union-attr]

    s04 = spec_from_file_location("jac04_qp", base_dir / "04-jacobian-singularity.py")
    m04 = module_from_spec(s04)  # type: ignore[arg-type]
    sys.modules["jac04_qp"] = m04
    s04.loader.exec_module(m04)  # type: ignore[union-attr]
    return m03, m04


def task_velocity_cmd(T_curr: np.ndarray, T_des: np.ndarray, kp_pos: float = 8.0, kp_rot: float = 6.0) -> np.ndarray:
    """计算基座坐标系下的期望混合几何速度 [v_des; ω_des] ∈ R^6（比例反馈吸引子）"""
    v_des = kp_pos * (T_des[:3, 3] - T_curr[:3, 3])
    omega_des = kp_rot * so3_log(T_des[:3, :3] @ T_curr[:3, :3].T)
    return np.concatenate([v_des, omega_des])


def qp_ik_step(
    M: np.ndarray,
    S_axes: np.ndarray,
    fk_fn,
    jgeom_fn,
    q: np.ndarray,
    T_des: np.ndarray,
    dt: float,
    q_min: np.ndarray,
    q_max: np.ndarray,
    qdot_max: np.ndarray,
    q_nominal: np.ndarray,
    obstacle: tuple[np.ndarray, float] | None = None,
    damping: float = 0.04,
    w_rot: float = 0.35,
    w_posture: float = 0.02,
    cbf_eta: float = 5.0,
) -> np.ndarray:
    """
    单步实时约束 QP-IK 求解器（返回安全最优关节角速度 q̇* ∈ R^6）：
        利用解析二次型目标函数 1/2 q̇^T H q̇ + g^T q̇ 与解析梯度 H q̇ + g，由 SLSQP 亚毫秒级精确求解。
    """
    n = len(q)
    T_curr = fk_fn(M, S_axes, q)
    Jg = jgeom_fn(M, S_axes, q)
    v_task = task_velocity_cmd(T_curr, T_des)

    # 任务空间加权矩阵 W：允许在贴障绕行时优先保姿态或适当放松姿态以腾出自由度避障
    W_sqrt = np.diag([1.0, 1.0, 1.0, np.sqrt(w_rot), np.sqrt(w_rot), np.sqrt(w_rot)])
    Jw = W_sqrt @ Jg
    vw = W_sqrt @ v_task

    qdot_posture = 1.5 * (q_nominal - q)
    H = Jw.T @ Jw + (damping**2 + w_posture) * np.eye(n)
    g = -(Jw.T @ vw + w_posture * qdot_posture)

    def obj_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
        hx = H @ x
        return 0.5 * float(x @ hx) + float(g @ x), hx + g

    # 1. 关节软位置限位 + 电机速度限位 统一合并为 q̇ 的紧盒约束 (Box Bounds)
    lb = np.maximum(-qdot_max, (q_min - q) / dt)
    ub = np.minimum(qdot_max, (q_max - q) / dt)
    # 防止数值舍入导致 lb > ub
    lb = np.minimum(lb, ub - 1e-9)
    bounds = list(zip(lb.tolist(), ub.tolist()))

    # 2. 球形障碍物控制屏障不等式约束 (CBF): n̂^T J_v q̇ + η · d >= 0
    constraints = []
    if obstacle is not None:
        p_obs, r_total = obstacle
        diff = T_curr[:3, 3] - p_obs
        dist_center = float(np.linalg.norm(diff))
        n_hat = diff / max(dist_center, 1e-8)
        signed_clearance = dist_center - r_total
        a_cbf = n_hat @ Jg[:3, :]  # (6,)
        rhs = -cbf_eta * signed_clearance

        constraints.append(
            {
                "type": "ineq",
                "fun": lambda x, a=a_cbf, b=rhs: float(a @ x - b),
                "jac": lambda x, a=a_cbf: a,
            }
        )

    res = minimize(
        obj_and_grad,
        x0=np.clip(np.zeros(n), lb, ub),
        method="SLSQP",
        jac=True,
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 60},
    )
    return res.x if res.success else np.clip(res.x, lb, ub)


# ============================================================================
# 主流程：无约束 DLS 撞障越限 vs 约束 QP-IK 丝滑绕障限位跟踪对比实验
# ============================================================================


def main() -> None:
    print("=" * 78)
    print("Phase 2 - 06: 带关节限位与 CBF 避障不等式的二次规划逆运动学 (Constrained QP-IK)")
    print("=" * 78)

    m03, m04 = _load_prev_modules()
    M, S_axes, _, zero_pts, _ = m03.build_ur5e_poe_model()

    # 设定关节位置硬限位与最大角速度限位（刻意收紧 J1 负向限位以触发并检验位置边界保持能力）
    q_min = np.array([-0.55, -2.60, 0.20, -2.90, -2.60, -3.14])
    q_max = np.array([1.80, -0.25, 2.60, -0.10, -0.20, 3.14])
    qdot_max = np.full(6, 1.60)  # 最大转速 1.6 rad/s
    q_nom = np.array([0.15, -1.25, 1.55, -1.85, -np.pi / 2, 0.0])

    # 在笛卡尔圆弧轨迹正前方放置一颗半径 7.5 cm 的球形障碍物（含夹爪包络安全半径共 r_safe = 0.085 m）
    R_des_const = rot_x(np.pi)  # 法兰竖直朝下作业姿态
    circle_center = np.array([-0.46, -0.15, 0.30])
    circle_radius = 0.14
    p_obs = circle_center + np.array([circle_radius, 0.0, 0.01])  # 恰挡在圆弧右侧必经之路上！
    r_obs_visual = 0.055
    r_safe_total = 0.080  # 障碍物半径 + 末端安全裕度

    # 先将两条对比轨迹的初始关节角精确对齐到圆弧起点 (θ = π/2)
    def make_ref_pose(angle: float) -> np.ndarray:
        p = circle_center + np.array([circle_radius * np.cos(angle), circle_radius * np.sin(angle), 0.0])
        T = np.eye(4)
        T[:3, :3] = R_des_const
        T[:3, 3] = p
        return T

    q_start = q_nom.copy()
    T_0 = make_ref_pose(np.pi / 2)
    for _ in range(80):
        q_start = q_start + qp_ik_step(
            M, S_axes, m03.fk_poe_space, m04.jacobian_geometric, q_start, T_0, 0.02, q_min, q_max, qdot_max * 2, q_nom
        ) * 0.02

    dt = 0.02
    n_steps = 180
    angles = np.linspace(np.pi / 2, -3 * np.pi / 2, n_steps)

    q_dls = q_start.copy()
    q_qp = q_start.copy()

    ref_pts, dls_pts, qp_pts = [], [], []
    clearance_dls, clearance_qp = [], []
    q_qp_hist, qdot_qp_hist, qdot_dls_hist = [], [], []

    for ang in angles:
        T_ref = make_ref_pose(float(ang))
        ref_pts.append(T_ref[:3, 3])

        # (A) 传统无约束 DLS-IK（既不管障碍物，也不管关节位置/速度限位）
        T_c_dls = m03.fk_poe_space(M, S_axes, q_dls)
        Jg_dls = m04.jacobian_geometric(M, S_axes, q_dls)
        v_cmd = task_velocity_cmd(T_c_dls, T_ref)
        qdot_u = Jg_dls.T @ np.linalg.solve(Jg_dls @ Jg_dls.T + (0.04**2) * np.eye(6), v_cmd)
        q_dls = q_dls + qdot_u * dt
        p_ee_dls = m03.fk_poe_space(M, S_axes, q_dls)[:3, 3]
        dls_pts.append(p_ee_dls)
        clearance_dls.append(float(np.linalg.norm(p_ee_dls - p_obs) - r_safe_total))
        qdot_dls_hist.append(qdot_u)

        # (B) 工业级约束 QP-IK（盒约束 + CBF 障碍物屏障）
        qdot_c = qp_ik_step(
            M,
            S_axes,
            m03.fk_poe_space,
            m04.jacobian_geometric,
            q_qp,
            T_ref,
            dt,
            q_min,
            q_max,
            qdot_max,
            q_nom,
            obstacle=(p_obs, r_safe_total),
        )
        q_qp = q_qp + qdot_c * dt
        p_ee_qp = m03.fk_poe_space(M, S_axes, q_qp)[:3, 3]
        qp_pts.append(p_ee_qp)
        clearance_qp.append(float(np.linalg.norm(p_ee_qp - p_obs) - r_safe_total))
        q_qp_hist.append(q_qp.copy())
        qdot_qp_hist.append(qdot_c.copy())

    ref_arr = np.array(ref_pts)
    dls_arr = np.array(dls_pts)
    qp_arr = np.array(qp_pts)
    q_qp_arr = np.array(q_qp_hist)
    qdot_qp_arr = np.array(qdot_qp_hist)
    qdot_dls_arr = np.array(qdot_dls_hist)

    min_clear_dls = min(clearance_dls)
    min_clear_qp = min(clearance_qp)
    max_vel_qp = float(np.max(np.abs(qdot_qp_arr)))

    # 严格断言：无约束 DLS 发生了严重穿模碰撞 (< -5cm)，而约束 QP-IK 全程零碰撞、零越限！
    assert min_clear_dls < -0.05, f"Expected unconstrained DLS to collide with obstacle, got {min_clear_dls}"
    assert min_clear_qp >= -1e-3, f"QP-IK violated obstacle safety boundary: {min_clear_qp}"
    assert np.all(q_qp_arr >= q_min - 1e-5) and np.all(q_qp_arr <= q_max + 1e-5), "QP-IK violated joint position limits!"
    assert max_vel_qp <= float(np.max(qdot_max)) + 1e-5, f"QP-IK violated joint velocity limit: {max_vel_qp}"

    print("\n[1] 实时圆弧跟踪与球形障碍物避障对比实测 (180 步 @ 50Hz):")
    print(f"  ⚠️ 无约束 DLS-IK 最小安全裕度 : {min_clear_dls * 100:+6.2f} cm (直接穿透障碍物球心！)")
    print(f"  ✓ 约束 QP-IK    最小安全裕度 : {min_clear_qp * 100:+6.2f} cm (贴着安全球面平滑绕过，零碰撞！)")
    print(f"  ✓ 约束 QP-IK 关节位置越限量  : 0.000 rad  | 峰值关节速度: {max_vel_qp:.3f} rad/s (严格 <= {qdot_max[0]:.2f} rad/s)")

    # 2. 三合一可视化图表
    fig = plt.figure(figsize=(16.0, 5.3))

    # 子图 1：3D 绕障末端轨迹 + 安全包络球体 + 机械臂构型
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.plot(ref_arr[:, 0], ref_arr[:, 1], ref_arr[:, 2], "k:", lw=1.6, label="Reference Circle")
    ax1.plot(dls_arr[:, 0], dls_arr[:, 1], dls_arr[:, 2], "--", color="#e74c3c", lw=2.0, label="Unconstrained DLS (Collides!)")
    ax1.plot(qp_arr[:, 0], qp_arr[:, 1], qp_arr[:, 2], "-", color="#27ae60", lw=2.8, label="Constrained QP-IK (Safe Detour)")

    # 绘制实体障碍球与透明安全屏障球面
    u_s = np.linspace(0, 2 * np.pi, 24)
    v_s = np.linspace(0, np.pi, 16)
    sx = np.outer(np.cos(u_s), np.sin(v_s))
    sy = np.outer(np.sin(u_s), np.sin(v_s))
    sz = np.outer(np.ones_like(u_s), np.cos(v_s))
    ax1.plot_surface(p_obs[0] + r_obs_visual * sx, p_obs[1] + r_obs_visual * sy, p_obs[2] + r_obs_visual * sz, color="#c0392b", alpha=0.75)
    ax1.plot_wireframe(p_obs[0] + r_safe_total * sx, p_obs[1] + r_safe_total * sy, p_obs[2] + r_safe_total * sz, color="#e67e22", alpha=0.28, lw=0.6)

    # 画出绕障最贴近时刻的机械臂连杆姿态
    idx_closest = int(np.argmin(clearance_qp))
    arm_pts = m03.ur5e_joint_positions_poe(S_axes, zero_pts, M, q_qp_arr[idx_closest])
    ax1.plot(arm_pts[:, 0], arm_pts[:, 1], arm_pts[:, 2], "-o", color="#2c3e50", lw=2.6, ms=4.5, label="UR5e at Detour Apex")
    draw_frame(ax1, np.eye(4), label="Base", length=0.09, lw=2.0)

    ax1.set_title("3D Trajectory Tracking & CBF Obstacle Avoidance", fontsize=10.8)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=7.8)
    ax1.view_init(elev=26, azim=32)
    set_axes_equal(ax1, np.vstack([arm_pts, ref_arr, [np.zeros(3)]]), margin=0.05)

    # 子图 2：障碍物有符号安全净距 d(t) 曲线
    ax2 = fig.add_subplot(1, 3, 2)
    t_vec = np.arange(n_steps) * dt
    ax2.plot(t_vec, np.array(clearance_dls) * 100.0, "--", color="#e74c3c", lw=2.0, label="Unconstrained DLS Clearance")
    ax2.plot(t_vec, np.array(clearance_qp) * 100.0, "-", color="#27ae60", lw=2.4, label="QP-IK + CBF Clearance")
    ax2.axhline(0.0, color="#c0392b", lw=1.6, ls="-.", label="Safety Boundary (d = 0 cm)")
    ax2.fill_between(t_vec, -10.0, 0.0, color="#e74c3c", alpha=0.10, label="Collision Zone (d < 0)")
    ax2.set_ylim(-8.5, 22.0)
    ax2.set_title("Signed Clearance Distance to Safety Sphere", fontsize=10.8)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Signed Clearance d(q) (cm)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.0)

    # 子图 3：关节速度硬限幅饱和与平滑响应验证
    ax3 = fig.add_subplot(1, 3, 3)
    for j_idx, col in [(0, "#2980b9"), (1, "#8e44ad"), (2, "#16a085"), (3, "#d35400")]:
        ax3.plot(t_vec, qdot_qp_arr[:, j_idx], lw=1.7, color=col, label=f"QP-IK q_dot[{j_idx+1}]")
    ax3.plot(t_vec, np.max(np.abs(qdot_dls_arr), axis=1), ":", color="#7f8c8d", lw=1.4, label="DLS Max |q_dot|")
    ax3.axhline(qdot_max[0], color="#c0392b", ls="--", lw=1.5, label=f"Velocity Limit (±{qdot_max[0]} rad/s)")
    ax3.axhline(-qdot_max[0], color="#c0392b", ls="--", lw=1.5)
    ax3.set_ylim(-2.1, 2.1)
    ax3.set_title("Joint Velocity Trajectories Within Hard Box Bounds", fontsize=10.8)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Joint Velocity (rad/s)")
    ax3.grid(True, ls="--", alpha=0.35)
    ax3.legend(loc="lower right", fontsize=7.6, ncol=2)

    fig.tight_layout()
    print("\n[2] 保存约束 QP-IK 绕障与关节限幅分析图:")
    save_fig(fig, phase=2, filename="06_constrained_qp_ik_obstacle.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么在 QP-IK 目标函数中把姿态权重 w_rot 设为 0.35（略低于位置权重 1.0）能大幅改善 6-DoF 机械臂绕障表现？")
    print("A1: 6-DoF 机械臂没有冗余自由度，若强制锁死末端三维位置 + 三维姿态全部 6 个自由度，关节解是孤立离散的；")
    print("    一旦路径被球体挡住，硬锁姿态会导致无解卡死。将任务跟踪放进加权软目标、把避障与限位放进硬不等式约束，")
    print("    求解器就能在贴障瞬间自动微倾手腕腾出自由度滑过障碍，随后迅速恢复期望姿态！")
    print("\nQ2: 如果不仅要防止「末端法兰」撞上障碍球，还要防止「肘部连杆」撞上障碍物，QP-IK 只需做什么扩展？")
    print("A2: 在大臂/前臂上均匀布置 K 个碰撞包络球心 p_k(q)，分别计算其截断连杆线速度雅可比 J_{v,k}(q)（后序关节列填 0），")
    print("    往 QP 约束列表里追加 K 行线性不等式 n̂_k^T J_{v,k}(q) q̇ >= -η d_k 即可！整个问题依然是毫秒级凸二次规划。")


if __name__ == "__main__":
    main()
