"""
02-rotations-so3.py
===================
Phase 1 - 第 2 讲：SO(3) 旋转矩阵、主动/被动变换与欧拉角万向节死锁实验

学习目标：
    1. 验证特殊正交群 SO(3) 的两大约束（R^T R = I 且 det(R) = +1），识别反射矩阵陷阱
    2. 复现长序列旋转矩阵连乘导致的浮点漂移（刚体剪切变形），并用 SVD 正交化投影修复
    3. 彻底厘清“主动旋转 (Alibi)”与“被动坐标变换 (Alias)”的物理含义与公式对应关系
    4. 数值计算欧拉角速率到角速度映射雅可比矩阵 J(RPY)，验证 pitch = 90° 万向节死锁时
       最小奇异值退化为 0、矩阵秩从 3 降为 2，并可视化轴重合与角度跳变现象

运行方式（仓库根目录）：
    ./venv/bin/python src/phase-1-spatial-math/02-rotations-so3.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.transforms import (
    euler_to_matrix,
    is_rotation_matrix,
    make_se3,
    matrix_to_euler,
    orthonormalize,
    rot_x,
    rot_y,
    rot_z,
    vee,
)
from src.utils.viz_3d import (
    AXIS_COLORS,
    draw_frame,
    new_3d_axes,
    save_fig,
    set_axes_equal,
)
import matplotlib.pyplot as plt


# ============================================================================
# 第二部分辅助函数：从零实现 SVD 修复、RPY 转换与万向节雅可比计算
# ============================================================================


def svd_orthonormalize_scratch(M: np.ndarray) -> np.ndarray:
    """
    从零实现 SVD 最近正交投影：求解 argmin_{R in SO(3)} ||M - R||_F
    注意：若 det(U @ Vt) < 0（落入反射阵分支），需翻转最小奇异值对应列符号以保证 det = +1。
    """
    U, _, Vt = np.linalg.svd(M)
    R_proj = U @ Vt
    if np.linalg.det(R_proj) < 0.0:
        U[:, -1] *= -1.0
        R_proj = U @ Vt
    return R_proj


def euler_rpy_to_matrix_scratch(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """从零实现 'xyz' 外旋 (Roll-Pitch-Yaw) -> 旋转矩阵：R = Rz(yaw) @ Ry(pitch) @ Rx(roll)"""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def numerical_euler_rate_jacobian(rpy: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """
    用中心差分数值计算欧拉角速率 Θ_dot = [roll_dot, pitch_dot, yaw_dot]^T
    到世界系角速度 ω_world 的映射雅可比矩阵 J(rpy) ∈ R^{3x3}：
        [ω]x = dR/dt @ R^T  ==>  J[:, i] = vee( (∂R/∂Θ_i) @ R^T )
    """
    rpy = np.asarray(rpy, dtype=float)
    R0 = euler_rpy_to_matrix_scratch(*rpy)
    J = np.zeros((3, 3), dtype=float)
    for i in range(3):
        delta = np.zeros(3, dtype=float)
        delta[i] = eps
        R_plus = euler_rpy_to_matrix_scratch(*(rpy + delta))
        R_minus = euler_rpy_to_matrix_scratch(*(rpy - delta))
        dR_dtheta_i = (R_plus - R_minus) / (2.0 * eps)
        # 反对称化消除高阶截断残差，提取角速度列向量
        omega_skew = 0.5 * (dR_dtheta_i @ R0.T - (dR_dtheta_i @ R0.T).T)
        J[:, i] = vee(omega_skew)
    return J


def analytical_euler_rate_jacobian(rpy: np.ndarray) -> np.ndarray:
    """
    解析雅可比矩阵 J(roll, pitch, yaw)，满足 ω_world = J @ [roll_dot, pitch_dot, yaw_dot]^T：
        R = Rz(yaw) Ry(pitch) Rx(roll)
        - 第 1 列（roll 轴在世界系方向）：Rz(yaw) @ Ry(pitch) @ [1, 0, 0]^T
        - 第 2 列（pitch 轴在世界系方向）：Rz(yaw) @ [0, 1, 0]^T
        - 第 3 列（yaw 轴在世界系方向）：[0, 0, 1]^T
    当 pitch = ±90° 时，cos(pitch) = 0，第 1 列变为 [0, 0, ∓1]^T，与第 3 列完全共线！
    """
    _, pitch, yaw = rpy
    e_roll = rot_z(yaw) @ rot_y(pitch) @ np.array([1.0, 0.0, 0.0])
    e_pitch = rot_z(yaw) @ np.array([0.0, 1.0, 0.0])
    e_yaw = np.array([0.0, 0.0, 1.0])
    return np.column_stack([e_roll, e_pitch, e_yaw])


# ============================================================================
# 主流程：四段式教学演示
# ============================================================================


def main() -> None:
    print("=" * 72)
    print("Phase 1 - 02：SO(3) 旋转性质、主动/被动变换与万向节死锁")
    print("=" * 72)

    # ------------------------------------------------------------------------
    # ① 概念引入
    # ------------------------------------------------------------------------
    print("\n【一、概念引入】")
    print("  旋转矩阵用 9 个实数编码 3 个自由度，受 6 个正交约束 (R^T R = I) 与手性约束 (det R = +1) 限制。")
    print("  工程中必须警惕两大隐患：长时积分导致的离开 SO(3) 数值漂移，以及欧拉角在 pitch=±90° 处的万向节死锁。")

    # ------------------------------------------------------------------------
    # ② 从零实现与数值断言验证
    # ------------------------------------------------------------------------
    print("\n【二、从零实现与数值断言验证】")

    # 2.1 SO(3) 约束与反射矩阵辨析
    rpy_demo = np.radians([25.0, -35.0, 60.0])
    R_demo = euler_rpy_to_matrix_scratch(*rpy_demo)
    assert np.allclose(R_demo, euler_to_matrix(rpy_demo), atol=1e-12)
    assert is_rotation_matrix(R_demo, tol=1e-12)
    assert np.allclose(np.linalg.inv(R_demo), R_demo.T, atol=1e-12), "SO(3) 逆必等于转置"

    # 保长性与保角性验证
    v1, v2 = np.array([0.4, -0.7, 1.2]), np.array([-0.5, 0.3, 0.8])
    assert np.isclose(np.linalg.norm(R_demo @ v1), np.linalg.norm(v1), atol=1e-12)
    assert np.isclose(np.dot(R_demo @ v1, R_demo @ v2), np.dot(v1, v2), atol=1e-12)

    # 镜像反射阵：满足 R^T R = I，但 det(R) = -1，不属于刚体旋转！
    R_reflect = np.diag([1.0, 1.0, -1.0])
    assert np.allclose(R_reflect.T @ R_reflect, np.eye(3))
    assert np.isclose(np.linalg.det(R_reflect), -1.0)
    assert not is_rotation_matrix(R_reflect), "镜像反射阵绝不能通过 SO(3) 校验！"
    print("  1) SO(3) 保长保角性、R^-1 = R^T 及镜像反射阵拦截验证通过")

    # 2.2 多次连乘浮点/低精度积分漂移与 SVD 正交化修复
    rng = np.random.default_rng(42)
    num_steps = 1500
    R_unfixed = np.eye(3)
    R_periodic_fix = np.eye(3)
    drift_history = []
    fixed_history = []

    # 模拟真实嵌入式/一阶欧拉姿态积分 R_{k+1} = (I + [ω dt]x) R_k（一阶近似每步引入 O(dt^2) 非正交漂移）
    dt = 0.015
    for step in range(num_steps):
        omega = rng.normal(0.0, 1.2, size=3)
        # 一阶前向欧拉步进矩阵 I + [ω * dt]x 不严格在 SO(3) 上，模拟数值漂移累积
        dR_approx = np.eye(3) + np.array(
            [
                [0.0, -omega[2] * dt, omega[1] * dt],
                [omega[2] * dt, 0.0, -omega[0] * dt],
                [-omega[1] * dt, omega[0] * dt, 0.0],
            ]
        )
        R_unfixed = dR_approx @ R_unfixed
        R_periodic_fix = dR_approx @ R_periodic_fix
        if (step + 1) % 20 == 0:
            R_periodic_fix = svd_orthonormalize_scratch(R_periodic_fix)

        drift_history.append(np.linalg.norm(R_unfixed.T @ R_unfixed - np.eye(3), ord="fro"))
        fixed_history.append(np.linalg.norm(R_periodic_fix.T @ R_periodic_fix - np.eye(3), ord="fro"))

    R_repaired_once = svd_orthonormalize_scratch(R_unfixed)
    assert not is_rotation_matrix(R_unfixed, tol=1e-3), "未修复的一阶积分矩阵应当已明显偏离 SO(3)"
    assert is_rotation_matrix(R_repaired_once, tol=1e-12), "SVD 正交化后必须严格回归 SO(3)"
    assert np.allclose(R_repaired_once, orthonormalize(R_unfixed), atol=1e-12)
    print(
        f"  2) 姿态积分漂移实验 ({num_steps} 步): "
        f"未修复 ||R^T R - I||_F = {drift_history[-1]:.4f} (det={np.linalg.det(R_unfixed):.4f}) -> "
        f"SVD 修复后残差 = {np.linalg.norm(R_repaired_once.T @ R_repaired_once - np.eye(3)):.2e}"
    )

    # 2.3 主动旋转 (Active) vs 被动坐标变换 (Passive) 对比验证
    theta_90 = np.pi / 2.0
    R_z90 = rot_z(theta_90)
    p_orig = np.array([1.0, 0.0, 0.2])

    # 解释 A（主动旋转）：坐标系 {W} 不动，把物理点 p_orig 绕 Z 轴逆时针转 +90°
    p_active_rotated = R_z90 @ p_orig  # -> [0.0, 1.0, 0.2]

    # 解释 B（被动变换）：物理点 P 不动（仍在世界系 [1.0, 0.0, 0.2]），把观测坐标系 {B} 绕 Z 轴转 +90°
    # 即 W_R_B = R_z90，求不动点 P 在新系 {B} 中的坐标 B_p = (W_R_B)^T @ W_p
    p_passive_in_B = R_z90.T @ p_orig  # -> [0.0, -1.0, 0.2]

    # 反过来，若某点固定在子系 {B} 的 +X 轴 [1, 0, 0.2]，转回世界系正是 W_R_B @ B_q = [0, 1, 0.2]
    assert np.allclose(p_active_rotated, [0.0, 1.0, 0.2], atol=1e-12)
    assert np.allclose(p_passive_in_B, [0.0, -1.0, 0.2], atol=1e-12)
    print(
        f"  3) 主动 vs 被动对比 (绕 Z 转 +90°, 原点 p={p_orig}): "
        f"主动转点 p'={np.round(p_active_rotated, 2)}, 被动换系 B_p={np.round(p_passive_in_B, 2)}"
    )

    # 2.4 欧拉角万向节死锁 (Gimbal Lock) 雅可比奇异性严格验证
    rpy_normal = np.radians([20.0, 30.0, 40.0])
    rpy_gimbal = np.array([np.radians(20.0), np.pi / 2.0, np.radians(40.0)])  # pitch = +90°

    J_num_normal = numerical_euler_rate_jacobian(rpy_normal)
    J_ana_normal = analytical_euler_rate_jacobian(rpy_normal)
    J_num_gimbal = numerical_euler_rate_jacobian(rpy_gimbal)
    J_ana_gimbal = analytical_euler_rate_jacobian(rpy_gimbal)

    assert np.allclose(J_num_normal, J_ana_normal, atol=1e-7), "正常姿态下数值与解析雅可比必须一致"
    assert np.allclose(J_num_gimbal, J_ana_gimbal, atol=1e-7), "死锁姿态下数值与解析雅可比必须一致"

    sv_normal = np.linalg.svd(J_num_normal, compute_uv=False)
    sv_gimbal = np.linalg.svd(J_num_gimbal, compute_uv=False)
    rank_normal = int(np.linalg.matrix_rank(J_num_normal, tol=1e-6))
    rank_gimbal = int(np.linalg.matrix_rank(J_num_gimbal, tol=1e-6))

    assert rank_normal == 3, f"非奇异姿态雅可比秩应为 3，实际为 {rank_normal}"
    assert rank_gimbal == 2, f"pitch=90° 万向节死锁时雅可比秩必须退化为 2，实际为 {rank_gimbal}"
    assert sv_gimbal[-1] < 1e-10, "死锁处最小奇异值必须退化为 0"

    # 验证死锁处无穷多解：只要 (roll - yaw) 相等，不同欧拉角对应完全相同的旋转矩阵！
    R_lock_1 = euler_to_matrix([0.2, np.pi / 2.0, 0.5])  # roll - yaw = -0.3
    R_lock_2 = euler_to_matrix([1.1, np.pi / 2.0, 1.4])  # roll - yaw = -0.3
    assert np.allclose(R_lock_1, R_lock_2, atol=1e-12), "pitch=90° 时相同 roll-yaw 必产生同一旋转矩阵"

    print("  4) 万向节死锁雅可比验证通过：")
    print(f"     • pitch = 30° : 奇异值 σ = {np.round(sv_normal, 4)}, rank(J) = {rank_normal}, det(J) = {np.linalg.det(J_num_normal):.4f}")
    print(f"     • pitch = 90° : 奇异值 σ = {np.round(sv_gimbal, 6)}, rank(J) = {rank_gimbal}, det(J) = {np.linalg.det(J_num_gimbal):.2e} (自由度丢失！)")

    # ------------------------------------------------------------------------
    # ③ 无头可视化保存至 outputs/phase-1/
    # ------------------------------------------------------------------------
    print("\n【三、生成可视化对比图表】")

    # 图 1：SO(3) 积分漂移修复 + 主动/被动变换几何对比
    fig1 = plt.figure(figsize=(13.5, 5.6))

    ax1 = fig1.add_subplot(121)
    steps_x = np.arange(1, num_steps + 1)
    ax1.semilogy(steps_x, drift_history, color="#e74c3c", lw=2.0, label="Unfixed Integration Drift ||R^T R - I||_F")
    ax1.semilogy(
        steps_x,
        np.maximum(fixed_history, 1e-16),
        color="#27ae60",
        lw=1.8,
        alpha=0.9,
        label="Periodic SVD Orthonormalization (Every 20 Steps)",
    )
    ax1.set_title("SO(3) Numerical Drift vs SVD Projection Repair", fontsize=11)
    ax1.set_xlabel("Integration Step")
    ax1.set_ylabel("Orthogonality Error ||R^T R - I||_F (log scale)")
    ax1.grid(True, which="both", ls="--", alpha=0.35)
    ax1.legend(loc="center right", fontsize=8.5)

    ax2 = fig1.add_subplot(122, projection="3d")
    draw_frame(ax2, np.eye(4), label="{W} Fixed", length=0.45, lw=2.4)
    draw_frame(ax2, make_se3(R_z90, [0, 0, 0]), label="{B} Rotated +90 deg", length=0.35, lw=1.8, alpha=0.55)
    ax2.scatter(*p_orig, color="#2c3e50", s=65, label="Original Point p=[1, 0, 0.2]")
    ax2.scatter(*p_active_rotated, color="#e74c3c", s=65, marker="^", label="Active: R @ p = [0, 1, 0.2]")
    # 画出主动旋转圆弧轨迹
    arc_t = np.linspace(0.0, theta_90, 40)
    arc_pts = np.column_stack([np.cos(arc_t), np.sin(arc_t), np.full_like(arc_t, p_orig[2])])
    ax2.plot(arc_pts[:, 0], arc_pts[:, 1], arc_pts[:, 2], color="#e74c3c", lw=1.8, ls="--", label="Active Rotation Path")
    ax2.text(
        0.55,
        -0.55,
        0.35,
        "Passive coords in {B}:\nB_p = R^T @ p = [0, -1, 0.2]",
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef9e7", edgecolor="#f39c12"),
    )
    ax2.set_title("Active Point Rotation vs Passive Frame Transform", fontsize=11)
    ax2.set_xlabel("X")
    ax2.set_ylabel("Y")
    ax2.set_zlabel("Z")
    ax2.legend(loc="upper left", fontsize=7.8)
    set_axes_equal(ax2, np.array([[-0.5, -0.5, 0.0], [1.1, 1.1, 0.6]]), margin=0.1)
    ax2.view_init(elev=28, azim=-45)

    fig1.suptitle("Phase 1 - 02a: SO(3) Drift Repair & Active vs Passive Interpretations", fontsize=13, fontweight="bold")
    save_fig(fig1, 1, "02_so3_drift_and_active_passive.png")

    # 图 2：万向节死锁雅可比奇异值退化、欧拉角剧烈跳变与三维旋转轴重合
    fig2 = plt.figure(figsize=(15.5, 5.2))

    # 子图 2a：pitch 从 -90° 扫到 +90° 时雅可比矩阵的 3 个奇异值变化
    pitches_deg = np.linspace(-90.0, 90.0, 361)
    sv_curves = np.array(
        [
            np.linalg.svd(numerical_euler_rate_jacobian([0.3, np.radians(p), 0.5]), compute_uv=False)
            for p in pitches_deg
        ]
    )
    ax_sv = fig2.add_subplot(131)
    ax_sv.plot(pitches_deg, sv_curves[:, 0], lw=2.0, color="#2980b9", label="Singular Value sigma_1")
    ax_sv.plot(pitches_deg, sv_curves[:, 1], lw=2.0, color="#27ae60", ls="--", label="Singular Value sigma_2 (= 1)")
    ax_sv.plot(pitches_deg, sv_curves[:, 2], lw=2.4, color="#e74c3c", label="Min Singular Value sigma_3")
    ax_sv.axvline(90.0, color="#c0392b", ls=":", lw=1.4)
    ax_sv.axvline(-90.0, color="#c0392b", ls=":", lw=1.4)
    ax_sv.scatter([-90.0, 90.0], [0.0, 0.0], color="#c0392b", s=55, zorder=5, label="Gimbal Lock (rank = 2)")
    ax_sv.set_title("Jacobian Singular Values vs Pitch Angle", fontsize=10.5)
    ax_sv.set_xlabel("Pitch Angle (deg)")
    ax_sv.set_ylabel("Singular Value of J(RPY)")
    ax_sv.set_xlim(-95, 95)
    ax_sv.grid(True, ls="--", alpha=0.35)
    ax_sv.legend(loc="center", fontsize=8)

    # 子图 2b：一条平滑刚体旋转轨迹掠过 pitch ≈ 90° 附近时，反解出的 Roll 与 Yaw 瞬间剧烈跳变 180°
    s_param = np.linspace(-0.25, 0.25, 200)
    recovered_rpy_deg = []
    for s in s_param:
        # 构造一条平滑穿过 pitch ≈ 89.6° 奇异邻域的连续刚体旋转序列
        R_smooth = rot_x(s) @ rot_y(np.radians(89.6)) @ rot_z(0.2)
        recovered_rpy_deg.append(np.degrees(matrix_to_euler(R_smooth)))
    recovered_rpy_deg = np.array(recovered_rpy_deg)

    ax_jmp = fig2.add_subplot(132)
    ax_jmp.plot(s_param, recovered_rpy_deg[:, 0], color=AXIS_COLORS[0], lw=2.0, label="Roll (deg) - Violent Jump!")
    ax_jmp.plot(s_param, recovered_rpy_deg[:, 1], color=AXIS_COLORS[1], lw=2.0, label="Pitch (deg) near 90 deg")
    ax_jmp.plot(s_param, recovered_rpy_deg[:, 2], color=AXIS_COLORS[2], lw=2.0, label="Yaw (deg) - Violent Jump!")
    ax_jmp.set_title("Smooth SO(3) Motion Near Pitch=90 deg", fontsize=10.5)
    ax_jmp.set_xlabel("Smooth Trajectory Parameter s (rad)")
    ax_jmp.set_ylabel("Recovered Euler Angles (deg)")
    ax_jmp.grid(True, ls="--", alpha=0.35)
    ax_jmp.legend(loc="lower left", fontsize=8)

    # 子图 2c：三维可视化万向节三根瞬时旋转轴在 pitch=90° 时共线坍缩到 2D 平面
    ax_3d = fig2.add_subplot(133, projection="3d")
    J_gimbal = analytical_euler_rate_jacobian([0.0, np.pi / 2.0, np.radians(35.0)])
    origin = np.zeros(3)
    ax_3d.quiver(
        *origin,
        *J_gimbal[:, 0],
        color=AXIS_COLORS[0],
        lw=3.0,
        arrow_length_ratio=0.18,
        label="Col 1: Roll Axis [0, 0, -1]",
    )
    ax_3d.quiver(
        *origin,
        *J_gimbal[:, 1],
        color=AXIS_COLORS[1],
        lw=3.0,
        arrow_length_ratio=0.18,
        label="Col 2: Pitch Axis",
    )
    ax_3d.quiver(
        *origin,
        *J_gimbal[:, 2],
        color=AXIS_COLORS[2],
        lw=3.0,
        arrow_length_ratio=0.18,
        label="Col 3: Yaw Axis [0, 0, +1]",
    )
    # 画出丢失的自由度方向（与 pitch 轴及 Z 轴均正交的水平轴无法产生瞬时角速度！）
    lost_dir = np.cross(J_gimbal[:, 1], J_gimbal[:, 2])
    ax_3d.quiver(
        *origin,
        *lost_dir,
        color="#7f8c8d",
        lw=2.0,
        ls="--",
        arrow_length_ratio=0.18,
        label="Unreachable omega Direction!",
    )
    ax_3d.set_title("Gimbal Lock (Pitch=90 deg): Roll || Yaw", fontsize=10.5)
    ax_3d.set_xlabel("X")
    ax_3d.set_ylabel("Y")
    ax_3d.set_zlabel("Z")
    ax_3d.legend(loc="upper left", fontsize=7.5)
    set_axes_equal(ax_3d, np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]), margin=0.15)
    ax_3d.view_init(elev=22, azim=-40)

    fig2.suptitle("Phase 1 - 02b: Gimbal Lock Jacobian Singularity (Rank 3 -> Rank 2)", fontsize=13, fontweight="bold")
    save_fig(fig2, 1, "02_gimbal_lock_jacobian.png")

    # ------------------------------------------------------------------------
    # ④ 练习与思考题（含详细参考答案）
    # ------------------------------------------------------------------------
    print("\n【四、练习与思考题（见源码末尾详细解答）】")
    print("  思考题 1：为什么 SVD 投影 R = U V^T 时必须额外检查 det(U V^T) < 0 并翻转 U 的最后一列？")
    print("  思考题 2：在万向节死锁 (pitch = +90°) 状态下，机械臂还能在三维空间中朝任意方向转动吗？死锁真正锁死的是什么？")
    print("  思考题 3：如果把欧拉角约定从 ZYX (RPY) 换成 ZYZ 欧拉角，万向节死锁会消失吗？")
    print("=" * 72)


# ============================================================================
# 练习与思考题参考答案
# ============================================================================
#
# 【思考题 1 参考答案】
#   标准 SVD 分解 M = U Σ V^T 只保证 U 和 V 是正交矩阵 O(3)（即 det(U) = ±1, det(V) = ±1），
#   因此 det(U V^T) 可能是 +1（纯旋转 SO(3)）也可能是 -1（含镜像反射）。
#   当输入矩阵受到较大噪声污染（或带有点云配准异常值）导致 det(M) < 0 时，直接取 U V^T 会得到一个
#   左手镜像反射矩阵，把机械臂夹爪“左右翻转”！将 U 的最后一列（对应最小奇异值 σ_3）乘以 -1，
#   可严格求得 SO(3) 流形上离 M 弗罗贝尼乌斯范数最近的正交旋转矩阵（Kabsch-Umeyama 算法核心步骤）。
#
# 【思考题 2 参考答案】
#   物理上的刚体本身当然仍然可以朝任意方向旋转（SO(3) 流形本身处处光滑无奇异），
#   死锁真正锁死的是 **欧拉角参数化映射 J(RPY)**：在 pitch = +90° 那一瞬间，改变 roll_dot 和改变 yaw_dot
#   都只能产生绕世界 Z 轴的角速度，无法产生绕“与 pitch 轴和 Z 轴同时垂直”方向的瞬时角速度（如图 2c 灰色虚线轴）。
#   若要朝该方向微调姿态，欧拉角必须先发生 ±90°~180° 的剧烈有限跳变，导致控制器速度指令爆炸。
#
# 【思考题 3 参考答案】
#   不会消失！拓扑学定理（Poincaré-Hopf / 球面毛球定理推论）决定了**任何使用 3 个标量参数的全局欧拉角表示**
#   必然存在奇异点：ZYX (RPY) 在第 2 个角 = ±90° 时死锁；而 ZYZ（对称欧拉角）则在第 2 个角 = 0° 或 180°
#   时第一次与第三次 Z 轴重合发生死锁。更换旋转顺序只是把奇异点“搬家”，无法消除奇异性。
# ============================================================================


if __name__ == "__main__":
    main()
