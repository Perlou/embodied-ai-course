"""
03-quaternions-slerp.py
=======================
Phase 1 - 第 3 讲：单位四元数 (wxyz)、双倍覆盖、顺序陷阱与 SLERP 插值

学习目标：
    1. 从零实现单位四元数核心运算（Hamilton 乘积、共轭求逆、向量旋转）并与 SciPy 交叉验证
    2. 验证 S^3 -> SO(3) 的“双倍覆盖 (Double Cover)”特性：q 与 -q 对应完全相同的物理姿态
    3. 复现工业界头号隐蔽 Bug：wxyz (MuJoCo) 与 xyzw (SciPy/ROS) 混用灾难及边界防呆检查
    4. 对比归一化线性插值 (NLERP/LERP) 与球面线性插值 (SLERP) 的轨迹及瞬时角速度均匀性，
       并通过实验展示 SLERP 最短路径符号翻转 (dot < 0) 的重要性

运行方式（仓库根目录）：
    ./venv/bin/python src/phase-1-spatial-math/03-quaternions-slerp.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.spatial.transform import Rotation as ScipyRot

from src.utils.transforms import (
    is_rotation_matrix,
    make_se3,
    matrix_to_quat,
    quat_conj,
    quat_from_axis_angle,
    quat_mul,
    quat_normalize,
    quat_rotate,
    quat_to_matrix,
    random_quat,
    rotation_angle_between,
    slerp,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)
from src.utils.viz_3d import (
    AXIS_COLORS,
    draw_frame,
    save_fig,
    set_axes_equal,
)
import matplotlib.pyplot as plt


# ============================================================================
# 第二部分辅助函数：从零实现四元数核心代数、防呆检查与 LERP / SLERP
# ============================================================================


def hamilton_mul_scratch(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """
    从零实现 Hamilton 四元数乘积 q1 ⊗ q2（统一约定 wxyz：标量 w 在前，向量 v=(x,y,z) 在后）：
        w = w1*w2 - v1 · v2
        v = w1*v2 + w2*v1 + v1 × v2
    """
    w1, v1 = float(q1[0]), np.asarray(q1[1:], dtype=float)
    w2, v2 = float(q2[0]), np.asarray(q2[1:], dtype=float)
    w = w1 * w2 - float(np.dot(v1, v2))
    v = w1 * v2 + w2 * v1 + np.cross(v1, v2)
    return np.concatenate([[w], v])


def quat_rotate_scratch(q_wxyz: np.ndarray, v: np.ndarray) -> np.ndarray:
    """用纯四元数三明治积旋转三维向量：v' = (q ⊗ [0, v] ⊗ q*)[1:]"""
    q = q_wxyz / np.linalg.norm(q_wxyz)
    q_inv = np.array([q[0], -q[1], -q[2], -q[3]])
    p_pure = np.concatenate([[0.0], v])
    return hamilton_mul_scratch(hamilton_mul_scratch(q, p_pure), q_inv)[1:]


def validate_wxyz_convention(identity_quat_from_external: np.ndarray) -> None:
    """
    工程边界防呆自检：用恒等无旋转姿态检查外部模块传入的是 wxyz 还是 xyzw。
    在 wxyz 约定下，零旋转必为 [±1, 0, 0, 0]；若收到 [0, 0, 0, ±1]，说明对方发来的是 xyzw！
    """
    q = np.asarray(identity_quat_from_external, dtype=float)
    if q.shape != (4,) or not np.isclose(np.linalg.norm(q), 1.0, atol=1e-4):
        raise ValueError(f"非法单位四元数（模长不为 1 或形状错误）: {q}")
    if np.allclose(np.abs(q), [0.0, 0.0, 0.0, 1.0], atol=1e-4):
        raise ValueError(
            f"检测到四元数字节序不匹配！收到恒等姿态 {q}，疑似 xyzw (ROS/SciPy) 格式被直接当成 wxyz 传入！"
        )
    if not np.allclose(np.abs(q), [1.0, 0.0, 0.0, 0.0], atol=1e-4):
        raise ValueError(f"恒等姿态自检失败，期望 [±1, 0, 0, 0]，实际收到 {q}")


def nlerp_scratch(q0: np.ndarray, q1: np.ndarray, t: float, shortest: bool = True) -> np.ndarray:
    """归一化线性插值 (NLERP / Normalized LERP)：沿弦线线性插值后投影回单位四维球面"""
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    if shortest and np.dot(q0, q1) < 0.0:
        q1 = -q1
    q_lin = (1.0 - t) * q0 + t * q1
    return q_lin / np.linalg.norm(q_lin)


def slerp_scratch(q0: np.ndarray, q1: np.ndarray, t: float, shortest: bool = True) -> np.ndarray:
    """从零实现球面线性插值 (SLERP)：沿 S^3 大圆测地线恒定角速度插值"""
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = float(np.dot(q0, q1))
    if shortest and dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return nlerp_scratch(q0, q1, t, shortest=False)
    omega = np.arccos(dot)
    sin_omega = np.sin(omega)
    w0 = np.sin((1.0 - t) * omega) / sin_omega
    w1 = np.sin(t * omega) / sin_omega
    return w0 * q0 + w1 * q1


def trajectory_angular_speeds(quats: np.ndarray, dt: float) -> np.ndarray:
    """计算离散四元数轨迹每一步的瞬时角速率 ||ω_k|| = Δθ_k / dt (rad/s)"""
    speeds = []
    for k in range(len(quats) - 1):
        R_k = quat_to_matrix(quats[k])
        R_next = quat_to_matrix(quats[k + 1])
        dtheta = rotation_angle_between(R_k, R_next)
        speeds.append(dtheta / dt)
    return np.array(speeds)


# ============================================================================
# 主流程：四段式教学演示
# ============================================================================


def main() -> None:
    print("=" * 72)
    print("Phase 1 - 03：单位四元数 (wxyz)、双倍覆盖与 SLERP 轨迹插值")
    print("=" * 72)

    # ------------------------------------------------------------------------
    # ① 概念引入
    # ------------------------------------------------------------------------
    print("\n【一、概念引入】")
    print("  四元数 q = (w, x, y, z) = (cos(θ/2), u*sin(θ/2)) 仅用 4 个数和 1 个单位模长约束，")
    print("  彻底消除了万向节死锁，成为 MuJoCo、Isaac Sim、ROS 2 等框架的运行时姿态事实标准。")
    print("  使用它的三大铁律：① 盯紧 wxyz/xyzw 顺序；② 理解 q 与 -q 等价；③ 轨迹插值必须检查最短路径。")

    # ------------------------------------------------------------------------
    # ② 从零实现与数值断言验证
    # ------------------------------------------------------------------------
    print("\n【二、从零实现与数值断言验证】")

    # 2.1 核心代数性质与 SciPy 交叉验证
    q_a = quat_from_axis_angle([1.0, 0.0, 0.0], np.radians(50.0))
    q_b = quat_from_axis_angle([0.0, 1.0, 1.0], np.radians(75.0))
    v_test = np.array([0.3, -0.6, 0.8])

    q_ab = hamilton_mul_scratch(q_a, q_b)
    q_ba = hamilton_mul_scratch(q_b, q_a)

    assert np.allclose(q_ab, quat_mul(q_a, q_b), atol=1e-12)
    assert np.isclose(np.linalg.norm(q_ab), 1.0, atol=1e-12), "单位四元数乘积仍为单位四元数"
    assert np.allclose(hamilton_mul_scratch(q_a, quat_conj(q_a)), [1.0, 0.0, 0.0, 0.0], atol=1e-12)
    assert not np.allclose(q_ab, q_ba), "三维旋转不可交换：q_a ⊗ q_b != q_b ⊗ q_a"
    assert np.allclose(quat_rotate_scratch(q_ab, v_test), quat_to_matrix(q_ab) @ v_test, atol=1e-12)
    assert np.allclose(quat_rotate_scratch(q_ab, v_test), quat_rotate(q_ab, v_test), atol=1e-12)
    assert np.allclose(quat_to_matrix(q_ab), quat_to_matrix(q_a) @ quat_to_matrix(q_b), atol=1e-12)

    # 与 SciPy Rotation 交叉验证（显式调用 wxyz_to_xyzw 转换字节序！）
    R_scipy = (ScipyRot.from_quat(wxyz_to_xyzw(q_a)) * ScipyRot.from_quat(wxyz_to_xyzw(q_b))).as_matrix()
    assert np.allclose(quat_to_matrix(q_ab), R_scipy, atol=1e-12)
    print("  1) Hamilton 乘积、共轭求逆、向量旋转及与 SciPy 交叉校验全部通过")

    # 2.2 双倍覆盖 (Double Cover) 验证：q 与 -q 表示同一个三维旋转
    rng = np.random.default_rng(7)
    for _ in range(30):
        q_rand = random_quat(rng)
        R_pos = quat_to_matrix(q_rand)
        R_neg = quat_to_matrix(-q_rand)
        assert np.allclose(R_pos, R_neg, atol=1e-12), "双倍覆盖：q 与 -q 必须生成完全相同的旋转矩阵！"
        assert np.allclose(quat_rotate_scratch(q_rand, v_test), quat_rotate_scratch(-q_rand, v_test), atol=1e-12)
        # Shepperd 逆映射回四元数，还原结果应与 +q 或 -q 一致
        q_back = matrix_to_quat(R_pos)
        assert min(np.linalg.norm(q_back - q_rand), np.linalg.norm(q_back + q_rand)) < 1e-11
    print("  2) 双倍覆盖验证通过：随机采样 30 组单位四元数，R(q) == R(-q) 恒成立")

    # 2.3 wxyz vs xyzw 混用灾难演示与防呆拦截
    # 场景：MuJoCo 仿真器输出夹爪姿态 q_mujoco_wxyz，不慎未转顺序直接传给期望 xyzw 的 SciPy/ROS 节点
    q_mujoco_wxyz = quat_from_axis_angle([0.0, 1.0, 0.0], np.radians(40.0))  # 绕 Y 轴温和前倾 40°
    R_correct = ScipyRot.from_quat(wxyz_to_xyzw(q_mujoco_wxyz)).as_matrix()
    R_buggy = ScipyRot.from_quat(q_mujoco_wxyz).as_matrix()  # 灾难：把 [w, x, y, z] 当成了 [x, y, z, w]！

    # 可怕之处：R_buggy 依然是一个完全合法的 SO(3) 旋转矩阵，运行时没有任何报错！
    assert is_rotation_matrix(R_buggy), "混用顺序后的矩阵依然合法，所以绝不会抛异常！"
    pose_err_deg = np.degrees(rotation_angle_between(R_correct, R_buggy))
    assert pose_err_deg > 120.0, "顺序混用导致超过 120° 的灾难性姿态偏差"

    # 更直观的恒等姿态灾难：wxyz 的 [1, 0, 0, 0] 被 xyzw 解析为 x=1, w=0 -> 绕 X 轴翻转 180°！
    R_id_bug = ScipyRot.from_quat([1.0, 0.0, 0.0, 0.0]).as_matrix()
    assert np.allclose(R_id_bug, np.diag([1.0, -1.0, -1.0]), atol=1e-12)

    # 验证防呆函数能成功放行 wxyz 恒等元并拦截 xyzw 恒等元
    validate_wxyz_convention(np.array([1.0, 0.0, 0.0, 0.0]))
    caught_endian_bug = False
    try:
        validate_wxyz_convention(np.array([0.0, 0.0, 0.0, 1.0]))
    except ValueError:
        caught_endian_bug = True
    assert caught_endian_bug, "防呆检查必须成功捕获 xyzw 恒等四元数！"
    assert np.allclose(xyzw_to_wxyz(wxyz_to_xyzw(q_mujoco_wxyz)), q_mujoco_wxyz)
    print(
        f"  3) wxyz/xyzw 混用灾难复现：本应前倾 40° 的夹爪产生 {pose_err_deg:.1f}° 姿态错乱且零报错；"
        f"边界防呆自检已成功拦截！"
    )

    # 2.4 NLERP vs SLERP 角速度均匀性对比
    q_start = np.array([1.0, 0.0, 0.0, 0.0])
    delta_deg = 160.0
    q_goal = quat_from_axis_angle([0.2, 0.3, 0.9], np.radians(delta_deg))

    num_pts = 101
    t_grid = np.linspace(0.0, 1.0, num_pts)
    dt = t_grid[1] - t_grid[0]

    traj_nlerp = np.array([nlerp_scratch(q_start, q_goal, t) for t in t_grid])
    traj_slerp = np.array([slerp_scratch(q_start, q_goal, t) for t in t_grid])
    traj_slerp_util = np.array([slerp(q_start, q_goal, t) for t in t_grid])
    assert np.allclose(traj_slerp, traj_slerp_util, atol=1e-12)

    speeds_nlerp = trajectory_angular_speeds(traj_nlerp, dt)
    speeds_slerp = trajectory_angular_speeds(traj_slerp, dt)

    # 断言：SLERP 角速率严格恒定等于总转角（弧度），而 NLERP 中段速度显著高于两端
    # 理论值：最短路径下 S^3 夹角 Ω = Δθ/2，NLERP 中心与两端角速度之比为 1 / cos^2(Ω/2) = 1 / cos^2(Δθ/4)
    assert np.allclose(speeds_slerp, np.radians(delta_deg), atol=1e-9), "SLERP 角速率必须恒定！"
    nlerp_speed_ratio = speeds_nlerp.max() / speeds_nlerp.min()
    expected_ratio = 1.0 / (np.cos(np.radians(delta_deg / 4.0)) ** 2)  # 160° 时约为 1.704 (+70.4% 速度波动)
    assert nlerp_speed_ratio > 1.65 and np.isclose(nlerp_speed_ratio, expected_ratio, rtol=2e-2)
    print(
        f"  4) NLERP vs SLERP (总转角 {delta_deg:.0f}°): "
        f"SLERP 角速度恒为 {speeds_slerp[0]:.3f} rad/s (极差 {np.ptp(speeds_slerp):.1e})；"
        f"NLERP 角速度范围 [{speeds_nlerp.min():.2f}, {speeds_nlerp.max():.2f}] rad/s (中间快两头慢！)"
    )

    # 2.5 最短路径符号翻转实验 (q0 · q1 < 0)
    q0_sp = np.array([1.0, 0.0, 0.0, 0.0])
    # 目标姿态仅绕 Z 轴转 +60°，但传感器/优化器返回了等价的负号分支 -q1 (此时 q0 · q1 = -cos(30°) < 0)
    q1_pos60 = quat_from_axis_angle([0.0, 0.0, 1.0], np.radians(60.0))
    q1_neg_branch = -q1_pos60
    assert np.allclose(quat_to_matrix(q1_pos60), quat_to_matrix(q1_neg_branch), atol=1e-12)
    assert np.dot(q0_sp, q1_neg_branch) < 0.0

    traj_short = np.array([slerp_scratch(q0_sp, q1_neg_branch, t, shortest=True) for t in t_grid])
    traj_long = np.array([slerp_scratch(q0_sp, q1_neg_branch, t, shortest=False) for t in t_grid])

    swept_short_deg = np.degrees(np.sum(trajectory_angular_speeds(traj_short, dt) * dt))
    swept_long_deg = np.degrees(np.sum(trajectory_angular_speeds(traj_long, dt) * dt))

    assert np.isclose(swept_short_deg, 60.0, atol=1e-6), f"最短路径总转角应为 60°，实际为 {swept_short_deg}"
    assert np.isclose(swept_long_deg, 300.0, atol=1e-6), f"未翻转符号会绕远路转 300°，实际为 {swept_long_deg}"
    print(
        f"  5) 最短路径符号翻转验证：当 q0·q1 < 0 时，"
        f"开启翻转转过 {swept_short_deg:.1f}°（安全），未翻转则反向狂甩 {swept_long_deg:.1f}°（真机撞机风险！）"
    )

    # ------------------------------------------------------------------------
    # ③ 无头可视化保存至 outputs/phase-1/
    # ------------------------------------------------------------------------
    print("\n【三、生成可视化对比图表】")
    fig = plt.figure(figsize=(16.0, 5.2))
    t_mid = 0.5 * (t_grid[:-1] + t_grid[1:])

    # 子图 1：不同总转角下 NLERP vs SLERP 的瞬时角速度曲线对比
    ax1 = fig.add_subplot(131)
    colors_angle = [("#3498db", 90.0), ("#e67e22", 135.0), ("#e74c3c", 165.0)]
    for col, ang_deg in colors_angle:
        qg = quat_from_axis_angle([0.0, 0.0, 1.0], np.radians(ang_deg))
        sp_nl = trajectory_angular_speeds(np.array([nlerp_scratch(q_start, qg, t) for t in t_grid]), dt)
        sp_sl = trajectory_angular_speeds(np.array([slerp_scratch(q_start, qg, t) for t in t_grid]), dt)
        ax1.plot(t_mid, np.degrees(sp_nl), color=col, lw=2.1, label=f"NLERP (Delta={ang_deg:.0f} deg)")
        ax1.plot(t_mid, np.degrees(sp_sl), color=col, lw=1.6, ls="--", alpha=0.85, label=f"SLERP (Delta={ang_deg:.0f} deg)")
    ax1.set_title("Angular Speed Uniformity: NLERP vs SLERP", fontsize=10.5)
    ax1.set_xlabel("Normalized Time t in [0, 1]")
    ax1.set_ylabel("Angular Speed ||omega(t)|| (deg / unit-t)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=7.5, ncol=1)

    # 子图 2：单位球面上等时间间隔采样点的疏密对比（NLERP 两端密中间疏 vs SLERP 严格等弧长）
    ax2 = fig.add_subplot(132)
    t_coarse = np.linspace(0.0, 1.0, 15)
    qg_160 = quat_from_axis_angle([0.0, 0.0, 1.0], np.radians(160.0))
    pts_nlerp_2d = np.array([quat_rotate_scratch(nlerp_scratch(q_start, qg_160, t), [1.0, 0.0, 0.0])[:2] for t in t_coarse])
    pts_slerp_2d = np.array([quat_rotate_scratch(slerp_scratch(q_start, qg_160, t), [1.0, 0.0, 0.0])[:2] for t in t_coarse])

    circle_th = np.linspace(-0.15, np.radians(175.0), 200)
    ax2.plot(np.cos(circle_th), np.sin(circle_th), color="#bdc3c7", lw=1.2, ls=":")
    ax2.plot(1.12 * np.cos(circle_th), 1.12 * np.sin(circle_th), color="#bdc3c7", lw=1.2, ls=":")
    ax2.scatter(
        pts_slerp_2d[:, 0],
        pts_slerp_2d[:, 1],
        color="#27ae60",
        s=48,
        label="SLERP (r=1.00): Uniform Arc Spacing",
    )
    ax2.scatter(
        1.12 * pts_nlerp_2d[:, 0],
        1.12 * pts_nlerp_2d[:, 1],
        color="#e74c3c",
        marker="s",
        s=42,
        label="NLERP (r=1.12): Crowded Ends, Sparse Middle",
    )
    ax2.set_aspect("equal")
    ax2.set_title("Equal-dt Waypoints Along 160 deg Rotation", fontsize=10.5)
    ax2.set_xlabel("Tip X")
    ax2.set_ylabel("Tip Y")
    ax2.set_xlim(-1.25, 1.25)
    ax2.set_ylim(-0.25, 1.30)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=7.8)

    # 子图 3：3D 轨迹展示最短路径 (60°) vs 未翻转符号的长路径灾难 (300°)
    ax3 = fig.add_subplot(133, projection="3d")
    tip_vec = np.array([0.8, 0.0, 0.15])
    short_tips = np.array([quat_rotate_scratch(q, tip_vec) for q in traj_short])
    long_tips = np.array([quat_rotate_scratch(q, tip_vec) for q in traj_long])

    ax3.plot(
        short_tips[:, 0],
        short_tips[:, 1],
        short_tips[:, 2] + 0.05,
        color="#27ae60",
        lw=3.0,
        label="shortest=True (60 deg Safe Arc)",
    )
    ax3.plot(
        long_tips[:, 0],
        long_tips[:, 1],
        long_tips[:, 2] - 0.05,
        color="#e74c3c",
        lw=2.5,
        ls="--",
        label="shortest=False (300 deg Whip Around!)",
    )
    # 绘制起点、终点与中间反转姿态坐标系
    draw_frame(ax3, make_se3(quat_to_matrix(q0_sp), [0, 0, 0]), label="Start", length=0.28, lw=2.2)
    draw_frame(ax3, make_se3(quat_to_matrix(q1_neg_branch), [0, 0, 0.28]), label="Goal (-q1)", length=0.25, lw=2.0)
    q_mid_long = slerp_scratch(q0_sp, q1_neg_branch, 0.5, shortest=False)
    ax3.scatter(*quat_rotate_scratch(q_mid_long, tip_vec) - np.array([0, 0, 0.05]), color="#c0392b", s=60, marker="X")

    ax3.set_title("Double-Cover Sign Flip in SLERP (q0 · q1 < 0)", fontsize=10.5)
    ax3.set_xlabel("X")
    ax3.set_ylabel("Y")
    ax3.set_zlabel("Z")
    ax3.legend(loc="upper left", fontsize=7.8)
    set_axes_equal(ax3, np.vstack([short_tips, long_tips, [0, 0, 0.4]]), margin=0.12)
    ax3.view_init(elev=30, azim=-35)

    fig.suptitle("Phase 1 - 03: Unit Quaternions (wxyz), Double Cover & SLERP", fontsize=13, fontweight="bold")
    save_fig(fig, 1, "03_quaternions_nlerp_vs_slerp.png")

    # ------------------------------------------------------------------------
    # ④ 练习与思考题（含详细参考答案）
    # ------------------------------------------------------------------------
    print("\n【四、练习与思考题（见源码末尾详细解答）】")
    print("  思考题 1：为什么 q = (cos(θ/2), u*sin(θ/2)) 里是半角 θ/2 而不是 θ？半角与双倍覆盖有什么因果关系？")
    print("  思考题 2：在 slerp_scratch 实现中，为什么当 dot > 0.9995 时要切换回 NLERP 分支？")
    print("  思考题 3：当两个传感器话题分别来自 MuJoCo (wxyz) 和 ROS 2 tf2 (xyzw) 时，如何设计工程接口彻底杜绝混用？")
    print("=" * 72)


# ============================================================================
# 练习与思考题参考答案
# ============================================================================
#
# 【思考题 1 参考答案】
#   四元数旋转三维向量的公式是双边三明治乘积 v' = q ⊗ [0, v] ⊗ q*，q 在左边乘一次、q* 在右边又乘一次：
#   - 对于平行于旋转轴 u 的分量 v_||，左乘与右乘的效果相互抵消，保持 v_|| 不变；
#   - 对于垂直于旋转轴 u 的平面分量 v_⊥，左乘 q 把它转过 θ/2，右乘 q* **同方向再转过 θ/2**，合计恰好旋转 θ！
#   正因为公式使用的是 θ/2：当物理旋转角增加 360°（θ -> θ + 2π，物理姿态完全不变）时，
#   半角增加 π，导致 cos((θ+2π)/2) = -cos(θ/2)、sin((θ+2π)/2) = -sin(θ/2)，即 q 变成了 -q。
#   这就是 S^3 对 SO(3) 双倍覆盖（转一圈 360° 走到对跖点 -q，转两圈 720° 才回到 +q）的代数根源。
#
# 【思考题 2 参考答案】
#   当 q0 与 q1 极其接近（dot = cos(Ω) -> 1，夹角 Ω -> 0）时，sin(Ω) -> 0，SLERP 标准公式中的分母
#   1 / sin(Ω) 会触发 0 / 0 浮点精度灾难甚至除零 NaN。而在极小夹角下，球面圆弧与弦线高度重合（相对误差 O(Ω^3) < 10^-10），
#   退化为 NLERP 不仅数值绝对安全，而且计算精度在双精度浮点数下无损。
#
# 【思考题 3 参考答案】
#   三条工业界黄金规范：
#   1) 命名强约束：禁止出现裸变量名 `quat`，一律命名为 `quat_wxyz` 或 `quat_xyzw`；
#   2) 适配器边界层：规定系统内核唯一标准（如本课程内核全用 `wxyz`），在 ROS/SciPy I/O 入口和出口立即调用
#      `xyzw_to_wxyz` / `wxyz_to_xyzw`，业务层严禁散落手写下标重排；
#   3) 启动期恒等元单元测试：对所有外部驱动做一次零位姿 `[1, 0, 0, 0]` 断言检查（如本脚本的 `validate_wxyz_convention`）。
# ============================================================================


if __name__ == "__main__":
    main()
