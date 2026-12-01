"""
03 - 现代旋量理论与指数积公式 (Product of Exponentials, Space & Body PoE)
==========================================================================

概念引入：
    传统 DH 参数法要求为每个中间连杆按严苛公垂线规则建立局部坐标系；而现代旋量理论 (Screw Theory) 指出：
    只需确定机械臂在零位 (q = 0) 时的：
      1) 末端位姿矩阵 M = T_0e(0) ∈ SE(3)
      2) 各关节轴在基座系下的单位运动旋量 S_i = [v_i; ω_i] ∈ R^6（注意本课程统一线速度 v 在前、角速度 ω 在后！）
    即可用一行「空间形式指数积公式 (Space PoE)」算出任意关节角下的正运动学：
        T(q) = exp([S_1] q_1) · exp([S_2] q_2) · ... · exp([S_n] q_n) · M

    同理，将旋量变换到零位末端系 B_i = Ad_{M^-1} S_i，立得等价的「物体形式指数积公式 (Body PoE)」：
        T(q) = M · exp([B_1] q_1) · exp([B_2] q_2) · ... · exp([B_n] q_n)

    本脚本从零推导同一台 UR5e 的旋量表，在 100 组随机关节角下与 `02` 的标准 DH 做机器精度交叉校验。
"""

from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.transforms import inv_se3, make_se3, rot_x, se3_adjoint, se3_exp, vee
from src.utils.viz_3d import draw_frame, save_fig, set_axes_equal

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从物理几何直觉直接写出 UR5e 的零位矩阵 M 与空间/物体旋量表
# ============================================================================


def make_revolute_screw(omega: list[float] | np.ndarray, point_on_axis: list[float] | np.ndarray) -> np.ndarray:
    """
    由转轴单位方向 ω 与轴上任意一点 p 构造单位旋转运动旋量 S = [v; ω] ∈ R^6:
        v = -ω × p = p × ω   (重合于参考系原点的刚体延伸点瞬时线速度)
    """
    w = np.asarray(omega, dtype=float)
    w = w / np.linalg.norm(w)
    p = np.asarray(point_on_axis, dtype=float)
    v = -np.cross(w, p)
    return np.concatenate([v, w])


def build_ur5e_poe_model() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    返回 UR5e 的 (M, S_axes, B_axes, zero_joint_points, zero_joint_omegas)
    其中 S_axes, B_axes 形状均为 (6, 6)，每一行对应一个关节的 6D 旋量 [v; ω]。
    几何尺寸与 `02-forward-kinematics-dh.py` 完全一致：
        H1 = d1 = 0.1625, L1 = 0.4250, L2 = 0.3922, W1 = d4 = 0.1333, H2 = d5 = 0.0997, W2 = d6 = 0.0996
    """
    H1, L1, L2 = 0.1625, 0.4250, 0.3922
    W1, H2, W2 = 0.1333, 0.0997, 0.0996

    # 1. 零位 (q = 0) 时末端法兰在基座系下的位姿 M
    M = make_se3(rot_x(np.pi / 2), np.array([-(L1 + L2), -(W1 + W2), H1 - H2]))

    # 2. 零位时 6 个旋转关节在基座系下的轴方向 ω_i 与轴上参考点 p_i
    omegas = np.array(
        [
            [0.0, 0.0, 1.0],   # J1: 绕基座 +Z 水平旋转
            [0.0, -1.0, 0.0],  # J2: 肩部俯仰 (绕 -Y)
            [0.0, -1.0, 0.0],  # J3: 肘部俯仰 (绕 -Y)
            [0.0, -1.0, 0.0],  # J4: 腕部 1 俯仰 (绕 -Y)
            [0.0, 0.0, -1.0],  # J5: 腕部 2 偏航 (绕 -Z)
            [0.0, -1.0, 0.0],  # J6: 法兰自转 (绕 -Y)
        ]
    )
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, H1],
            [-L1, 0.0, H1],
            [-(L1 + L2), 0.0, H1],
            [-(L1 + L2), -W1, H1],
            [-(L1 + L2), -W1, H1 - H2],
        ]
    )

    S_axes = np.array([make_revolute_screw(w, p) for w, p in zip(omegas, points)])

    # 3. 伴随变换一键导出物体旋量表: B_i = Ad_{M^-1} S_i
    Ad_M_inv = se3_adjoint(inv_se3(M))
    B_axes = (Ad_M_inv @ S_axes.T).T

    return M, S_axes, B_axes, points, omegas


def fk_poe_space(M: np.ndarray, S_axes: np.ndarray, q: np.ndarray | list[float]) -> np.ndarray:
    """空间形式指数积正运动学: T(q) = exp([S_1] q_1) ... exp([S_n] q_n) @ M"""
    T = np.eye(4)
    for S_i, theta_i in zip(S_axes, q):
        T = T @ se3_exp(S_i * float(theta_i))
    return T @ M


def fk_poe_body(M: np.ndarray, B_axes: np.ndarray, q: np.ndarray | list[float]) -> np.ndarray:
    """物体形式指数积正运动学: T(q) = M @ exp([B_1] q_1) ... exp([B_n] q_n)"""
    T = M.copy()
    for B_i, theta_i in zip(B_axes, q):
        T = T @ se3_exp(B_i * float(theta_i))
    return T


def ur5e_joint_positions_poe(S_axes: np.ndarray, zero_pts: np.ndarray, M: np.ndarray, q: np.ndarray) -> np.ndarray:
    """利用分段指数积计算当前构型下各关节空间位置与末端位置（用于 3D 连杆绘制）"""
    pts = [np.zeros(3)]
    T_prefix = np.eye(4)
    for i in range(len(q)):
        p_curr = T_prefix[:3, :3] @ zero_pts[i] + T_prefix[:3, 3]
        if i > 0:
            pts.append(p_curr)
        T_prefix = T_prefix @ se3_exp(S_axes[i] * float(q[i]))
    T_ee = T_prefix @ M
    pts.append(T_ee[:3, 3])
    return np.array(pts)


# ============================================================================
# 主流程：旋量打印 → 100 组随机角与 DH 交叉验证 → 旋量轴与轨迹可视化
# ============================================================================


def _load_dh_module():
    p02_path = Path(__file__).resolve().parent / "02-forward-kinematics-dh.py"
    spec = spec_from_file_location("dh02", p02_path)
    mod02 = module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["dh02"] = mod02
    spec.loader.exec_module(mod02)  # type: ignore[union-attr]
    return mod02


def main() -> None:
    print("=" * 74)
    print("Phase 2 - 03: 现代旋量理论与指数积正运动学 (Space PoE & Body PoE)")
    print("=" * 74)

    M, S_axes, B_axes, zero_pts, zero_omegas = build_ur5e_poe_model()
    mod02 = _load_dh_module()

    print("\n[1] UR5e 空间旋量表 S_i = [v_x, v_y, v_z,  ω_x, ω_y, ω_z] (本课程约定 ξ = [v; ω]):")
    for idx, (s, b) in enumerate(zip(S_axes, B_axes), start=1):
        print(f"  S_{idx} = {np.array2string(s, precision=4, suppress_small=True)}")
        assert np.isclose(np.linalg.norm(s[3:]), 1.0) and np.isclose(np.linalg.norm(b[3:]), 1.0)

    # 100 组全空间随机关节角与 02 标准 DH 做严苛交叉验证
    rng = np.random.default_rng(2026)
    n_tests = 100
    pos_err_space = np.zeros(n_tests)
    rot_err_space = np.zeros(n_tests)
    pos_err_body = np.zeros(n_tests)
    rot_err_body = np.zeros(n_tests)

    for k in range(n_tests):
        q_rand = rng.uniform(-np.pi, np.pi, size=6)
        T_dh = mod02.ur5e_fk_dh(q_rand)
        T_sp = fk_poe_space(M, S_axes, q_rand)
        T_bd = fk_poe_body(M, B_axes, q_rand)

        dR_sp = T_sp[:3, :3].T @ T_dh[:3, :3]
        dR_bd = T_bd[:3, :3].T @ T_dh[:3, :3]
        pos_err_space[k] = np.linalg.norm(T_sp[:3, 3] - T_dh[:3, 3])
        rot_err_space[k] = np.arctan2(0.5 * np.linalg.norm(vee(dR_sp - dR_sp.T)), 0.5 * (np.trace(dR_sp) - 1.0))
        pos_err_body[k] = np.linalg.norm(T_bd[:3, 3] - T_dh[:3, 3])
        rot_err_body[k] = np.arctan2(0.5 * np.linalg.norm(vee(dR_bd - dR_bd.T)), 0.5 * (np.trace(dR_bd) - 1.0))

    assert pos_err_space.max() < 1e-10 and rot_err_space.max() < 1e-10
    assert pos_err_body.max() < 1e-10 and rot_err_body.max() < 1e-10

    print(f"\n[2] {n_tests} 组随机关节角下 PoE vs 标准 DH 交叉精度校验:")
    print(f"  ✓ Space PoE vs DH 最大位置误差: {pos_err_space.max():.3e} m  (阈值 < 1e-10)")
    print(f"  ✓ Space PoE vs DH 最大姿态误差: {rot_err_space.max():.3e} rad (阈值 < 1e-10)")
    print(f"  ✓ Body  PoE vs DH 最大位置误差: {pos_err_body.max():.3e} m  (阈值 < 1e-10)")
    print(f"  ✓ Body  PoE vs DH 最大姿态误差: {rot_err_body.max():.3e} rad (阈值 < 1e-10)")

    # 生成关节空间光滑轨迹做三维运动与旋量轴可视化
    q_start = np.zeros(6)
    q_end = np.array([1.1, -1.25, 1.35, -1.65, -np.pi / 2, 0.8])
    t_steps = np.linspace(0.0, 1.0, 60)
    ee_traj = []
    sample_frames = []
    for idx_t, s in enumerate(t_steps):
        # 五次平滑插值曲线 s_smooth = 10s^3 - 15s^4 + 6s^5
        u = 10 * s**3 - 15 * s**4 + 6 * s**5
        q_t = (1.0 - u) * q_start + u * q_end
        T_t = fk_poe_space(M, S_axes, q_t)
        ee_traj.append(T_t[:3, 3])
        if idx_t in (0, 15, 30, 45, 59):
            sample_frames.append((q_t, T_t))
    ee_traj_arr = np.array(ee_traj)

    fig = plt.figure(figsize=(14, 6))

    # 左图：零位机械臂骨架 + 6 根空间旋量轴 S_1..S_6 + 连续运动轨迹与伴随姿态系
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    pts_zero = ur5e_joint_positions_poe(S_axes, zero_pts, M, q_start)
    pts_goal = ur5e_joint_positions_poe(S_axes, zero_pts, M, q_end)
    ax1.plot(pts_zero[:, 0], pts_zero[:, 1], pts_zero[:, 2], "--o", color="#7f8c8d", lw=2.2, ms=5, label="Zero Config (q=0)")
    ax1.plot(pts_goal[:, 0], pts_goal[:, 1], pts_goal[:, 2], "-o", color="#2c3e50", lw=3.0, ms=5.5, label="Final Config")

    # 绘制 6 个零位旋量转轴 ω_i
    for i, (pt, om) in enumerate(zip(zero_pts, zero_omegas), start=1):
        ax1.quiver(pt[0], pt[1], pt[2], om[0] * 0.16, om[1] * 0.16, om[2] * 0.16, color="#c0392b", lw=2.0, arrow_length_ratio=0.25)
        ax1.text(pt[0], pt[1], pt[2] + 0.03, f"S{i}", color="#c0392b", fontsize=8.5, fontweight="bold")

    ax1.plot(ee_traj_arr[:, 0], ee_traj_arr[:, 1], ee_traj_arr[:, 2], color="#2980b9", lw=2.5, label="PoE EE Trajectory")
    for _, T_sample in sample_frames:
        draw_frame(ax1, T_sample, length=0.075, lw=1.6)
    draw_frame(ax1, np.eye(4), label="Base {0}", length=0.11, lw=2.2)

    ax1.set_title("Zero-Pose Screw Axes S1..S6 & PoE Trajectory", fontsize=11)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.view_init(elev=25, azim=42)
    set_axes_equal(ax1, np.vstack([pts_zero, pts_goal, ee_traj_arr]), margin=0.08)

    # 右图：100 组随机关节角交叉验证误差分布（对数坐标）
    ax2 = fig.add_subplot(1, 2, 2)
    trials = np.arange(1, n_tests + 1)
    ax2.semilogy(trials, np.maximum(pos_err_space, 1e-17), "o-", ms=3.5, lw=1.0, color="#2980b9", label="Space PoE vs DH Pos Err (m)")
    ax2.semilogy(trials, np.maximum(pos_err_body, 1e-17), "s--", ms=3.0, lw=1.0, color="#27ae60", label="Body PoE vs DH Pos Err (m)")
    ax2.semilogy(trials, np.maximum(rot_err_space, 1e-17), "^:", ms=3.0, lw=1.0, color="#8e44ad", label="Space PoE vs DH Rot Err (rad)")
    ax2.axhline(1e-10, color="#e74c3c", ls="--", lw=1.5, label="Validation Threshold (1e-10)")
    ax2.set_ylim(1e-17, 1e-8)
    ax2.grid(True, which="both", ls="--", alpha=0.35)
    ax2.set_xlabel("Random Configuration Trial Index")
    ax2.set_ylabel("Absolute Discrepancy (log scale)")
    ax2.set_title("Cross-Validation: Space/Body PoE vs Standard DH (100 Random Configs)", fontsize=11)
    ax2.legend(loc="center right", fontsize=8.5)

    fig.tight_layout()
    print("\n[3] 保存旋量轴与交叉精度校验图:")
    save_fig(fig, phase=2, filename="03_poe_screw_axes_trajectory.png")

    print("\n" + "=" * 74)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 74)
    print("Q1: 如果把 UR5e 的第 3 关节从旋转关节改成沿 X 轴伸缩的棱柱移动关节 (Prismatic)，PoE 代码需要怎么改？")
    print("A1: 仅需把 S_3 改为纯线速度旋量 `[1, 0, 0, 0, 0, 0]`（即 ω_3 = 0, v_3 = [1,0,0]）！`fk_poe_space`")
    print("    中的 `se3_exp(S_i * q_i)` 会自动走 θ=0 分支生成纯平移矩阵，主循环一行代码都不用改。")
    print("\nQ2: 为什么 Space PoE 中关节指数是从左到右连乘再乘 M，尽管第 1 关节在物理上带动后面所有关节？")
    print("A2: 用主动变换（从右向左作用）看：先摆好零位 M，先绕零位 S_n 动最末关节 q_n，再绕 S_{n-1} 把第 n 节连同末端")
    print("    一起转动……最后绕 S_1 把整条手臂刚性旋转 q_1！由于每步都在还没被上游扰动的零位轴上旋转，所以全部直接用零位 S_i。")


if __name__ == "__main__":
    main()
