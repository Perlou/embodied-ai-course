"""
05 - 操作空间动力学控制 (OSC) 与 7-DoF 冗余机械臂零空间投影 (Null-Space Control)
========================================================================================

概念引入：
    为什么 Franka Panda、KUKA iiwa 和人形机器人手臂都采用 **7 个自由度 (7-DoF)** 而非刚刚够用的 6-DoF？
    多出来的 1 个冗余自由度构成了雅可比矩阵的**零空间 (`Null-Space`)**——就像人类端稳一杯满水杯口纹丝不动，
    手肘依然能自由上下摆动避开桌边水壶一样！

    Khatib 操作空间控制 (OSC) 核心公式与工业界头号易错点：
      1. 运动学速度层零空间投影算子（不带转置）：`N_vel = I_7 - J^† J`，满足 `J (N_vel q̇_null) == 0`；
      2. **动力学力矩层零空间投影算子（必须带转置且与惯量 M 一致！）**：
             `Λ = (J M^-1 J^T)^-1`,   `J_bar = M^-1 J^T Λ`,   `N_tau = I_7 - J^T J_bar^T`
         它保证零空间内力矩产生的末端瞬时笛卡尔加速度严格为零：`J M^-1 (N_tau τ_null) == 0`！
         若误将不带转置的 `(I - J^† J)` 用在力矩层，末端水杯会被手肘内力拽得剧烈晃动洒水！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.transforms import make_se3, se3_adjoint, se3_exp, skew, so3_log
from src.utils.viz_3d import draw_frame, save_fig, set_axes_equal

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：构建 Franka 风格 S-R-S 7-DoF 冗余机械臂旋量模型与动力学一致零空间控制器
# ============================================================================


def build_7dof_redundant_arm() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    构建经典 7-DoF 拟人冗余机械臂 (Shoulder Z-Y-Z + Elbow Y + Wrist Z-Y-Z)：
      连杆长度: 肩高 d1=0.33m, 大臂 d3=0.32m, 小臂 d5=0.30m, 法兰 d7=0.10m (零位竖直向上伸展，总高 1.05m)
    """
    d1, d3, d5, d7 = 0.33, 0.32, 0.30, 0.10
    joint_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, d1],
            [0.0, 0.0, d1],
            [0.0, 0.0, d1 + d3],
            [0.0, 0.0, d1 + d3],
            [0.0, 0.0, d1 + d3 + d5],
            [0.0, 0.0, d1 + d3 + d5],
        ]
    )
    joint_omegas = np.array(
        [
            [0.0, 0.0, 1.0],  # J1: 肩偏航
            [0.0, 1.0, 0.0],  # J2: 肩俯仰
            [0.0, 0.0, 1.0],  # J3: 大臂自旋 (决定手肘翻转角的核心冗余关节!)
            [0.0, 1.0, 0.0],  # J4: 肘俯仰
            [0.0, 0.0, 1.0],  # J5: 小臂自旋
            [0.0, 1.0, 0.0],  # J6: 腕俯仰
            [0.0, 0.0, 1.0],  # J7: 法兰旋转
        ]
    )
    S_axes = np.array([np.concatenate([-np.cross(w, p), w]) for w, p in zip(joint_omegas, joint_pts)])
    M_home = make_se3(np.eye(3), np.array([0.0, 0.0, d1 + d3 + d5 + d7]))
    return M_home, S_axes, joint_pts


def fk_and_geom_jacobian_7dof(
    M_home: np.ndarray, S_axes: np.ndarray, joint_pts: np.ndarray, q: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回末端位姿 `T_ee [4,4]`、基座系混合几何雅可比 `J_geom [6,7]` 以及各关节三维骨架点 `[5,3]`"""
    n = len(q)
    Js = np.zeros((6, n))
    T_curr = np.eye(4)
    key_pts = [np.zeros(3)]

    for i in range(n):
        Js[:, i] = se3_adjoint(T_curr) @ S_axes[i]
        if i in (1, 3, 5):  # 记录肩心、肘心、腕心世界坐标
            key_pts.append(T_curr[:3, :3] @ joint_pts[i] + T_curr[:3, 3])
        T_curr = T_curr @ se3_exp(S_axes[i] * float(q[i]))

    T_ee = T_curr @ M_home
    key_pts.append(T_ee[:3, 3])
    p_ee = T_ee[:3, 3]

    Jg = np.zeros_like(Js)
    Jg[:3, :] = Js[:3, :] - skew(p_ee) @ Js[3:, :]
    Jg[3:, :] = Js[3:, :]
    return T_ee, Jg, np.array(key_pts)


def synthetic_spd_mass_matrix_7dof(q: np.ndarray) -> np.ndarray:
    """生成构型相关的非对角对称正定惯性矩阵 M(q) ∈ R^{7×7}（检验动力学一致伪逆 J_bar 的正交解耦性！）"""
    diag_base = np.array([2.4, 2.2 + 0.6 * np.cos(q[3]), 1.3, 1.4, 0.55, 0.45, 0.18])
    M = np.diag(diag_base)
    # 注入肩—肘惯性耦合非对角项
    M[0, 2] = M[2, 0] = 0.28 * np.cos(q[1])
    M[1, 3] = M[3, 1] = 0.42 * np.cos(q[3])
    return M


def osc_dynamically_consistent_projectors(J: np.ndarray, M: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    计算操作空间惯量矩阵 Λ、动力学一致广义逆 J_bar 与力矩层零空间投影矩阵 N_tau：
        Λ = (J M^-1 J^T)^-1,   J_bar = M^-1 J^T Λ,   N_tau = I - J^T J_bar^T
    """
    M_inv = np.linalg.inv(M)
    Lambda = np.linalg.inv(J @ M_inv @ J.T + 1e-12 * np.eye(6))
    J_bar = M_inv @ J.T @ Lambda
    N_tau = np.eye(J.shape[1]) - J.T @ J_bar.T
    return Lambda, J_bar, N_tau


def main() -> None:
    print("=" * 78)
    print("Phase 6 - 05: 操作空间动力学控制 (OSC) 与 7-DoF 冗余机械臂零空间摆肘实战")
    print("=" * 78)

    M_home, S_axes, joint_pts = build_7dof_redundant_arm()
    q_init = np.array([0.1, 0.55, 0.0, -1.35, 0.0, 0.80, 0.0])

    # 1. 数学铁律验证：动力学一致零空间力矩 N_tau @ τ_null 产生的瞬时末端加速度严格为 0，而错误免转置算子严重泄漏！
    T_lock, J0, _ = fk_and_geom_jacobian_7dof(M_home, S_axes, joint_pts, q_init)
    M0 = synthetic_spd_mass_matrix_7dof(q_init)
    M0_inv = np.linalg.inv(M0)
    _, _, N_tau_correct = osc_dynamically_consistent_projectors(J0, M0)
    J_pinv = np.linalg.pinv(J0)
    N_wrong_no_transpose = np.eye(7) - J_pinv @ J0  # ❌ 经典错误：把速度层投影算子直接拿去乘力矩！

    tau_arbitrary = np.array([4.0, -3.5, 8.0, 2.5, -4.0, 1.5, -2.0])
    ee_acc_correct = float(np.linalg.norm(J0 @ M0_inv @ (N_tau_correct @ tau_arbitrary)))
    ee_acc_wrong = float(np.linalg.norm(J0 @ M0_inv @ (N_wrong_no_transpose @ tau_arbitrary)))

    assert ee_acc_correct < 1e-7 and ee_acc_wrong > 0.5
    print("\n[1] 力矩层零空间投影矩阵正交解耦验证 (`J · M^-1 · τ_null_proj == 0`):")
    print(f"  ✓ 正确动力学一致算子 `(I - J^T J_bar^T)` 末端寄生加速度 : **{ee_acc_correct:.2e} m/s^2** (绝对零扰动!)")
    print(f"  ⚠️ 误用速度层无转置算子 `(I - J^† J)`    末端寄生加速度 : **{ee_acc_wrong:.3f} m/s^2** (水杯当场被晃洒!)")

    # 2. 闭环动力学仿真：「端稳水杯末端 6DoF 纹丝不动，同时在零空间大幅摆动手肘 ±50° 绕开侧面靠近的障碍物！」
    dt = 0.002
    n_steps = 1200  # 2.4 s
    q = q_init.copy()
    qdot = np.zeros(7)

    kp_task = np.array([400.0, 400.0, 400.0, 250.0, 250.0, 250.0])
    kd_task = 2.0 * np.sqrt(kp_task)

    ee_pos_drift_mm, ee_rot_drift_deg, elbow_y_cm = [], [], []
    snapshots_arm: list[tuple[str, np.ndarray]] = []

    for step in range(n_steps):
        t = step * dt
        T_curr, Jg, skel = fk_and_geom_jacobian_7dof(M_home, S_axes, joint_pts, q)
        M_mat = synthetic_spd_mass_matrix_7dof(q)
        Lambda, _, N_tau = osc_dynamically_consistent_projectors(Jg, M_mat)

        # 记录末端稳定性与手肘横向摆动幅度 (skel[2] 为肘关节三维坐标!)
        ee_pos_drift_mm.append(float(np.linalg.norm(T_curr[:3, 3] - T_lock[:3, 3]) * 1000.0))
        ee_rot_drift_deg.append(float(np.degrees(np.linalg.norm(so3_log(T_lock[:3, :3] @ T_curr[:3, :3].T)))))
        elbow_y_cm.append(float(skel[2, 1]) * 100.0)
        if step in (0, 280, 600, 920):
            snapshots_arm.append((f"t={t:.2f}s (J3={np.degrees(q[2]):+.0f}°)", skel.copy()))

        # 主任务：锁死末端 6DoF 位姿于 T_lock
        e_pos = T_lock[:3, 3] - T_curr[:3, 3]
        e_rot = so3_log(T_lock[:3, :3] @ T_curr[:3, :3].T)
        e_x = np.concatenate([e_pos, e_rot])
        v_curr = Jg @ qdot
        xddot_des = kp_task * e_x - kd_task * v_curr
        f_task = Lambda @ xddot_des

        # 次任务（纯零空间内力矩）：仅对大臂自旋冗余关节 q[2] 施加大幅正弦驱动力矩，其余关节仅保留纯阻尼以免反向掣肘！
        q2_des = 1.45 * np.sin(2.0 * np.pi * 0.45 * t)
        tau_null = -5.0 * qdot
        tau_null[2] += 110.0 * (q2_des - q[2])

        tau_total = Jg.T @ f_task + N_tau @ tau_null
        qddot = np.linalg.solve(M_mat, tau_total)
        qdot = qdot + qddot * dt
        q = q + qdot * dt

    elbow_swing_span_cm = max(elbow_y_cm) - min(elbow_y_cm)
    max_ee_drift_mm = max(ee_pos_drift_mm)
    max_rot_drift_deg = max(ee_rot_drift_deg)

    assert elbow_swing_span_cm > 16.0, f"Expected large null-space elbow swing > 16 cm, got {elbow_swing_span_cm:.1f} cm"
    assert max_ee_drift_mm < 0.8 and max_rot_drift_deg < 0.15, f"EE drifted during null-space motion: {max_ee_drift_mm} mm"

    print("\n[2] 7-DoF「端水杯不动 + 零空间大幅摆肘避障」动态闭环实测 (2.4s):")
    print(f"  ✓ 肘关节横向摆动总跨度     : **{elbow_swing_span_cm:.2f} cm** (自由绕肩—腕轴大幅旋转避让侧面障碍!)")
    print(f"  ✓ 末端水杯最大三维位置漂移 : **{max_ee_drift_mm:.4f} mm** (< 1 mm) | 最大姿态漂移: **{max_rot_drift_deg:.4f}°**！")

    # 3. 可视化：左图展示固定末端同一三维坐标点下 4 帧截然不同的手肘摆动骨架，右图手肘摆幅 vs 末端微米级稳态曲线
    fig = plt.figure(figsize=(14.6, 5.4))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    palette = ["#2c3e50", "#2980b9", "#27ae60", "#e67e22"]
    for (lbl, sk), col in zip(snapshots_arm, palette):
        ax1.plot(sk[:, 0], sk[:, 1], sk[:, 2], "-o", color=col, lw=2.8, ms=5.5, alpha=0.88, label=lbl)
    draw_frame(ax1, T_lock, label="Locked EE (Cup)", length=0.09, lw=2.4)
    draw_frame(ax1, np.eye(4), label="Base", length=0.10, lw=2.0)
    ax1.set_title("7-DoF Null-Space Self-Motion (EE Pose 100% Locked!)", fontsize=10.8)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.view_init(elev=22, azim=35)
    set_axes_equal(ax1, np.vstack([s[1] for s in snapshots_arm]), margin=0.06)

    ax2 = fig.add_subplot(1, 2, 2)
    t_vec = np.arange(n_steps) * dt
    ax2.plot(t_vec, elbow_y_cm, "-", color="#2980b9", lw=2.5, label=f"Elbow Lateral Y Swing (Span={elbow_swing_span_cm:.1f} cm)")
    ax2.plot(t_vec, np.array(ee_pos_drift_mm) * 10.0, "--", color="#e74c3c", lw=2.0, label="10x EE Position Drift (mm × 10 ≈ 0!)")
    ax2.axhline(0.0, color="gray", lw=0.9, ls=":")
    ax2.set_title("Null-Space Decoupling: Massive Elbow Motion vs Zero EE Drift", fontsize=10.5)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Elbow Y (cm) / Scaled EE Error")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    print("\n[3] 保存 7-DoF 操作空间零空间自运动轨迹图:")
    save_fig(fig, phase=6, filename="05_osc_7dof_nullspace_elbow.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 除了躲避侧面障碍物，7-DoF 机械臂的零空间次任务 `τ_null` 在工程中还最常用来优化哪两个指标？")
    print("A1: 1) **远离关节机械限位**：取势场梯度将各关节拉向行程正中点 `(q_min + q_max)/2`；")
    print("    2) **最大化可操作度避奇异**：沿 `∇_q sqrt(det(J J^T))` 方向施加零空间力矩，自动调整手肘张角远离奇异面！")
    print("\nQ2: 当 7-DoF 机械臂整条手臂完全伸成一条笔直的线时，零空间自运动还能动吗？")
    print("A2: 当肘关节完全伸直 (`q_4 = 0`) 时，肩心—肘心—腕心三点共线，手肘失去了绕肩腕连线画圆的几何半径（大臂 J3 与小臂 J5")
    print("    自旋轴重合抵消），此时虽有冗余关节但仍出现内部奇异。")


if __name__ == "__main__":
    main()
