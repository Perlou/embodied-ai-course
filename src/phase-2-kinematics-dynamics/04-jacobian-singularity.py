"""
04 - 空间/物体雅可比矩阵、奇异位形与可操作度椭球 (Jacobian, Manipulability & Singularities)
==========================================================================================

概念引入：
    正运动学解决了静态映射 T = f(q)，而雅可比矩阵 J(q) ∈ R^{6×n} 刻画了瞬时速度与静力学的线性映射：
        1. 速度运动学：V = J(q) q̇   （注意全课程统一旋量顺序 V = [v; ω]，线速度在前、角速度在后）
        2. 静力学对偶：τ = J(q)^T F （虚功原理：无需末端六维力传感器即可在关节力矩与末端外力间双向换算！）

    工业界极易踩坑的三种雅可比区分：
        • 空间雅可比 J_s(q)：输出空间旋量 V_s = [v_s; ω_s]，其中 v_s 是“重合于基座原点的刚体延伸点速度”，不等于末端速度 ṗ！
        • 物体雅可比 J_b(q)：输出末端局部系下的旋量 V_b = [v_b; ω_b]，满足 J_s(q) = Ad_{T(q)} J_b(q)
        • 混合几何雅可比 J_geom(q)：输出 [ṗ_ee; ω_s]（基座系下真实的末端线速度 ṗ 与角速度 ω_s，最常用于任务空间控制与避障）

    本脚本从零实现上述三种雅可比，与中心有限差分做机器精度交叉校验，定量诊断 UR5e 的奇异位形并绘制三维可操作度椭球。
"""

from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.transforms import inv_se3, se3_adjoint, se3_exp, se3_log, skew
from src.utils.viz_3d import draw_frame, save_fig, set_axes_equal

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从零实现空间雅可比、物体雅可比、混合几何雅可比与有限差分校验
# ============================================================================


def _load_poe_module():
    p03_path = Path(__file__).resolve().parent / "03-poe-screw-theory.py"
    spec = spec_from_file_location("poe03", p03_path)
    mod03 = module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["poe03"] = mod03
    spec.loader.exec_module(mod03)  # type: ignore[union-attr]
    return mod03


def jacobian_space(S_axes: np.ndarray, q: np.ndarray) -> np.ndarray:
    """
    解析计算空间雅可比 J_s(q) ∈ R^{6×n}（旋量顺序 [v_s; ω_s]）：
        第 1 列为 S_1；第 i 列为 Ad_{exp([S_1]q_1)...exp([S_{i-1}]q_{i-1})} S_i
    物理意义：把零位第 i 根旋量轴随前 i-1 个关节的当前运动实时变换到当前空间位置。
    """
    n = len(q)
    Js = np.zeros((6, n), dtype=float)
    T_prefix = np.eye(4)
    for i in range(n):
        Js[:, i] = se3_adjoint(T_prefix) @ S_axes[i]
        T_prefix = T_prefix @ se3_exp(S_axes[i] * float(q[i]))
    return Js


def jacobian_body(B_axes: np.ndarray, q: np.ndarray) -> np.ndarray:
    """
    解析计算物体雅可比 J_b(q) ∈ R^{6×n}（旋量顺序 [v_b; ω_b]）：
        从末端向基座反向累乘：第 i 列为 Ad_{exp(-[B_n]q_n)...exp(-[B_{i+1}]q_{i+1})} B_i
    """
    n = len(q)
    Jb = np.zeros((6, n), dtype=float)
    T_suffix_inv = np.eye(4)
    for i in range(n - 1, -1, -1):
        Jb[:, i] = se3_adjoint(T_suffix_inv) @ B_axes[i]
        T_suffix_inv = T_suffix_inv @ se3_exp(-B_axes[i] * float(q[i]))
    return Jb


def jacobian_geometric(M: np.ndarray, S_axes: np.ndarray, q: np.ndarray) -> np.ndarray:
    """
    混合几何雅可比 J_geom(q) ∈ R^{6×n}，映射 q̇ -> [ṗ_ee; ω_s]（均在基座坐标系下表达）：
        已知空间旋量线速度 v_s = ṗ_ee - ω_s × p_ee  =>  ṗ_ee = v_s - [p_ee]x ω_s
    """
    Js = jacobian_space(S_axes, q)
    T_ee = np.eye(4)
    for S_i, th in zip(S_axes, q):
        T_ee = T_ee @ se3_exp(S_i * float(th))
    T_ee = T_ee @ M
    p_ee = T_ee[:3, 3]

    J_geom = np.zeros_like(Js)
    J_geom[:3, :] = Js[:3, :] - skew(p_ee) @ Js[3:, :]
    J_geom[3:, :] = Js[3:, :]
    return J_geom


def numerical_body_jacobian(M: np.ndarray, S_axes: np.ndarray, fk_fn, q: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """用李群中心有限差分计算数值物体雅可比，作为解析公式的黄金单元测试基准"""
    n = len(q)
    Jb_num = np.zeros((6, n), dtype=float)
    T0_inv = inv_se3(fk_fn(M, S_axes, q))
    for i in range(n):
        dq = np.zeros(n)
        dq[i] = eps
        T_plus = fk_fn(M, S_axes, q + dq)
        T_minus = fk_fn(M, S_axes, q - dq)
        xi_plus = se3_log(T0_inv @ T_plus)
        xi_minus = se3_log(T0_inv @ T_minus)
        Jb_num[:, i] = (xi_plus - xi_minus) / (2.0 * eps)
    return Jb_num


def yoshikawa_manipulability(J: np.ndarray) -> float:
    """计算 Yoshikawa 可操作度指标 w(q) = sqrt(max(det(J J^T), 0))，奇异点处退化为 0"""
    det_val = float(np.linalg.det(J @ J.T))
    return float(np.sqrt(max(det_val, 0.0)))


def draw_manipulability_ellipsoid(
    ax, center: np.ndarray, J_linear: np.ndarray, scale: float = 0.18, color: str = "#2980b9", alpha: float = 0.28
) -> None:
    """根据线速度雅可比 J_v ∈ R^{3×n} 的 SVD 分解绘制三维速度可操作度椭球"""
    U, s_vals, _ = np.linalg.svd(J_linear, full_matrices=False)
    u_grid = np.linspace(0.0, 2.0 * np.pi, 28)
    v_grid = np.linspace(0.0, np.pi, 18)
    sphere_x = np.outer(np.cos(u_grid), np.sin(v_grid))
    sphere_y = np.outer(np.sin(u_grid), np.sin(v_grid))
    sphere_z = np.outer(np.ones_like(u_grid), np.cos(v_grid))
    pts = np.stack([sphere_x, sphere_y, sphere_z], axis=-1)  # (28, 18, 3)

    axes_matrix = U @ np.diag(s_vals * scale)
    ellipsoid = pts @ axes_matrix.T + center
    ax.plot_surface(
        ellipsoid[..., 0],
        ellipsoid[..., 1],
        ellipsoid[..., 2],
        color=color,
        alpha=alpha,
        linewidth=0.3,
        edgecolor=color,
    )


# ============================================================================
# 主流程：解析 vs 数值校验 → 奇异位形定量诊断 → 虚功对偶验证 → 可视化
# ============================================================================


def main() -> None:
    print("=" * 76)
    print("Phase 2 - 04: 空间/物体雅可比、奇异位形诊断与可操作度椭球 (UR5e)")
    print("=" * 76)

    mod03 = _load_poe_module()
    M, S_axes, B_axes, zero_pts, _ = mod03.build_ur5e_poe_model()

    # 1. 30 组随机关节角下验证：① J_s == Ad_T J_b；② 解析 J_b == 中心有限差分；③ J_geom 前三行 == 末端坐标差分
    rng = np.random.default_rng(42)
    max_diff_jb = 0.0
    max_diff_jgeom = 0.0
    for _ in range(30):
        q_rand = rng.uniform(-np.pi, np.pi, size=6)
        T_ee = mod03.fk_poe_space(M, S_axes, q_rand)
        Js = jacobian_space(S_axes, q_rand)
        Jb = jacobian_body(B_axes, q_rand)
        Jb_num = numerical_body_jacobian(M, S_axes, mod03.fk_poe_space, q_rand)
        J_geom = jacobian_geometric(M, S_axes, q_rand)

        # 验证伴随变换恒等式 J_s == Ad_{T_ee} J_b
        assert np.allclose(Js, se3_adjoint(T_ee) @ Jb, atol=1e-12)
        max_diff_jb = max(max_diff_jb, float(np.max(np.abs(Jb - Jb_num))))

        # 验证混合几何雅可比线速度部分精确等于 dp_ee / dq
        eps = 1e-7
        dp_num = np.zeros((3, 6))
        for i in range(6):
            dq = np.zeros(6)
            dq[i] = eps
            p_p = mod03.fk_poe_space(M, S_axes, q_rand + dq)[:3, 3]
            p_m = mod03.fk_poe_space(M, S_axes, q_rand - dq)[:3, 3]
            dp_num[:, i] = (p_p - p_m) / (2.0 * eps)
        max_diff_jgeom = max(max_diff_jgeom, float(np.max(np.abs(J_geom[:3, :] - dp_num))))

    assert max_diff_jb < 1e-8 and max_diff_jgeom < 1e-8
    print("\n[1] 解析雅可比与数值微分交叉校验 (30 组随机构型):")
    print(f"  ✓ 伴随恒等式 J_s == Ad_T · J_b 严格成立 (误差 < 1e-12)")
    print(f"  ✓ 解析 J_b vs 李群中心差分最大误差     : {max_diff_jb:.3e} (阈值 < 1e-8)")
    print(f"  ✓ 混合几何雅可比 J_geom 线速度差分误差 : {max_diff_jgeom:.3e} (阈值 < 1e-8)")

    # 2. 诊断 UR5e 典型健康姿态 vs 三类经典奇异位形
    configs = {
        "Healthy Ready Pose": np.array([0.0, -1.1, 1.4, -1.8, -np.pi / 2, 0.2]),
        "Wrist Singularity (q5 = 0)": np.array([0.0, -1.1, 1.4, -1.8, 0.0, 0.2]),
        "Elbow Extended (q3 = 0)": np.array([0.0, -0.6, 0.0, -1.0, -np.pi / 2, 0.0]),
    }
    print("\n[2] UR5e 经典奇异位形定量诊断:")
    for name, q_cfg in configs.items():
        Jg = jacobian_geometric(M, S_axes, q_cfg)
        s_vals = np.linalg.svd(Jg, compute_uv=False)
        rk = int(np.linalg.matrix_rank(Jg, tol=1e-5))
        w_val = yoshikawa_manipulability(Jg)
        print(f"  • {name:<28} | rank={rk} | σ_min={s_vals[-1]:.3e} | cond={s_vals[0]/max(s_vals[-1],1e-15):.2e} | w(q)={w_val:.4e}")

    assert np.linalg.matrix_rank(jacobian_geometric(M, S_axes, configs["Wrist Singularity (q5 = 0)"]), tol=1e-6) == 5
    assert np.linalg.matrix_rank(jacobian_geometric(M, S_axes, configs["Elbow Extended (q3 = 0)"]), tol=1e-6) == 5

    # 3. 验证虚功原理静力学力矩对偶：δq^T τ == δx^T F_ext
    q_work = configs["Healthy Ready Pose"]
    J_geom_work = jacobian_geometric(M, S_axes, q_work)
    wrench_ee = np.array([0.0, 0.0, -25.0, 1.5, -0.8, 0.4])  # 末端挂 2.5kg 重物 + 附加力矩 [Fx,Fy,Fz, Tx,Ty,Tz]
    tau_hold = J_geom_work.T @ wrench_ee
    dq_virtual = np.array([0.01, -0.02, 0.015, -0.01, 0.02, -0.005])
    dx_virtual = J_geom_work @ dq_virtual
    assert np.isclose(float(dq_virtual @ tau_hold), float(dx_virtual @ wrench_ee), atol=1e-14)
    print("\n[3] 静力学对偶 (τ = J^T F) 验证通过:")
    print(f"  ✓ 抵消末端 [Fz=-25N] 所需关节保持力矩 τ = {np.round(tau_hold, 3)} N·m")

    # 4. 可视化：左图 3D 可操作度椭球对比，右图连续跨越奇异点 σ_min 与 w(q) 塌陷曲线
    fig = plt.figure(figsize=(14.5, 6.0))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    q_healthy = np.array([0.25, -1.15, 1.55, -1.97, -np.pi / 2, 0.0])
    q_near_sing = np.array([-0.55, -0.35, 0.12, -1.34, -np.pi / 2, 0.0])

    for q_vis, col, lbl in [
        (q_healthy, "#27ae60", "Dexterous Pose (Isotropic Ellipsoid)"),
        (q_near_sing, "#e74c3c", "Near-Extended Pose (Flattened Ellipsoid)"),
    ]:
        pts = mod03.ur5e_joint_positions_poe(S_axes, zero_pts, M, q_vis)
        T_tip = mod03.fk_poe_space(M, S_axes, q_vis)
        Jg_vis = jacobian_geometric(M, S_axes, q_vis)
        ax1.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", color=col, lw=2.8, ms=5, label=lbl)
        draw_frame(ax1, T_tip, length=0.07, lw=1.6)
        draw_manipulability_ellipsoid(ax1, T_tip[:3, 3], Jg_vis[:3, :], scale=0.22, color=col, alpha=0.26)

    draw_frame(ax1, np.eye(4), label="Base", length=0.1, lw=2.0)
    ax1.set_title("3D Linear Velocity Manipulability Ellipsoids", fontsize=11)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.view_init(elev=24, azim=38)
    set_axes_equal(ax1, np.array([[-0.9, -0.6, -0.1], [0.4, 0.6, 0.9]]), margin=0.05)

    # 右图：扫描肘关节 q3 与腕关节 q5 跨越 0° 奇异面时的最小奇异值曲线
    ax2 = fig.add_subplot(1, 2, 2)
    sweep_deg = np.linspace(-90.0, 90.0, 181)
    sweep_rad = np.radians(sweep_deg)
    smin_elbow, smin_wrist, manip_wrist = [], [], []

    for ang in sweep_rad:
        q_e = np.array([0.0, -0.8, ang, -1.2, -np.pi / 2, 0.0])
        q_w = np.array([0.0, -1.1, 1.4, -1.8, ang, 0.0])
        Je = jacobian_geometric(M, S_axes, q_e)
        Jw = jacobian_geometric(M, S_axes, q_w)
        smin_elbow.append(np.linalg.svd(Je, compute_uv=False)[-1])
        smin_wrist.append(np.linalg.svd(Jw, compute_uv=False)[-1])
        manip_wrist.append(yoshikawa_manipulability(Jw))

    ax2.plot(sweep_deg, smin_elbow, color="#e74c3c", lw=2.3, label=r"Elbow Sweep $\sigma_{\min}(J)$ vs $q_3$")
    ax2.plot(sweep_deg, smin_wrist, color="#2980b9", lw=2.3, ls="--", label=r"Wrist Sweep $\sigma_{\min}(J)$ vs $q_5$")
    ax2.plot(sweep_deg, np.array(manip_wrist) * 4.0, color="#8e44ad", lw=1.8, ls=":", label=r"Scaled Manipulability $4\cdot w(q)$ vs $q_5$")
    ax2.axvline(0.0, color="gray", lw=1.2, ls="-.")
    ax2.annotate("Exact Singularity!\nRank drops 6 -> 5", xy=(0.0, 0.0), xytext=(16, 0.06), arrowprops=dict(arrowstyle="->", color="k"), fontsize=9)
    ax2.set_title("Singular Value Collapse Across Elbow (q3=0) & Wrist (q5=0) Singularities", fontsize=10.8)
    ax2.set_xlabel("Swept Joint Angle (deg)")
    ax2.set_ylabel("Minimum Singular Value / Scaled Manipulability")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    print("\n[4] 保存雅可比椭球与奇异值塌陷分析图:")
    save_fig(fig, phase=2, filename="04_jacobian_manipulability_singularities.png")

    print("\n" + "=" * 76)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 76)
    print("Q1: 为什么在肘部完全伸直奇异点 (q3 = 0)，机械臂无法向外伸长 (速度不可达)，却能承受无穷大的径向拉力？")
    print("A1: 速度映射 V = J q̇ 的值域 Range(J) 与静力映射 τ = J^T F 的零空间 Null(J^T) 正交互补！")
    print("    当手臂完全笔直时，径向脱离了 Range(J)，所以电机无法产生径向速度；但正因径向落在 Null(J^T) 中，")
    print("    沿手臂轴向的外部拉力完全由连杆机械骨骼硬扛，传递到电机的所需力矩 τ = J^T F 恰好为 0（就像人类站直膝盖省力一样）。")
    print("\nQ2: 为什么不能直接拿空间雅可比 J_s 的前 3 行当作末端执行器的线速度雅可比？")
    print("A2: 空间旋量中的 v_s = ṗ - ω_s × p 是假想刚体无限延伸到基座原点 {0} 处的线速度！只有当 p = 0 或纯平移 ω_s = 0 时")
    print("    v_s 才等于 ṗ。若把 J_s[:3] 直接喂给笛卡尔位置控制器，机械臂离原点越远，姿态转动引发的虚假耦合偏差就越离谱。")


if __name__ == "__main__":
    main()
