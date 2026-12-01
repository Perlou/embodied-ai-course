"""
02 - 标准 DH 参数法与 6-DoF 机械臂工作空间分析 (Forward Kinematics via Standard DH)
====================================================================================

概念引入：
    Denavit-Hartenberg (1955) 发现：只要严格遵守建系规范（X_i 垂直相交于 Z_{i-1} 与 Z_i），
    相邻两连杆间的 6 自由度刚体变换就能压缩成仅 4 个几何参数 (θ_i, d_i, a_i, α_i)！

    本脚本采用 Universal Robots UR5e 官方真实尺寸标准 DH 参数：
    1. 从零实现单步 DH 变换矩阵与全链正运动学，并与 `01` 中的 URDF 树做机器精度对齐校验；
    2. 定量对比「误将标准 DH 参数套进改进 Craig DH 公式」引发的致命定位偏差（工业界头号踩坑点！）；
    3. 通过向量化蒙特卡洛采样绘制机械臂可达工作空间 (Reachable Workspace) 截面与包络特征。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.transforms import is_rotation_matrix, rot_x, rotation_angle_between
from src.utils.viz_3d import draw_frame, save_fig, set_axes_equal

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：UR5e 官方标准 DH 参数与正运动学从零实现
# ============================================================================

# Universal Robots UR5e 官方标准 DH 参数表: (d_i [m], a_i [m], alpha_i [rad])
UR5E_STANDARD_DH: list[tuple[float, float, float]] = [
    (0.1625, 0.0, np.pi / 2),    # Joint 1: Shoulder Pan
    (0.0, -0.4250, 0.0),         # Joint 2: Shoulder Lift
    (0.0, -0.3922, 0.0),         # Joint 3: Elbow
    (0.1333, 0.0, np.pi / 2),    # Joint 4: Wrist 1
    (0.0997, 0.0, -np.pi / 2),   # Joint 5: Wrist 2
    (0.0996, 0.0, 0.0),          # Joint 6: Wrist 3 (Tool Flange)
]


def dh_standard_matrix(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """
    标准 DH (Standard DH) 单关节齐次变换矩阵:
        T = Rot_z(theta) @ Trans_z(d) @ Trans_x(a) @ Rot_x(alpha)
    """
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def dh_modified_matrix_wrong_demo(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
    """
    改进 DH (Modified / Craig DH) 矩阵（仅用于反面踩坑演示）：
        T_mod = Rot_x(alpha) @ Trans_x(a) @ Rot_z(theta) @ Trans_z(d)
    若不查手册直接把 UR5e 标准 DH 表塞进此公式，结果将严重错误！
    """
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def ur5e_fk_dh(q: np.ndarray | list[float], return_all: bool = False) -> np.ndarray | list[np.ndarray]:
    """计算 UR5e 标准 DH 正运动学。return_all=True 时返回 [T_00, T_01, ..., T_06] 共 7 个坐标系位姿。"""
    q_arr = np.asarray(q, dtype=float)
    assert q_arr.shape == (6,), f"Expected 6 joint angles, got {q_arr.shape}"

    T = np.eye(4)
    frames = [T.copy()]
    for theta_i, (d_i, a_i, alpha_i) in zip(q_arr, UR5E_STANDARD_DH):
        T = T @ dh_standard_matrix(float(theta_i), d_i, a_i, alpha_i)
        if return_all:
            frames.append(T.copy())
    return frames if return_all else T


def sample_workspace_vectorized(n_samples: int = 8000, seed: int = 0) -> np.ndarray:
    """向量化批量计算 N 组随机关节角下的 UR5e 末端三维坐标 (N, 3)，毫秒级完成"""
    rng = np.random.default_rng(seed)
    q = rng.uniform(-np.pi, np.pi, size=(n_samples, 6))

    T = np.broadcast_to(np.eye(4), (n_samples, 4, 4)).copy()
    for i, (d_i, a_i, alpha_i) in enumerate(UR5E_STANDARD_DH):
        ct, st = np.cos(q[:, i]), np.sin(q[:, i])
        ca, sa = np.cos(alpha_i), np.sin(alpha_i)
        zeros = np.zeros(n_samples)
        ones = np.ones(n_samples)
        Ai = np.stack(
            [
                np.stack([ct, -st * ca, st * sa, a_i * ct], axis=-1),
                np.stack([st, ct * ca, -ct * sa, a_i * st], axis=-1),
                np.stack([zeros, np.full(n_samples, sa), np.full(n_samples, ca), np.full(n_samples, d_i)], axis=-1),
                np.stack([zeros, zeros, zeros, ones], axis=-1),
            ],
            axis=1,
        )
        T = T @ Ai
    return T[:, :3, 3]


# ============================================================================
# 主流程：解析校验 → Standard vs Modified 踩坑实测 → 工作空间与多姿态可视化
# ============================================================================


def main() -> None:
    print("=" * 74)
    print("Phase 2 - 02: 标准 DH 参数法正运动学与可达工作空间分析 (UR5e)")
    print("=" * 74)

    # 1. 零位构型精确解析验证
    T_zero = ur5e_fk_dh(np.zeros(6))
    expected_p0 = np.array([-0.4250 - 0.3922, -0.1333 - 0.0996, 0.1625 - 0.0997])
    expected_R0 = rot_x(np.pi / 2)
    assert is_rotation_matrix(T_zero[:3, :3])
    assert np.allclose(T_zero[:3, 3], expected_p0, atol=1e-12)
    assert np.allclose(T_zero[:3, :3], expected_R0, atol=1e-12)
    print("\n[1] 零位构型 (q = 0) 理论解析校验:")
    print(f"  ✓ 末端零位坐标 p(0) = {np.round(T_zero[:3, 3], 4)} m")

    # 2. 与 mini_ur5e.urdf 树正运动学对齐校验
    from importlib.util import module_from_spec, spec_from_file_location

    p01_path = Path(__file__).resolve().parent / "01-urdf-mjcf-parser.py"
    spec = spec_from_file_location("parser01", p01_path)
    mod01 = module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["parser01"] = mod01
    spec.loader.exec_module(mod01)  # type: ignore[union-attr]
    urdf_tree = mod01.parse_urdf(Path(__file__).resolve().parent / "mini_ur5e.urdf")

    rng = np.random.default_rng(7)
    for _ in range(30):
        q_test = rng.uniform(-np.pi, np.pi, size=6)
        T_dh = ur5e_fk_dh(q_test)
        T_urdf = urdf_tree.forward_kinematics(np.concatenate([q_test, [0.0, 0.0]]))["ee_flange"]
        assert np.allclose(T_dh, T_urdf, atol=1e-12)
    print("  ✓ 与 `mini_ur5e.urdf` 运动学树 30 组随机角交叉校验完全一致 (误差 < 1e-12)")

    # 3. 踩坑复现：误把标准 DH 参数填进 Modified DH 公式
    q_sample = np.array([0.4, -1.1, 1.3, -0.7, -1.57, 0.2])
    T_right = ur5e_fk_dh(q_sample)
    T_wrong = np.eye(4)
    for th, (d_i, a_i, al_i) in zip(q_sample, UR5E_STANDARD_DH):
        T_wrong = T_wrong @ dh_modified_matrix_wrong_demo(th, d_i, a_i, al_i)
    pos_mistake = np.linalg.norm(T_right[:3, 3] - T_wrong[:3, 3])
    rot_mistake = np.degrees(rotation_angle_between(T_right[:3, :3], T_wrong[:3, :3]))
    assert pos_mistake > 0.25
    print("\n[2] 工业界头号踩坑实证 (Standard DH 参数误用 Modified DH 公式):")
    print(f"  ⚠️ 末端位置算错高达: {pos_mistake * 100:.1f} cm! 姿态算错: {rot_mistake:.1f} deg!")

    # 4. 蒙特卡洛工作空间采样与向量化一致性校验
    ee_cloud = sample_workspace_vectorized(n_samples=10000, seed=123)
    q_first = np.random.default_rng(123).uniform(-np.pi, np.pi, size=(10000, 6))[0]
    assert np.allclose(ee_cloud[0], ur5e_fk_dh(q_first)[:3, 3], atol=1e-14)
    shoulder_origin = np.array([0.0, 0.0, 0.1625])
    radial_dist = np.linalg.norm(ee_cloud - shoulder_origin, axis=1)
    max_reach = float(radial_dist.max())
    link_sum_bound = 0.4250 + 0.3922 + 0.1333 + 0.0997 + 0.0996
    assert 0.92 < max_reach < link_sum_bound
    print("\n[3] 蒙特卡洛工作空间采样 (N = 10,000):")
    print(f"  ✓ 实测肩心最大法兰半径: {max_reach:.4f} m (腕心标称工作半径 ~0.85 m, 连杆三角不等式上界 {link_sum_bound:.4f} m)")

    # 5. 三合一可视化图表
    fig = plt.figure(figsize=(15.5, 5.2))

    # 子图 1：多构型 3D 连杆与全 DH 中间坐标系
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    pose_set = [
        ("Ready", [0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0], "#2c3e50", 1.0),
        ("Reach Forward", [0.2, -0.55, 0.75, -1.77, -np.pi / 2, 0.0], "#2980b9", 0.75),
        ("Side Sweep", [-1.2, -1.3, 1.4, -1.6, -np.pi / 2, 0.5], "#27ae60", 0.75),
    ]
    for label, q_p, col, alpha in pose_set:
        frames = ur5e_fk_dh(q_p, return_all=True)
        origins = np.array([F[:3, 3] for F in frames])
        ax1.plot(origins[:, 0], origins[:, 1], origins[:, 2], "-o", color=col, lw=2.8, ms=4.5, alpha=alpha, label=label)
        if label == "Ready":
            for k, Fk in enumerate(frames):
                draw_frame(ax1, Fk, label=f"F{k}" if k in (0, 3, 6) else "", length=0.075, lw=1.6)
        else:
            draw_frame(ax1, frames[-1], length=0.07, lw=1.5, alpha=alpha)

    ax1.set_title("UR5e Multi-Pose & DH Frames {0}..{6}", fontsize=11)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=8)
    ax1.view_init(elev=23, azim=35)
    set_axes_equal(ax1, np.array([[-0.85, -0.85, -0.2], [0.85, 0.85, 1.0]]), margin=0.02)

    # 子图 2：X-Z 纵截面可达工作空间点云 (|Y| < 0.08m)
    ax2 = fig.add_subplot(1, 3, 2)
    mask_xz = np.abs(ee_cloud[:, 1]) < 0.08
    sc2 = ax2.scatter(
        ee_cloud[mask_xz, 0],
        ee_cloud[mask_xz, 2],
        c=radial_dist[mask_xz],
        cmap="viridis",
        s=6,
        alpha=0.65,
    )
    ax2.plot(0.0, 0.1625, "r*", ms=12, label="Shoulder Center (0, 0.1625)")
    ax2.set_aspect("equal")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Z (m)")
    ax2.set_title("Workspace X-Z Cross Section (|Y| < 0.08 m)", fontsize=11)
    ax2.legend(loc="lower right", fontsize=8)
    plt.colorbar(sc2, ax=ax2, fraction=0.046, pad=0.04, label="Radius from Shoulder (m)")

    # 子图 3：X-Y 俯视投影包络
    ax3 = fig.add_subplot(1, 3, 3)
    sc3 = ax3.scatter(ee_cloud[::2, 0], ee_cloud[::2, 1], c=ee_cloud[::2, 2], cmap="plasma", s=3, alpha=0.45)
    theta_c = np.linspace(0, 2 * np.pi, 200)
    ax3.plot(0.85 * np.cos(theta_c), 0.85 * np.sin(theta_c), "k--", lw=1.3, label="Nominal 0.85 m Radius")
    ax3.set_aspect("equal")
    ax3.grid(True, ls="--", alpha=0.35)
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Y (m)")
    ax3.set_title("Workspace Top-Down X-Y Projection", fontsize=11)
    ax3.legend(loc="lower right", fontsize=8)
    plt.colorbar(sc3, ax=ax3, fraction=0.046, pad=0.04, label="Height Z (m)")

    fig.tight_layout()
    save_fig(fig, phase=2, filename="02_dh_fk_workspace.png")

    print("\n" + "=" * 74)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 74)
    print("Q1: 区分「可达工作空间 (Reachable Workspace)」与「灵巧工作空间 (Dexterous Workspace)」？")
    print("A1: 可达工作空间是末端至少能以某一种姿态触及的 3D 点集；灵巧工作空间是末端能以任意 3D 姿态")
    print("    (全 SO(3)) 触及的子集——越靠近外球面边界，肘部被迫完全伸直，姿态调节余度急剧萎缩。")
    print("\nQ2: 为什么真实出厂的 UR5e 控制器内部还需要存一份 `dh_delta` 标定补偿表？")
    print("A2: 机械加工与减速器装配存在微米~毫弧度级公差，尤其是第 2、3、4 平行轴之间哪怕倾斜 0.02°，")
    print("    标准 DH 公垂线交点就会飘到数米之外！因此高精度手眼视觉抓取常改用连续的 PoE 模型做真机标定。")


if __name__ == "__main__":
    main()
