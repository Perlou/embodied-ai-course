"""
04-homogeneous-se3.py
=====================
Phase 1 - 第 4 讲：SE(3) 齐次变换矩阵、左乘/右乘与相机→基座抓取变换链实战

学习目标：
    1. 理解齐次坐标 [x, y, z, 1]^T 如何把仿射刚体变换 p' = R p + t 统一为 4x4 矩阵乘法
    2. 从零实现 SE(3) 解析求逆，并与通用 np.linalg.inv 对比数值精度、群结构保持性与运行速度
    3. 掌握左乘（父系/世界系增量 ΔT · T）与右乘（本体系/夹爪系增量 T · ΔT）的几何差异
    4. 完整解算经典具身操作链路：“世界系 + 机械臂基座 + 桌面相机 + 视觉检测水杯 + 预抓取偏移”

运行方式（仓库根目录）：
    ./venv/bin/python src/phase-1-spatial-math/04-homogeneous-se3.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.transforms import (
    euler_to_matrix,
    inv_se3,
    is_rotation_matrix,
    make_se3,
    rot_x,
    rot_y,
    rot_z,
    transform_points,
)
from src.utils.viz_3d import (
    draw_frame,
    draw_line,
    draw_point,
    save_fig,
    set_axes_equal,
)
import matplotlib.pyplot as plt


# ============================================================================
# 第二部分辅助函数：从零实现 SE(3) 核心算子与相机坐标系构造
# ============================================================================


def make_se3_scratch(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """从零构造 4x4 齐次变换矩阵 T = [[R, t], [0, 0, 0, 1]] ∈ SE(3)"""
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(t, dtype=float)
    return T


def inv_se3_scratch(T: np.ndarray) -> np.ndarray:
    """
    从零实现 SE(3) 闭式解析求逆：
        [ R   t ]^-1   [ R^T   -R^T t ]
        [ 0^T 1 ]    = [ 0^T      1   ]
    无需高斯消元 / LU 分解，仅需一次矩阵转置与一次 3x3 矩阵乘向量！
    """
    R = T[:3, :3]
    t = T[:3, 3]
    T_inv = np.eye(4, dtype=float)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -(R.T @ t)
    return T_inv


def is_valid_se3(T: np.ndarray, tol: float = 1e-6) -> bool:
    """检查 4x4 矩阵是否严格属于特殊欧氏群 SE(3)"""
    if T.shape != (4, 4):
        return False
    bottom_ok = np.allclose(T[3, :], [0.0, 0.0, 0.0, 1.0], atol=tol)
    return bool(bottom_ok and is_rotation_matrix(T[:3, :3], tol=tol))


def build_lookat_camera_se3(cam_pos_w: np.ndarray, target_w: np.ndarray) -> np.ndarray:
    """构造 OpenCV 约定桌面相机外参 T_world_cam（+Z 朝向目标，+X 向右，+Y 向下）"""
    z_axis = target_w - cam_pos_w
    z_axis = z_axis / np.linalg.norm(z_axis)
    world_up = np.array([0.0, 0.0, 1.0])
    x_axis = np.cross(z_axis, world_up)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    return make_se3_scratch(np.column_stack([x_axis, y_axis, z_axis]), cam_pos_w)


# ============================================================================
# 主流程：四段式教学演示
# ============================================================================


def main() -> None:
    print("=" * 72)
    print("Phase 1 - 04：SE(3) 齐次变换、左乘/右乘与相机→基座抓取变换链实战")
    print("=" * 72)

    # ------------------------------------------------------------------------
    # ① 概念引入
    # ------------------------------------------------------------------------
    print("\n【一、概念引入】")
    print("  三维刚体变换 p' = R p + t 含有加法项，无法直接用 3x3 矩阵连乘复合多级关节与外参。")
    print("  引入齐次坐标 [x, y, z, 1]^T 后，任意复杂的空间链路都化简为 4x4 矩阵乘法，并严格遵循下标消去法则：")
    print("      ^base T_mug = ^base T_world · ^world T_cam · ^cam T_mug")

    # ------------------------------------------------------------------------
    # ② 从零实现与数值断言验证
    # ------------------------------------------------------------------------
    print("\n【二、从零实现与数值断言验证】")

    # 2.1 齐次坐标对“空间位置点 (w=1)”与“自由方向向量 (w=0)”的统一作用
    R_ab = euler_to_matrix(np.radians([15.0, -25.0, 40.0]))
    t_ab = np.array([0.45, -0.20, 0.30])
    T_ab = make_se3_scratch(R_ab, t_ab)
    assert is_valid_se3(T_ab) and np.allclose(T_ab, make_se3(R_ab, t_ab), atol=1e-12)

    pt_b = np.array([0.10, 0.20, 0.05])
    vec_b = np.array([0.0, 0.0, 1.0])  # 例如物体表面法向

    pt_a_homo = T_ab @ np.append(pt_b, 1.0)    # w=1：同时经历旋转与平移
    vec_a_homo = T_ab @ np.append(vec_b, 0.0)  # w=0：自动屏蔽平移项 t_ab！

    assert np.allclose(pt_a_homo[:3], R_ab @ pt_b + t_ab, atol=1e-12) and pt_a_homo[3] == 1.0
    assert np.allclose(vec_a_homo[:3], R_ab @ vec_b, atol=1e-12) and vec_a_homo[3] == 0.0
    assert np.allclose(pt_a_homo[:3], transform_points(T_ab, pt_b), atol=1e-12)
    print("  1) 齐次坐标点 (w=1) 与自由向量 (w=0) 变换语义验证通过")

    # 2.2 解析求逆 vs np.linalg.inv 精度、底行结构保真与速度基准测试
    rng = np.random.default_rng(123)
    n_bench = 5000
    test_matrices = [
        make_se3_scratch(euler_to_matrix(rng.uniform(-np.pi, np.pi, size=3)), rng.uniform(-10.0, 10.0, size=3))
        for _ in range(n_bench)
    ]

    t0 = time.perf_counter()
    inv_analytical_list = [inv_se3_scratch(T) for T in test_matrices]
    dt_analytical = time.perf_counter() - t0

    t0 = time.perf_counter()
    inv_linalg_list = [np.linalg.inv(T) for T in test_matrices]
    dt_linalg = time.perf_counter() - t0

    err_analytical = max(np.linalg.norm(T @ Ti - np.eye(4)) for T, Ti in zip(test_matrices, inv_analytical_list))
    err_linalg = max(np.linalg.norm(T @ Ti - np.eye(4)) for T, Ti in zip(test_matrices, inv_linalg_list))
    bottom_exact_ana = all(np.array_equal(Ti[3, :], [0.0, 0.0, 0.0, 1.0]) for Ti in inv_analytical_list)

    assert bottom_exact_ana, "解析求逆底行必须绝对精确为 [0, 0, 0, 1]"
    assert np.allclose(inv_analytical_list[0], inv_se3(test_matrices[0]), atol=1e-12)
    assert np.allclose(inv_analytical_list[0], inv_linalg_list[0], atol=1e-11)
    print(
        f"  2) 求逆基准对比 ({n_bench} 次): "
        f"解析求逆耗时 {dt_analytical * 1000:.2f} ms (最大残差 {err_analytical:.2e}, 底行严格保真={bottom_exact_ana}) vs "
        f"np.linalg.inv 耗时 {dt_linalg * 1000:.2f} ms (最大残差 {err_linalg:.2e})"
    )

    # 2.3 左乘（父系增量）vs 右乘（本体系增量）几何对比
    # 当前夹爪位姿 T_we：位于世界系 [0.40, 0.15, 0.30]，绕 Y 轴前倾 +55°（夹爪自身 +Z 斜向前下方或斜向前上方）
    T_we = make_se3_scratch(rot_y(np.radians(55.0)), [0.40, 0.15, 0.30])
    Delta_trans_z = make_se3_scratch(np.eye(3), [0.0, 0.0, 0.22])  # 沿 Z 方向移动 +22 cm

    # 左乘：在父坐标系 {world} 下施加变换 -> 沿【世界系 +Z】竖直上抬 22 cm（姿态不变）
    T_left_lift = Delta_trans_z @ T_we
    # 右乘：在本体系 {ee} 下施加变换 -> 沿【夹爪自身 +Z 朝向】斜向推进 22 cm
    T_right_advance = T_we @ Delta_trans_z

    assert np.allclose(T_left_lift[:3, 3] - T_we[:3, 3], [0.0, 0.0, 0.22], atol=1e-12)
    assert np.allclose(T_right_advance[:3, 3] - T_we[:3, 3], 0.22 * T_we[:3, 2], atol=1e-12)

    # 再看纯旋转增量：左乘绕世界原点公转（位置改变！），右乘绕夹爪腕部原地自转（位置不变！）
    Delta_rot_z = make_se3_scratch(rot_z(np.radians(45.0)), [0.0, 0.0, 0.0])
    T_left_orbit = Delta_rot_z @ T_we
    T_right_spin = T_we @ Delta_rot_z
    assert not np.allclose(T_left_orbit[:3, 3], T_we[:3, 3]), "左乘纯旋转会导致物体绕世界系原点公转，位置改变！"
    assert np.allclose(T_right_spin[:3, 3], T_we[:3, 3], atol=1e-12), "右乘纯旋转使夹爪原地自转，原点位置严格不变！"

    print("  3) 左乘 vs 右乘几何验证通过：")
    print(f"     • 初始夹爪位置      : {np.round(T_we[:3, 3], 3)} m")
    print(f"     • 左乘 ΔTz · T_we   : {np.round(T_left_lift[:3, 3], 3)} m  (沿世界 Z 轴竖直抬升)")
    print(f"     • 右乘 T_we · ΔTz   : {np.round(T_right_advance[:3, 3], 3)} m  (沿夹爪自身 Z 轴前推)")

    # 2.4 经典具身抓取场景完整变换链解算
    # 已知外参与安装标定：
    T_world_base = make_se3_scratch(rot_z(np.radians(12.0)), [-0.05, -0.18, 0.05])
    T_world_cam = build_lookat_camera_se3(
        cam_pos_w=np.array([0.92, -0.38, 0.82]),
        target_w=np.array([0.52, 0.06, 0.24]),
    )

    # 真实世界中的水杯位姿（仅用于合成模拟相机观测并做最终真值校验）
    T_world_mug_gt = make_se3_scratch(rot_z(np.radians(35.0)), [0.54, 0.08, 0.20])
    # 视觉感知模型（如 FoundationPose）在相机坐标系 {cam} 下检测到的水杯 6D 位姿 ^cam T_mug：
    T_cam_mug_obs = inv_se3_scratch(T_world_cam) @ T_world_mug_gt

    # 抓取规划：定义相对于水杯本体 {mug} 的抓取位姿 ^mug T_grasp
    # 夹爪从水杯上方俯冲抓取（绕 X 翻转 180° 使夹爪 +Z 竖直向下对准杯口，高度位于杯心上方 +6cm）
    T_mug_grasp = make_se3_scratch(rot_x(np.pi) @ rot_z(np.radians(-20.0)), [0.0, 0.0, 0.06])
    # 预抓取位姿（Pre-Grasp）：在夹爪【自身局部坐标系】下沿接近轴反方向 (-Z) 退后 14 cm，避免扫倒水杯！
    T_grasp_pregrasp = make_se3_scratch(np.eye(3), [0.0, 0.0, -0.14])
    T_mug_pregrasp = T_mug_grasp @ T_grasp_pregrasp  # 右乘本体系偏移！

    # ---------------- 核心解算：下标消去法则求机械臂基座系下的目标位姿 ----------------
    # ^base T_mug = (^world T_base)^-1 · ^world T_cam · ^cam T_mug
    T_base_world = inv_se3_scratch(T_world_base)
    T_base_mug = T_base_world @ T_world_cam @ T_cam_mug_obs
    T_base_pregrasp = T_base_mug @ T_mug_pregrasp
    T_base_grasp = T_base_mug @ T_mug_grasp

    # 闭环精度断言验证
    T_world_grasp_solved = T_world_base @ T_base_grasp
    T_world_pregrasp_solved = T_world_base @ T_base_pregrasp
    assert is_valid_se3(T_base_mug) and is_valid_se3(T_base_pregrasp) and is_valid_se3(T_base_grasp)
    assert np.allclose(T_world_base @ T_base_mug, T_world_mug_gt, atol=1e-12)

    # 验证从 pregrasp 到 grasp 的位移方向严格平行于夹爪自身 +Z 接近轴，且距离恰好为 0.14 m
    approach_vec_w = T_world_grasp_solved[:3, 3] - T_world_pregrasp_solved[:3, 3]
    assert np.allclose(approach_vec_w, 0.14 * T_world_grasp_solved[:3, 2], atol=1e-12)

    print("\n  4) 相机→基座抓取变换链解算成功（供机械臂运动学求解器直接调用）：")
    print(f"     • 相机观测水杯位置 ^cam t_mug       : {np.round(T_cam_mug_obs[:3, 3], 4)} m")
    print(f"     • 基座系水杯位置   ^base t_mug      : {np.round(T_base_mug[:3, 3], 4)} m")
    print(f"     • 基座系预抓取位置 ^base t_pregrasp : {np.round(T_base_pregrasp[:3, 3], 4)} m")
    print(f"     • 基座系最终抓取位 ^base t_grasp    : {np.round(T_base_grasp[:3, 3], 4)} m")

    # ------------------------------------------------------------------------
    # ③ 无头可视化保存至 outputs/phase-1/
    # ------------------------------------------------------------------------
    print("\n【三、生成三维场景可视化图像】")
    fig = plt.figure(figsize=(14.8, 6.2))

    # 子图 1：左乘（世界系增量）vs 右乘（本体系增量）几何对比
    ax1 = fig.add_subplot(121, projection="3d")
    draw_frame(ax1, np.eye(4), label="{world}", length=0.12, lw=2.0)
    draw_frame(ax1, T_we, label="Initial T_we", length=0.11, lw=2.5)
    draw_frame(ax1, T_left_lift, label="Left: dT @ T_we\n(World +Z Lift)", length=0.10, lw=2.0)
    draw_frame(ax1, T_right_advance, label="Right: T_we @ dT\n(Body +Z Advance)", length=0.10, lw=2.0)

    p0 = T_we[:3, 3]
    p_left = T_left_lift[:3, 3]
    p_right = T_right_advance[:3, 3]
    ax1.quiver(
        *p0,
        *(p_left - p0),
        color="#2980b9",
        lw=2.6,
        arrow_length_ratio=0.18,
        label="Left-Mul: World +Z (+0.22m)",
    )
    ax1.quiver(
        *p0,
        *(p_right - p0),
        color="#e67e22",
        lw=2.6,
        arrow_length_ratio=0.18,
        label="Right-Mul: Gripper +Z (+0.22m)",
    )
    ax1.set_title("Left-Multiply (World Delta) vs Right-Multiply (Body Delta)", fontsize=10.8)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=8.2)
    set_axes_equal(ax1, np.vstack([np.zeros(3), p0, p_left, p_right]), margin=0.12)
    ax1.view_init(elev=22, azim=-55)

    # 子图 2：完整具身抓取变换链 3D 场景
    ax2 = fig.add_subplot(122, projection="3d")
    draw_frame(ax2, np.eye(4), label="{world}", length=0.11, lw=1.8)
    draw_frame(ax2, T_world_base, label="{base}", length=0.13, lw=2.4)
    draw_frame(ax2, T_world_cam, label="{cam}", length=0.12, lw=2.2)
    draw_frame(ax2, T_world_mug_gt, label="{mug}", length=0.09, lw=2.0)
    draw_frame(ax2, T_world_pregrasp_solved, label="{pregrasp}", length=0.09, lw=2.0, alpha=0.85)
    draw_frame(ax2, T_world_grasp_solved, label="{grasp}", length=0.09, lw=2.3)

    # 绘制水杯圆柱体轮廓（在 {mug} 本体系采样后用 SE(3) 变换到 {world}！）
    th_cyl = np.linspace(0.0, 2.0 * np.pi, 36)
    r_mug, h_mug = 0.042, 0.055
    circle_xy = np.column_stack([r_mug * np.cos(th_cyl), r_mug * np.sin(th_cyl)])
    bot_ring_w = transform_points(T_world_mug_gt, np.column_stack([circle_xy, np.full_like(th_cyl, -h_mug)]))
    top_ring_w = transform_points(T_world_mug_gt, np.column_stack([circle_xy, np.full_like(th_cyl, +h_mug)]))
    ax2.plot(bot_ring_w[:, 0], bot_ring_w[:, 1], bot_ring_w[:, 2], color="#d35400", lw=1.8)
    ax2.plot(top_ring_w[:, 0], top_ring_w[:, 1], top_ring_w[:, 2], color="#e67e22", lw=2.2, label="Detected Mug")
    for idx in range(0, 36, 6):
        draw_line(ax2, bot_ring_w[idx], top_ring_w[idx], color="#e67e22", lw=1.0, ls="-")

    # 相机观测视线、基座到抓取位链路、预抓取推进箭头
    draw_line(ax2, T_world_cam[:3, 3], T_world_mug_gt[:3, 3], color="#8e44ad", lw=1.6, ls="-.")
    draw_line(ax2, T_world_base[:3, 3], T_world_pregrasp_solved[:3, 3], color="#16a085", lw=1.5, ls="--")
    ax2.quiver(
        *T_world_pregrasp_solved[:3, 3],
        *approach_vec_w,
        color="#c0392b",
        lw=2.5,
        arrow_length_ratio=0.22,
        label="Pre-Grasp -> Grasp (+14cm Body Z)",
    )
    draw_point(ax2, T_world_mug_gt[:3, 3], color="#d35400", size=35)

    ax2.set_title("Embodied Grasp Chain: Camera -> World -> Base -> Pre-Grasp", fontsize=10.8)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("Z (m)")
    ax2.legend(loc="upper left", fontsize=8.0)
    scene_pts = np.vstack(
        [
            np.zeros(3),
            T_world_base[:3, 3],
            T_world_cam[:3, 3],
            T_world_mug_gt[:3, 3],
            T_world_pregrasp_solved[:3, 3],
        ]
    )
    set_axes_equal(ax2, scene_pts, margin=0.10)
    ax2.view_init(elev=25, azim=-50)

    fig.suptitle("Phase 1 - 04: SE(3) Homogeneous Transforms & Robotic Grasp Chain", fontsize=13, fontweight="bold")
    save_fig(fig, 1, "04_se3_left_right_and_grasp_chain.png")

    # ------------------------------------------------------------------------
    # ④ 练习与思考题（含详细参考答案）
    # ------------------------------------------------------------------------
    print("\n【四、练习与思考题（见源码末尾详细解答）】")
    print("  思考题 1：为什么不能把 SE(3) 齐次矩阵的逆直接写成 [[R^T, -t], [0, 1]]？少乘的 R^T 物理意义是什么？")
    print("  思考题 2：若相机安装在机械臂手腕上（Eye-in-Hand 眼在手上），求 ^base T_mug 的变换链公式应该怎么写？")
    print("  思考题 3：在模仿学习（如 Diffusion Policy）中，策略输出本体系增量右乘动作 vs 基座系增量动作各有什么优劣？")
    print("=" * 72)


# ============================================================================
# 练习与思考题参考答案
# ============================================================================
#
# 【思考题 1 参考答案】
#   正向变换 ^A T_B 表示 p_A = R_AB p_B + t_AB，其中平移向量 t_AB 是在【坐标系 A】下度量的！
#   反解 p_B 时，先把等式两边同减 t_AB，再左乘 R_AB^T：
#       p_B = R_AB^T (p_A - t_AB) = R_AB^T p_A + (-R_AB^T t_AB)
#   可见，逆变换的平移项必须是 -R_AB^T t_AB：R_AB^T 的物理作用正是把原本在 A 系下表达的原点偏移向量
#   旋转投影回 B 系坐标轴下表达。如果直接写 -t_AB，就犯了“把 A 系的向量和 B 系的向量直接相加”的参考系混用错误！
#
# 【思考题 2 参考答案】
#   眼在手上（Eye-in-Hand）场景下，腕部相机固连在末端连杆 {ee} 上：
#   - 正运动学 (FK) 实时给出末端在基座系下的位姿 ^base T_ee(q)；
#   - 手眼标定给出静态外参 ^ee T_wrist_cam；
#   - 视觉检测给出 ^wrist_cam T_mug。
#   利用下标消去法则直接从左向右消去中间坐标系，连求逆都不需要：
#       ^base T_mug = ^base T_ee(q) · ^ee T_wrist_cam · ^wrist_cam T_mug
#
# 【思考题 3 参考答案】
#   - 本体系增量动作（T_next = T_curr · ΔT_body，即 Gripper-centric / End-Effector Frame Delta）：
#     具备对基座/相机全局旋转的天然不变性——无论物体朝向哪边，只要局部视觉看到的夹爪与杯把相对关系相同，
#     “沿夹爪前方推进 2cm”的动作数值完全一致，样本效率与空间泛化能力通常更强（UMI 等系统广泛采用）。
#   - 基座系/世界系动作（如竖直抬升、绝对工作空间边界裁剪）：与重力方向（世界 -Z）对齐的操作（如端平装满水的水杯）
#     在世界系下表达更直接。现代具身策略常根据传感器形态（腕部相机 vs 第三人称固定相机）选择对齐的动作参考系。
# ============================================================================


if __name__ == "__main__":
    main()
