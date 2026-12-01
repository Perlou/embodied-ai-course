"""
01-3d-vectors-frames.py
=======================
Phase 1 - 第 1 讲：三维向量运算、右手定则与局部参考坐标系

学习目标：
    1. 理解三维空间点积、叉积与反对称矩阵 [ω]x 的几何意义及手写实现
    2. 掌握右手坐标系判定准则（RGB = XYZ，X × Y = Z，det(R) = +1）
    3. 学会从物理方向向量（如相机视线 Look-At）通过叉积正交化构建局部参考系
    4. 理解“同一个物理点在不同坐标系（世界系、基座系、桌面系、相机系）下具有不同数值坐标”

运行方式（仓库根目录）：
    ./venv/bin/python src/phase-1-spatial-math/01-3d-vectors-frames.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# 将仓库根目录加入 sys.path，确保零配置导入 src.utils
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.transforms import (
    is_rotation_matrix,
    make_se3,
    rot_z,
    skew,
    vee,
)
from src.utils.viz_3d import (
    AXIS_COLORS,
    draw_frame,
    draw_line,
    draw_point,
    new_3d_axes,
    save_fig,
    set_axes_equal,
)
import matplotlib.pyplot as plt


# ============================================================================
# 第二部分辅助函数：从零实现向量运算与坐标系构建
# ============================================================================


def dot_scratch(a: np.ndarray, b: np.ndarray) -> float:
    """从零实现三维向量点积：a · b = ax*bx + ay*by + az*bz"""
    return float(a[0] * b[0] + a[1] * b[1] + a[2] * b[2])


def cross_scratch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """从零实现三维向量叉积：a × b（遵循右手螺旋定则）"""
    return np.array(
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ],
        dtype=float,
    )


def skew_scratch(w: np.ndarray) -> np.ndarray:
    """从零构造 3x3 反对称矩阵 [w]x，使得 [w]x @ v == w × v"""
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array(
        [
            [0.0, -wz, wy],
            [wz, 0.0, -wx],
            [-wy, wx, 0.0],
        ],
        dtype=float,
    )


def is_right_handed_basis(x_axis: np.ndarray, y_axis: np.ndarray, z_axis: np.ndarray, tol: float = 1e-6) -> bool:
    """
    检查三根轴是否构成合法的右手单位正交基：
        1. 每根轴均为单位向量
        2. 两两正交
        3. 满足右手定则：x × y = z（等价于 det([x, y, z]) = +1）
    """
    R = np.column_stack([x_axis, y_axis, z_axis])
    ortho_ok = np.allclose(R.T @ R, np.eye(3), atol=tol)
    right_hand_ok = np.allclose(cross_scratch(x_axis, y_axis), z_axis, atol=tol) and (
        abs(np.linalg.det(R) - 1.0) < tol
    )
    return bool(ortho_ok and right_hand_ok)


def build_opencv_camera_frame(cam_pos_w: np.ndarray, target_pos_w: np.ndarray, world_up: np.ndarray) -> np.ndarray:
    """
    用叉积与 Gram-Schmidt 正交化构造 OpenCV 约定相机坐标系 {cam} 在 {world} 中的位姿 T_world_cam：
        - OpenCV 相机系约定：+Z 沿光轴朝前指向目标，+X 朝画面右侧，+Y 朝画面下方
        - 验证右手定则：X(右) × Y(下) = Z(前)
    """
    forward = target_pos_w - cam_pos_w
    z_cam = forward / np.linalg.norm(forward)  # +Z: 光轴朝向目标

    # 光轴 z_cam 与世界向上向量 world_up 叉乘得到相机右方向 +X
    right = cross_scratch(z_cam, world_up)
    if np.linalg.norm(right) < 1e-8:
        raise ValueError("相机光轴与 world_up 共线，无法唯一确定水平右方向，需指定备用参考轴！")
    x_cam = right / np.linalg.norm(right)

    # 右手定则闭合：X × Y = Z  =>  Y = Z × X（自然指向画面下方）
    y_cam = cross_scratch(z_cam, x_cam)
    y_cam = y_cam / np.linalg.norm(y_cam)

    R_wc = np.column_stack([x_cam, y_cam, z_cam])
    return make_se3(R_wc, cam_pos_w)


def world_to_local(R_wa: np.ndarray, t_wa: np.ndarray, p_w: np.ndarray) -> np.ndarray:
    """已知世界系坐标 p_w 及坐标系 {A} 在世界系下的位姿 (R_wa, t_wa)，求该点在 {A} 系下的坐标 p_a"""
    # p_w = R_wa @ p_a + t_wa  ==>  p_a = R_wa^T @ (p_w - t_wa)
    return R_wa.T @ (p_w - t_wa)


def local_to_world(R_wa: np.ndarray, t_wa: np.ndarray, p_a: np.ndarray) -> np.ndarray:
    """已知点在局部系 {A} 下的坐标 p_a，转换回世界系坐标 p_w"""
    return R_wa @ p_a + t_wa


# ============================================================================
# 主流程：四段式教学演示
# ============================================================================


def main() -> None:
    print("=" * 72)
    print("Phase 1 - 01：三维向量运算、右手定则与局部参考系")
    print("=" * 72)

    # ------------------------------------------------------------------------
    # ① 概念引入：为什么具身智能的数据必须绑定参考坐标系？
    # ------------------------------------------------------------------------
    print("\n【一、概念引入】")
    print("  在 CV/NLP 中，[0.5, 0.0, 0.3] 只是一个普通浮点数组；")
    print("  但在机器人系统中，脱离了参考坐标系 (Frame) 的三维坐标就像没有时区的时间戳。")
    print("  旋转矩阵 R_AB 的每一列，本质上就是子坐标系 {B} 的 X/Y/Z 单位轴在父系 {A} 中的方向向量。")

    # ------------------------------------------------------------------------
    # ② 从零实现与数值断言验证
    # ------------------------------------------------------------------------
    print("\n【二、从零实现与数值断言验证】")

    # 2.1 点积、叉积与反对称矩阵验证
    r_arm = np.array([0.35, 0.15, 0.10])   # 力臂向量 r (m)
    force = np.array([-4.0, 10.0, 6.0])    # 末端接触力 F (N)

    dp = dot_scratch(r_arm, force)
    cp = cross_scratch(r_arm, force)       # 力矩 τ = r × F (N·m)
    S_r = skew_scratch(r_arm)

    # 与 NumPy 及 src.utils.transforms 交叉校验
    assert np.isclose(dp, np.dot(r_arm, force), atol=1e-12), "点积实现与 np.dot 不一致"
    assert np.allclose(cp, np.cross(r_arm, force), atol=1e-12), "叉积实现与 np.cross 不一致"
    assert np.allclose(S_r, skew(r_arm), atol=1e-12), "反对称矩阵与 transforms.skew 不一致"
    assert np.allclose(S_r @ force, cp, atol=1e-12), "[r]x @ F 必须严格等于 r × F"
    assert np.allclose(S_r.T, -S_r, atol=1e-12), "反对称矩阵必须满足 S^T = -S"
    assert np.allclose(vee(S_r), r_arm, atol=1e-12), "vee([r]x) 必须还原原向量"

    # 验证叉积正交性与模长公式 ||a × b|| = ||a|| ||b|| sin(theta)
    assert abs(dot_scratch(cp, r_arm)) < 1e-12 and abs(dot_scratch(cp, force)) < 1e-12
    cos_theta = dp / (np.linalg.norm(r_arm) * np.linalg.norm(force))
    sin_theta = np.sqrt(max(0.0, 1.0 - cos_theta**2))
    expected_norm = np.linalg.norm(r_arm) * np.linalg.norm(force) * sin_theta
    assert np.isclose(np.linalg.norm(cp), expected_norm, atol=1e-12)

    print(f"  1) 点积验证通过: r · F = {dp:.4f} (夹角 θ = {np.degrees(np.arccos(cos_theta)):.2f}°)")
    print(f"  2) 叉积与反对称矩阵验证通过: τ = r × F = [r]x F = {np.round(cp, 4)} N·m")

    # 2.2 右手定则检查 vs 左手系反例
    ex, ey, ez = np.eye(3)
    assert is_right_handed_basis(ex, ey, ez), "标准基必须通过右手定则检查"
    assert np.allclose(cross_scratch(ey, ez), ex) and np.allclose(cross_scratch(ez, ex), ey)
    # 构造左手系反例（将 Z 轴反向，行列式变为 -1）
    assert not is_right_handed_basis(ex, ey, -ez), "左手系必须被右手定则检查拦截！"
    print("  3) 右手定则验证通过: X×Y=Z, Y×Z=X, Z×X=Y (左手反射系已被成功识别并拦截)")

    # 2.3 构建多局部参考系：{world}、{base}、{table}、{cam}
    T_world = np.eye(4)

    # 机械臂基座系 {base}：安装在世界系 [-0.05, -0.20, 0.05]，绕 Z 轴偏转 +20°
    R_wb = rot_z(np.radians(20.0))
    t_wb = np.array([-0.05, -0.20, 0.05])
    T_wb = make_se3(R_wb, t_wb)

    # 桌面局部系 {table}：桌面中心位于 [0.55, 0.05, 0.35]，与世界系轴向对齐
    R_wt = np.eye(3)
    t_wt = np.array([0.55, 0.05, 0.35])
    T_wt = make_se3(R_wt, t_wt)

    # 俯视相机系 {cam}（OpenCV 约定：+Z 朝向桌面目标，+X 朝右，+Y 朝下）
    cam_pos_w = np.array([0.92, -0.42, 0.88])
    look_target_w = np.array([0.55, 0.08, 0.42])
    T_wc = build_opencv_camera_frame(cam_pos_w, look_target_w, world_up=np.array([0.0, 0.0, 1.0]))
    R_wc, t_wc = T_wc[:3, :3], T_wc[:3, 3]

    assert is_rotation_matrix(R_wb) and is_rotation_matrix(R_wt) and is_rotation_matrix(R_wc)
    assert is_right_handed_basis(R_wc[:, 0], R_wc[:, 1], R_wc[:, 2])
    print("  4) 局部坐标系构建完成: {base}、{table}、{cam} 均满足 SO(3) 右手正交基约束")

    # 2.4 同一个物理目标点 P（桌上的苹果抓取点）在 4 个坐标系下的表示与互转闭环
    p_in_table = np.array([0.06, 0.10, 0.09])  # 苹果位于桌面中心前偏左上方 9cm 处
    p_in_world = local_to_world(R_wt, t_wt, p_in_table)
    p_in_base = world_to_local(R_wb, t_wb, p_in_world)
    p_in_cam = world_to_local(R_wc, t_wc, p_in_world)

    # 闭环还原断言：从任意局部坐标系转回世界系，结果必须完全一致
    assert np.allclose(local_to_world(R_wb, t_wb, p_in_base), p_in_world, atol=1e-12)
    assert np.allclose(local_to_world(R_wc, t_wc, p_in_cam), p_in_world, atol=1e-12)
    assert p_in_cam[2] > 0.0, "目标点位于相机前方，OpenCV 相机系下 Z 深度必须为正！"

    print("\n  同一个物理点 P 在四个不同坐标系下的坐标数值：")
    print(f"    • 桌面系 {{table}} : {np.round(p_in_table, 4)} m")
    print(f"    • 世界系 {{world}} : {np.round(p_in_world, 4)} m")
    print(f"    • 基座系 {{base}}  : {np.round(p_in_base, 4)} m")
    print(f"    • 相机系 {{cam}}   : {np.round(p_in_cam, 4)} m  (相机前方深度 Z_cam = {p_in_cam[2]:.3f} m)")

    # ------------------------------------------------------------------------
    # ③ 无头三维可视化并保存至 outputs/phase-1/
    # ------------------------------------------------------------------------
    print("\n【三、生成三维可视化图像】")
    fig = plt.figure(figsize=(14, 6.2))

    # 子图 1：向量点积投影、叉积法向与右手定则
    ax1 = fig.add_subplot(121, projection="3d")
    a_vec = np.array([0.85, 0.15, 0.10])
    b_vec = np.array([0.25, 0.80, 0.25])
    c_vec = cross_scratch(a_vec, b_vec)
    proj_b_on_a = (dot_scratch(a_vec, b_vec) / dot_scratch(a_vec, a_vec)) * a_vec
    origin = np.zeros(3)

    ax1.quiver(*origin, *a_vec, color=AXIS_COLORS[0], lw=2.5, arrow_length_ratio=0.12, label="Vector a")
    ax1.quiver(*origin, *b_vec, color=AXIS_COLORS[1], lw=2.5, arrow_length_ratio=0.12, label="Vector b")
    ax1.quiver(*origin, *c_vec, color=AXIS_COLORS[2], lw=2.5, arrow_length_ratio=0.12, label="a x b (Right-Hand Normal)")
    ax1.quiver(*origin, *proj_b_on_a, color="#f39c12", lw=2.2, arrow_length_ratio=0.15, label="Proj of b onto a")
    draw_line(ax1, b_vec, proj_b_on_a, color="#f39c12", lw=1.2, ls=":")
    ax1.set_title("Vector Dot Projection & Cross Product (a x b)", fontsize=11)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=8.5)
    set_axes_equal(ax1, np.vstack([origin, a_vec, b_vec, c_vec]), margin=0.12)
    ax1.view_init(elev=24, azim=-48)

    # 子图 2：多坐标系下的同一物理目标点
    ax2 = fig.add_subplot(122, projection="3d")
    draw_frame(ax2, T_world, label="{world}", length=0.15, lw=2.2)
    draw_frame(ax2, T_wb, label="{base}", length=0.15, lw=2.2)
    draw_frame(ax2, T_wt, label="{table}", length=0.15, lw=2.2)
    draw_frame(ax2, T_wc, label="{cam}", length=0.15, lw=2.2)

    # 绘制桌面线框示意
    tx, ty, tz = t_wt
    hw, hd = 0.22, 0.20
    corners = np.array(
        [
            [tx - hw, ty - hd, tz],
            [tx + hw, ty - hd, tz],
            [tx + hw, ty + hd, tz],
            [tx - hw, ty + hd, tz],
            [tx - hw, ty - hd, tz],
        ]
    )
    ax2.plot(corners[:, 0], corners[:, 1], corners[:, 2], color="#7f8c8d", lw=1.5, alpha=0.7, label="Table Surface")

    # 绘制物理目标点 P 及各坐标系原点指向 P 的观测射线
    draw_point(ax2, p_in_world, label="Target P", color="#8e44ad", size=65)
    draw_line(ax2, np.zeros(3), p_in_world, color="#34495e", lw=1.1, ls="--")
    draw_line(ax2, t_wb, p_in_world, color="#e67e22", lw=1.3, ls="--")
    draw_line(ax2, t_wt, p_in_world, color="#16a085", lw=1.3, ls="--")
    draw_line(ax2, t_wc, p_in_world, color="#8e44ad", lw=1.4, ls="-.")

    coord_summary = (
        f"Same Physical Point P:\n"
        f"  p_world = [{p_in_world[0]:.2f}, {p_in_world[1]:.2f}, {p_in_world[2]:.2f}]\n"
        f"  p_base  = [{p_in_base[0]:.2f}, {p_in_base[1]:.2f}, {p_in_base[2]:.2f}]\n"
        f"  p_table = [{p_in_table[0]:.2f}, {p_in_table[1]:.2f}, {p_in_table[2]:.2f}]\n"
        f"  p_cam   = [{p_in_cam[0]:.2f}, {p_in_cam[1]:.2f}, {p_in_cam[2]:.2f}]"
    )
    ax2.text2D(
        0.02,
        0.97,
        coord_summary,
        transform=ax2.transAxes,
        fontsize=8,
        verticalalignment="top",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#f8f9fa", edgecolor="#bdc3c7", alpha=0.9),
    )
    ax2.set_title("One Physical Point Across 4 Coordinate Frames", fontsize=11)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("Z (m)")
    all_pts = np.vstack([np.zeros(3), t_wb, t_wt, t_wc, p_in_world, corners])
    set_axes_equal(ax2, all_pts, margin=0.12)
    ax2.view_init(elev=25, azim=-52)

    fig.suptitle("Phase 1 - 01: 3D Vectors, Right-Hand Rule & Reference Frames", fontsize=13, fontweight="bold")
    save_fig(fig, 1, "01_vectors_and_frames.png")

    # ------------------------------------------------------------------------
    # ④ 练习与思考题（含详细参考答案）
    # ------------------------------------------------------------------------
    print("\n【四、练习与思考题（见源码末尾详细解答）】")
    print("  思考题 1：在 build_opencv_camera_frame 中，相机正垂直向下俯视桌面时会出现什么退化？如何工程防呆？")
    print("  思考题 2：为什么转换【空间位置点】需要 p_A = R_AB p_B + t_AB，而转换【表面法向量】只需 n_A = R_AB n_B？")
    print("  思考题 3：请利用反对称矩阵性质证明，刚体绕定点纯旋转时任意点的线速度 v = ω × r 必与位置矢径 r 垂直。")
    print("=" * 72)


# ============================================================================
# 练习与思考题参考答案
# ============================================================================
#
# 【思考题 1 参考答案】
#   当相机垂直向下俯视（即光轴 z_cam = [0, 0, -1]）时，z_cam 与 world_up = [0, 0, 1] 平行，
#   此时 cross(z_cam, world_up) = [0, 0, 0]，模长为 0，无法归一化得到唯一的相机右轴 x_cam
#   （几何直觉：低头垂直看地面时，“画面上方朝向东南西北哪个方向”都是合法的俯视）。
#   工程防呆方案：检测 ||z_cam × world_up|| < 1e-6 时，自动切换备用参考上方向（例如机械臂基座前方
#   fallback_up = [1, 0, 0]），使相机画面的“上方”对齐机器人正前方，这正是俯视抓取相机的标准安装约定。
#
# 【思考题 2 参考答案】
#   - 位置点 (Point) 度量的是“相对于坐标系原点的位移”，因此更换坐标系时既受轴方向旋转 R_AB 影响，
#     也必须加上两个原点之间的平移偏置 t_AB。
#   - 自由方向向量 (Free Vector，如法向量 n、速度方向、光线方向) 本质上是两个空间点之差 Δp = p2 - p1：
#     转换到 A 系时：Δp_A = (R_AB p2_B + t_AB) - (R_AB p1_B + t_AB) = R_AB (p2_B - p1_B) = R_AB Δp_B，
#     原点平移项 t_AB 被严格抵消！若误加 t_AB，法向量不仅长度改变，方向也会完全错误。
#
# 【思考题 3 参考答案】
#   设 v = ω × r = [ω]x r。考虑二次型 r · v = r^T [ω]x r（这是一个标量，转置等于自身）：
#       (r^T [ω]x r)^T = r^T [ω]x^T r = -r^T [ω]x r   （因为反对称矩阵满足 [ω]x^T = -[ω]x）
#   一个实数等于它自身的相反数，必有 r^T [ω]x r = 0，即 r · v = 0，故瞬时线速度 v 恒垂直于矢径 r。
# ============================================================================


if __name__ == "__main__":
    main()
