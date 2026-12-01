"""
07 - 无模型 6DoF 抓取位姿生成：对偶摩擦锥采样与夹爪三盒碰撞过滤 (6DoF Antipodal Grasp Sampling)
====================================================================================================

概念引入（里程碑项目 4 核心引擎 —— 无需 CAD 模型在杂乱障碍旁生成可执行 `SE(3)` 抓取位姿！）：
    为什么工业分拣和家庭服务机器人不能只用简单的“竖直向下 4DoF 俯视抓取”？
    因为一旦目标物紧贴着高耸盒壁或旁边立着水瓶，竖直向下的宽大夹爪掌心必然撞上旁边障碍物！

    无模型 6DoF 抓取生成（AnyGrasp / Contact-GraspNet 几何物理底座）分三步在三维空间直接搜索 `T_grasp ∈ SE(3)`：
      1. **Nguyen 对偶力闭合判据 (Antipodal Force-Closure)**：
         寻找目标点云上的点对 (p_1, p_2)，使连线轴 v_12 同时落在两侧摩擦圆锥内：`(-n_1)·v_12 >= cos(atan(μ))` 且 `n_2·v_12 >= cos(atan(μ))`；
      2. **SE(3) 切入角采样**：绕闭合轴 X_g = v_12 旋转不同接近角 γ，构造候选 6DoF 夹爪系 `T_grasp = [X_g, Y_g, Z_g; center]`；
      3. **全场景三盒碰撞过滤 + 指间咬合校验 (`filter_collision_free_grasp`)**：
         将桌面 + 邻近高墙障碍点云全部变换到夹爪局部系，剔除任何撞桌或撞墙的姿态，选出综合力闭合与净空最优的 6DoF 抓取！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.transforms import is_rotation_matrix, make_se3
from src.utils.viz_3d import save_fig, set_axes_equal

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从零实现 Nguyen 对偶摩擦锥判据、三盒碰撞过滤器与 6DoF 抓取打分器
# ============================================================================


def filter_collision_free_grasp(
    scene_pts: np.ndarray,
    obj_pts: np.ndarray,
    T_grasp: np.ndarray,
    open_width: float = 0.082,
    finger_thick: float = 0.012,
    finger_depth: float = 0.045,
    palm_depth: float = 0.045,
) -> tuple[bool, int]:
    """
    二指平行夹爪三盒碰撞检测 + 指间咬合点数验证：
      夹爪局部系约定（原点位于两指尖连线中心）：
        • +X 轴：两指张开/闭合连线方向；
        • +Y 轴：垂直于夹爪平面的厚度法向；
        • +Z 轴：夹爪前向接近方向 (Approach Vector，故指根与手掌位于 z < 0 一侧！)。
    """
    R, t = T_grasp[:3, :3], T_grasp[:3, 3]
    p_local = (scene_pts - t) @ R  # [N_scene, 3]
    x, y, z = p_local[:, 0], p_local[:, 1], p_local[:, 2]

    half_w = 0.5 * open_width
    in_y = np.abs(y) <= 0.016
    in_finger_z = (z >= -finger_depth) & (z <= 0.008)

    left_hit = np.any((x >= -half_w - finger_thick) & (x <= -half_w) & in_y & in_finger_z)
    right_hit = np.any((x >= half_w) & (x <= half_w + finger_thick) & in_y & in_finger_z)
    palm_hit = np.any(
        (np.abs(x) <= half_w + finger_thick) & (np.abs(y) <= 0.022) & (z < -finger_depth) & (z >= -finger_depth - palm_depth)
    )
    if left_hit or right_hit or palm_hit:
        return False, 0

    # 校验两指之间的咬合区域确实夹住了足够多的目标物体表面点
    obj_local = (obj_pts - t) @ R
    bite_mask = (np.abs(obj_local[:, 0]) < half_w * 0.92) & (np.abs(obj_local[:, 1]) < 0.016) & (obj_local[:, 2] >= -finger_depth * 0.85) & (obj_local[:, 2] <= 0.008)
    bite_count = int(np.sum(bite_mask))
    return bite_count >= 12, bite_count


def sample_antipodal_6dof_grasps(
    obj_pts: np.ndarray,
    obj_normals: np.ndarray,
    scene_pts: np.ndarray,
    friction_mu: float = 0.6,
    max_width: float = 0.078,
    n_pair_trials: int = 500,
    seed: int = 42,
) -> tuple[list[tuple[float, np.ndarray]], int, int]:
    """
    在目标物体点云表面执行对偶摩擦锥采样 + 多切入角碰撞过滤，返回按分数降序排列的 `(score, T_grasp)` 列表。
    同时统计通过摩擦锥检验但撞桌/撞墙被拒的数量 `n_collided`！
    """
    rng = np.random.default_rng(seed)
    cos_cone = float(np.cos(np.arctan(friction_mu)))
    n_obj = len(obj_pts)
    obj_com = obj_pts.mean(axis=0)

    valid_grasps: list[tuple[float, np.ndarray]] = []
    n_antipodal = 0
    n_collided = 0

    # 接近角候选：包含竖直向下及向各个侧上方倾斜 15°~55° 的灵巧避障切入角
    tilt_angles = np.linspace(-1.05, 1.05, 9)

    for _ in range(n_pair_trials):
        i, j = rng.choice(n_obj, size=2, replace=False)
        p1, p2 = obj_pts[i], obj_pts[j]
        n1, n2 = obj_normals[i], obj_normals[j]

        diff = p2 - p1
        dist = float(np.linalg.norm(diff))
        if dist < 0.020 or dist > max_width:
            continue
        x_axis = diff / dist  # 夹爪闭合轴 +X

        # Nguyen 对偶力闭合条件：连线同时位于两侧内法向摩擦圆锥内！
        align1 = float((-n1) @ x_axis)
        align2 = float((-n2) @ (-x_axis))
        if align1 < cos_cone or align2 < cos_cone:
            continue
        n_antipodal += 1

        grasp_center_base = 0.5 * (p1 + p2)
        # 构造正交参考基：先取与 x_axis 正交且尽可能朝下的向量作为基准接近轴 z0
        down_ref = np.array([0.0, 0.0, -1.0])
        if abs(float(x_axis @ down_ref)) > 0.95:
            down_ref = np.array([1.0, 0.0, 0.0])
        y0 = np.cross(down_ref, x_axis)
        y0 /= np.linalg.norm(y0)
        z0 = np.cross(x_axis, y0)

        for gamma in tilt_angles:
            # 绕闭合轴 x_axis 旋转切入角 gamma
            cg, sg = np.cos(gamma), np.sin(gamma)
            y_axis = cg * y0 + sg * z0
            z_axis = np.cross(x_axis, y_axis)
            # 仅保留从上半球向下/侧下方接近桌面的合理机械臂工作姿态 (z_axis_z <= -0.15)
            if z_axis[2] > -0.15:
                continue

            R_g = np.column_stack([x_axis, y_axis, z_axis])
            # 让指尖略微深入接触中点 1.2 cm 以形成饱满指腹包络
            t_g = grasp_center_base + 0.012 * z_axis
            T_g = make_se3(R_g, t_g)

            is_free, _ = filter_collision_free_grasp(scene_pts, obj_pts, T_g)
            if not is_free:
                n_collided += 1
                continue

            # 综合质量评分 = 对偶法向对齐度 + 靠近质心抗倾覆惩罚 + 适度偏好高净空姿态
            com_dist = float(np.linalg.norm(grasp_center_base - obj_com))
            score = 0.5 * (align1 + align2) - 4.0 * com_dist - 0.08 * abs(gamma)
            valid_grasps.append((score, T_g))

    valid_grasps.sort(key=lambda item: item[0], reverse=True)
    return valid_grasps, n_antipodal, n_collided


def draw_parallel_gripper_wireframe(
    ax, T_grasp: np.ndarray, open_width: float = 0.082, finger_depth: float = 0.045, color: str = "#27ae60", lw: float = 2.4, label: str | None = None
) -> None:
    """在 3D 坐标轴上直观绘制二指平行夹爪的 U 型几何骨架与接近柄杆"""
    hw = 0.5 * open_width
    # 局部系关键点：左指尖 -> 左指根 -> 右指根 -> 右指尖，以及手掌柄杆
    pts_local = np.array(
        [
            [-hw, 0.0, 0.0],
            [-hw, 0.0, -finger_depth],
            [hw, 0.0, -finger_depth],
            [hw, 0.0, 0.0],
            [0.0, 0.0, -finger_depth],
            [0.0, 0.0, -finger_depth - 0.045],
        ]
    )
    pts_w = pts_local @ T_grasp[:3, :3].T + T_grasp[:3, 3]
    ax.plot(pts_w[:4, 0], pts_w[:4, 1], pts_w[:4, 2], "-", color=color, lw=lw, label=label)
    ax.plot(pts_w[4:, 0], pts_w[4:, 1], pts_w[4:, 2], "-", color=color, lw=lw)


# ============================================================================
# 第二部分：构建“紧贴高耸挡板的目标物块”严苛场景 —— 4DoF 竖直抓取全军覆没 vs 6DoF 侧倾破局！
# ============================================================================


def build_wall_cluttered_scene(seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    构造经典工业料框边角抓取难题：
      目标长方体物块 (宽 4.8cm × 长 7.5cm × 高 7.5cm) 紧贴在一堵高 16cm 的料框侧壁 (`y = +0.036m`) 旁，
      且物块正上方偏左有一块悬挑隔板/高瓶遮挡，导致竖直 4DoF 俯视抓取的手掌或左指必然撞上障碍物，唯有侧向倾斜 6DoF 抓取可解！
    """
    rng = np.random.default_rng(seed)

    # 1. 目标物块点云与精确外法向 (中心 [0.40, 0.0, 0.038], 半尺寸 [0.024, 0.036, 0.038])
    c_obj = np.array([0.40, 0.0, 0.038])
    hx, hy, hz = 0.024, 0.036, 0.038
    obj_pts_list, obj_nrm_list = [], []

    # X 两侧对偶竖直面 (±X，法向 [±1, 0, 0]，间距 4.8cm < 夹爪宽 8.2cm，是理想的夹持对偶面！)
    for sign_x in (-1.0, 1.0):
        ys = rng.uniform(-hy, hy, 180)
        zs = rng.uniform(-hz * 0.7, hz, 180)
        obj_pts_list.append(c_obj + np.column_stack([np.full(180, sign_x * hx), ys, zs]))
        obj_nrm_list.append(np.tile([sign_x, 0.0, 0.0], (180, 1)))
    # Y 两侧面与顶面
    for sign_y in (-1.0, 1.0):
        xs = rng.uniform(-hx, hx, 120)
        zs = rng.uniform(-hz * 0.7, hz, 120)
        obj_pts_list.append(c_obj + np.column_stack([xs, np.full(120, sign_y * hy), zs]))
        obj_nrm_list.append(np.tile([0.0, sign_y, 0.0], (120, 1)))
    xs_t, ys_t = rng.uniform(-hx, hx, 150), rng.uniform(-hy, hy, 150)
    obj_pts_list.append(c_obj + np.column_stack([xs_t, ys_t, np.full(150, hz)]))
    obj_nrm_list.append(np.tile([0.0, 0.0, 1.0], (150, 1)))

    obj_pts = np.vstack(obj_pts_list)
    obj_normals = np.vstack(obj_nrm_list)

    # 2. 桌面点云 (z = 0) + 紧贴物块 +Y 侧并略微内倾遮挡正上方的高耸障碍挡板！
    pts_table = np.column_stack([rng.uniform(0.28, 0.52, 1200), rng.uniform(-0.14, 0.14, 1200), np.zeros(1200)])
    # 悬挑障碍物位于 y ∈ [0.005, 0.075], z ∈ [0.090, 0.165] —— 直接封死物块正上方的竖直 4DoF 接近通道！
    pts_overhang_obs = np.column_stack(
        [
            rng.uniform(0.35, 0.45, 700),
            rng.uniform(0.002, 0.075, 700),
            rng.uniform(0.092, 0.165, 700),
        ]
    )

    scene_pts = np.vstack([obj_pts, pts_table, pts_overhang_obs])
    return obj_pts, obj_normals, scene_pts


def main() -> None:
    print("=" * 78)
    print("Phase 5 - 07: 对偶摩擦锥 6DoF 抓取位姿采样与三盒几何碰撞过滤实战")
    print("=" * 78)

    obj_pts, obj_normals, scene_pts = build_wall_cluttered_scene()

    # 1. 验证为什么传统 4DoF 竖直向下俯视抓取在该受限场景下必然发生掌心碰撞！
    T_topdown_4dof = make_se3(np.diag([1.0, -1.0, -1.0]), np.array([0.40, 0.0, 0.055]))
    topdown_free, _ = filter_collision_free_grasp(scene_pts, obj_pts, T_topdown_4dof)
    assert topdown_free is False, "Expected vertical top-down 4DoF grasp to collide with overhang obstacle!"

    # 2. 执行无模型 6DoF 对偶抓取采样与碰撞过滤
    ranked_grasps, n_antipodal, n_collided = sample_antipodal_6dof_grasps(
        obj_pts, obj_normals, scene_pts, friction_mu=0.6, max_width=0.078, n_pair_trials=500, seed=42
    )
    assert len(ranked_grasps) >= 10, f"Expected plenty of valid tilted 6DoF grasps, got {len(ranked_grasps)}"

    best_score, T_best = ranked_grasps[0]
    assert is_rotation_matrix(T_best[:3, :3])
    # 计算最优抓取接近轴与竖直向下 [0, 0, -1] 的侧倾避障夹角
    approach_vec = T_best[:3, 2]
    tilt_deg = float(np.degrees(np.arccos(np.clip(approach_vec @ np.array([0.0, 0.0, -1.0]), -1.0, 1.0))))
    assert tilt_deg > 12.0, f"Expected optimal collision-free grasp to tilt away from overhang, got {tilt_deg:.1f}°"

    print("\n[1] 料框悬挑遮挡场景下 4DoF vs 6DoF 抓取规划对决:")
    print("  ⚠️ 传统 4DoF 竖直向下俯视抓取 : 被 `filter_collision_free_grasp` 拦截（手掌底座直接撞上上方悬挑障碍！）")
    print(f"  • 对偶摩擦锥候选点对命中数   : {n_antipodal} 对 | 多角度展开后因碰撞剔除: {n_collided} 个 | 净无碰撞可行解: **{len(ranked_grasps)} 个**")
    print(f"  ✓ Top-1 最优 6DoF 抓取位姿   : 得分={best_score:.3f}, 中心={np.round(T_best[:3, 3], 3)} m, 主动侧倾 **{tilt_deg:.1f}°** 完美绕开上方遮挡！")

    # 3. 可视化：左图展示碰撞的红色 4DoF 竖直夹爪 vs 无碰撞绿色 Top-5 侧倾 6DoF 夹爪，右图候选切入角碰撞通过率分析
    fig = plt.figure(figsize=(14.6, 5.5))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    n_obj = len(obj_pts)
    ax1.scatter(obj_pts[:, 0], obj_pts[:, 1], obj_pts[:, 2], color="#2980b9", s=7, alpha=0.75, label="Target Object Cloud")
    obs_pts = scene_pts[n_obj + 1200 :]
    ax1.scatter(obs_pts[::2, 0], obs_pts[::2, 1], obs_pts[::2, 2], color="#e67e22", s=6, alpha=0.45, label="Overhang Obstacle")
    tbl_pts = scene_pts[n_obj : n_obj + 1200]
    ax1.scatter(tbl_pts[::5, 0], tbl_pts[::5, 1], tbl_pts[::5, 2], color="#bdc3c7", s=2, alpha=0.3)

    # 画出撞上上方障碍的红色竖直 4DoF 夹爪 vs 侧向切入的绿色最优 6DoF 夹爪
    draw_parallel_gripper_wireframe(ax1, T_topdown_4dof, color="#e74c3c", lw=2.3, label="4DoF Top-Down (COLLIDES!)")
    for rank_i, (_, Tg) in enumerate(ranked_grasps[1:6]):
        draw_parallel_gripper_wireframe(ax1, Tg, color="#2ecc71", lw=1.2)
    draw_parallel_gripper_wireframe(ax1, T_best, color="#1e8449", lw=3.2, label=f"Best 6DoF Grasp (Tilted {tilt_deg:.0f} deg)")

    ax1.set_title("6DoF Tilted Antipodal Grasps Evading Overhead Clutter", fontsize=10.8)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=7.8)
    ax1.view_init(elev=22, azim=-15)
    set_axes_equal(ax1, np.array([[0.30, -0.12, 0.0], [0.50, 0.12, 0.18]]), margin=0.01)

    # 右图：扫描不同侧向倾斜角 [-60°, +60°] 时的三盒无碰撞状态与评分分布
    ax2 = fig.add_subplot(1, 2, 2)
    sweep_gammas = np.linspace(-65.0, 65.0, 65)
    bite_counts, safe_flags = [], []
    for deg_g in sweep_gammas:
        rad_g = np.radians(deg_g)
        # 绕 +X 旋转接近方向：deg_g < 0 时手掌向 -Y 开阔侧倾斜避开 +Y 悬挑障碍！
        y_ax = np.array([0.0, -np.cos(rad_g), -np.sin(rad_g)])
        z_ax = np.cross(np.array([1.0, 0.0, 0.0]), y_ax)
        R_s = np.column_stack([[1.0, 0.0, 0.0], y_ax, z_ax])
        T_s = make_se3(R_s, np.array([0.40, 0.0, 0.042]) + 0.012 * z_ax)
        ok_s, b_cnt = filter_collision_free_grasp(scene_pts, obj_pts, T_s)
        safe_flags.append(ok_s)
        bite_counts.append(b_cnt if ok_s else 0)

    colors_bar = ["#27ae60" if ok else "#e74c3c" for ok in safe_flags]
    ax2.bar(sweep_gammas, np.where(safe_flags, bite_counts, -15), width=1.8, color=colors_bar, alpha=0.88)
    ax2.axhline(0, color="k", lw=1.2)
    ax2.axvline(0.0, color="#c0392b", ls="--", lw=1.5, label="0 deg Vertical Top-Down (Blocked!)")
    ax2.set_title("Feasible Approach Angle Window via 3-Box Collision Check", fontsize=10.6)
    ax2.set_xlabel("Gripper Roll Approach Tilt Angle γ (deg)")
    ax2.set_ylabel("Enclosed Object Points (>0 Safe, <0 Collision)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    print("\n[2] 保存 6DoF 对偶抓取采样与避障角度窗口分析图:")
    save_fig(fig, phase=5, filename="07_6dof_antipodal_grasp_sampling.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么选出无碰撞最优 `T_grasp` 后，不能命令机械臂直接直线插值冲向 `T_grasp`，而必须先去一个 `T_pregrasp`？")
    print("A1: 如果从侧面直线斜插向 `T_grasp`，途中左手指外侧会先把目标物块撞飞！工程铁律是：先运动到沿接近反方向退后 8cm")
    print("    的预抓取位 `T_pregrasp = T_grasp @ Trans_z(-0.08)`（注意右乘本体系增量！），对准后再沿夹爪 +Z 直线缓慢插入合爪！")
    print("\nQ2: 单视角深度相机拍不到物体背面的点 p_2 和法向 n_2 时，几何对偶采样怎么补救？")
    print("A2: 1) 开启手腕相机多视角融合补全背面；2) 利用桌面支撑对称性假设补全隐式背面；")
    print("    3) 直接使用在百万级合成杂乱场景训练好的单视角三维点云网络（如 AnyGrasp / Contact-GraspNet）补全几何先验！")


if __name__ == "__main__":
    main()
