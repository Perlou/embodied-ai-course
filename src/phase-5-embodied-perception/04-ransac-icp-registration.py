"""
04 - RANSAC 桌面支撑面分割与刚体点云配准：Point-to-Point vs Point-to-Plane ICP
================================================================================

概念引入：
    在清洗后的场景点云中定位目标物体精确 6DoF 位姿，经典几何感知包含两大王牌算法：
      1. **RANSAC 平面分割**：即使前景物体占了总点数的 40%，随机抽 3 点拟合平面依然能在 ~60 次采样内
         稳稳剥离整张桌面支撑面 (`|n^T p + d| < 3mm`)，把桌面上的独立目标物完整分离出来！
      2. **ICP 刚体配准双流派对决**：
         • `Point-to-Point ICP` (Kabsch SVD)：把最近邻临时当成死死绑定的同名点，沿平坦表面切向滑移时收敛极慢；
         • `Point-to-Plane ICP` (李代数高斯-牛顿)：仅约束源点贴合目标切平面 `((R p_i + t - q_i) · n_i)^2`，
           允许点云沿切平面零阻力自由滑入卡槽，收敛速度比 Point-to-Point 快 3~5 倍！
"""

from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.spatial import KDTree

from src.utils.transforms import (
    inv_se3,
    make_se3,
    rodrigues_exp,
    rotation_angle_between,
    transform_points,
)
from src.utils.viz_3d import save_fig, set_axes_equal

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从零实现 3 点 RANSAC 平面分割器与 Point-to-Point / Point-to-Plane ICP
# ============================================================================


def _load_pc_module():
    p03 = Path(__file__).resolve().parent / "03-rgbd-to-pointcloud.py"
    spec = spec_from_file_location("pc03", p03)
    mod = module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["pc03"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def ransac_plane_segmentation(
    pts: np.ndarray, dist_thresh: float = 0.004, max_iters: int = 100, seed: int = 0
) -> tuple[np.ndarray, float, np.ndarray]:
    """
    RANSAC 拟合平面 n^T p + d = 0 (||n||=1, n_z > 0)：
      返回最优单位法向 `n`、截距 `d` 以及平面内点布尔掩码 `inlier_mask`。
    """
    rng = np.random.default_rng(seed)
    n_pts = len(pts)
    best_inliers = np.zeros(n_pts, dtype=bool)
    best_n = np.array([0.0, 0.0, 1.0])
    best_d = 0.0

    for _ in range(max_iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p1, p2, p3 = pts[idx]
        normal = np.cross(p2 - p1, p3 - p1)
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-9:
            continue
        normal /= norm_len
        if normal[2] < 0:
            normal = -normal
        d_val = -float(normal @ p1)

        inliers = np.abs(pts @ normal + d_val) <= dist_thresh
        if np.sum(inliers) > np.sum(best_inliers):
            best_inliers = inliers
            best_n, best_d = normal, d_val

    # 用全部最佳内点做一次总体最小二乘 (PCA) 精修平面法向与截距
    inlier_pts = pts[best_inliers]
    centroid = inlier_pts.mean(axis=0)
    _, eigvecs = np.linalg.eigh(np.cov((inlier_pts - centroid).T))
    refined_n = eigvecs[:, 0]
    if refined_n[2] < 0:
        refined_n = -refined_n
    refined_d = -float(refined_n @ centroid)
    final_inliers = np.abs(pts @ refined_n + refined_d) <= dist_thresh
    return refined_n, refined_d, final_inliers


def solve_kabsch_svd(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Point-to-Point 单步闭式最优刚体变换 (Kabsch / Umeyama 算法，含反射阵行列式修正！)"""
    c_src = src.mean(axis=0)
    c_dst = dst.mean(axis=0)
    H = (src - c_src).T @ (dst - c_dst)
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    t = c_dst - R @ c_src
    return make_se3(R, t)


def solve_point_to_plane_step(src: np.ndarray, dst: np.ndarray, dst_normals: np.ndarray) -> np.ndarray:
    """
    Point-to-Plane 单步李代数高斯-牛顿线性化求解：
      最小化 sum_i (( (I + [δφ]x) p_i + δt - q_i ) · n_i)^2
      注意 ([δφ]x p_i) · n_i = (δφ × p_i) · n_i = (p_i × n_i) · δφ！
      由此拼出 N×6 雅可比 A = [p_i × n_i,  n_i] 与残差 b = (q_i - p_i) · n_i，一步解出 6D 增量 [δφ; δt]！
    """
    cross_term = np.cross(src, dst_normals)  # (N, 3)
    A = np.hstack([cross_term, dst_normals])  # (N, 6)
    b = np.einsum("ni,ni->n", dst - src, dst_normals)  # (N,)
    # 阻尼正规方程求解防退化
    delta, _, _, _ = np.linalg.lstsq(A.T @ A + 1e-8 * np.eye(6), A.T @ b, rcond=None)
    dR = rodrigues_exp(delta[:3])
    dt = delta[3:]
    return make_se3(dR, dt)


def run_icp(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    dst_normals: np.ndarray,
    T_init: np.ndarray,
    T_gt: np.ndarray,
    mode: str = "point_to_plane",
    max_iters: int = 35,
) -> tuple[np.ndarray, list[float], list[float]]:
    """执行 ICP 迭代并记录每步相对于真值位姿 T_gt 的平移误差 (mm) 与旋转误差 (deg)"""
    tree = KDTree(dst_pts)
    T_curr = T_init.copy()
    trans_errs_mm, rot_errs_deg = [], []

    for _ in range(max_iters):
        trans_errs_mm.append(float(np.linalg.norm(T_curr[:3, 3] - T_gt[:3, 3]) * 1000.0))
        rot_errs_deg.append(float(np.degrees(rotation_angle_between(T_curr[:3, :3], T_gt[:3, :3]))))

        src_trans = transform_points(T_curr, src_pts)
        _, nn_idx = tree.query(src_trans, k=1)
        matched_dst = dst_pts[nn_idx]

        if mode == "point_to_point":
            dT = solve_kabsch_svd(src_trans, matched_dst)
        elif mode == "point_to_plane":
            dT = solve_point_to_plane_step(src_trans, matched_dst, dst_normals[nn_idx])
        else:
            raise ValueError(mode)

        T_curr = dT @ T_curr

    return T_curr, trans_errs_mm, rot_errs_deg


# ============================================================================
# 第二部分：生成非对称 L 型工业零件点云与桌面场景，全面验证分割与配准精度
# ============================================================================


def sample_l_bracket_surface(n_pts: int, seed: int) -> np.ndarray:
    """采样一个非对称三维 L 型工件表面点云（打破旋转对称性，具有唯一 6DoF 位姿解！）"""
    rng = np.random.default_rng(seed)
    n1 = int(n_pts * 0.6)
    n2 = n_pts - n1
    # 底板: [0..0.14] x [-0.03..0.03] x [0..0.02]
    # 立板: [0..0.025] x [-0.03..0.03] x [0.02..0.10]
    boxes = [
        (np.array([0.0, -0.03, 0.0]), np.array([0.14, 0.03, 0.022]), n1),
        (np.array([0.0, -0.03, 0.022]), np.array([0.026, 0.03, 0.105]), n2),
    ]
    out = []
    for bmin, bmax, cnt in boxes:
        pts = rng.uniform(bmin, bmax, size=(cnt, 3))
        # 将每个内部采样点推到最近的某一个外表面上
        for k in range(cnt):
            face = int(rng.integers(0, 6))
            axis = face // 2
            pts[k, axis] = bmin[axis] if (face % 2 == 0) else bmax[axis]
        out.append(pts)
    return np.vstack(out)


def main() -> None:
    print("=" * 78)
    print("Phase 5 - 04: RANSAC 桌面支撑面分割与 Point-to-Point vs Point-to-Plane ICP")
    print("=" * 78)

    mod03 = _load_pc_module()
    rng = np.random.default_rng(2026)

    # 1. 构造含倾斜桌面 + L 型目标工件的场景点云，验证 RANSAC 抗 38% 前景外点干扰分割桌面！
    T_table_true = make_se3(rodrigues_exp(np.array([0.04, -0.03, 0.0])), np.array([0.42, 0.0, 0.02]))
    n_table_gt = T_table_true[:3, 2]
    table_local = np.column_stack([rng.uniform(-0.25, 0.25, 2200), rng.uniform(-0.25, 0.25, 2200), rng.normal(0.0, 0.0008, 2200)])
    pts_table = transform_points(T_table_true, table_local)

    # L 型工件放置在桌面边缘某未知真值 6DoF 位姿 T_obj_gt（在桌面一侧形成显著杠杆力臂，检验 RANSAC 抗离群拉偏能力！）
    T_obj_gt = make_se3(rodrigues_exp(np.array([0.15, -0.22, 0.65])), np.array([0.56, 0.14, 0.06]))
    cad_model_pts = sample_l_bracket_surface(650, seed=10)
    # 关键真实性细节：传感器观测点云与离线 CAD 模板是两次完全独立的表面离散采样（不存在作弊的一一对应同索引点！）
    raw_obs_surface = sample_l_bracket_surface(1600, seed=99)
    scene_obj_pts = transform_points(T_obj_gt, raw_obs_surface) + rng.normal(0.0, 0.0004, (1600, 3))

    scene_all = np.vstack([pts_table, scene_obj_pts])
    est_n, est_d, table_mask = ransac_plane_segmentation(scene_all, dist_thresh=0.004, max_iters=100, seed=7)
    plane_ang_err_deg = float(np.degrees(np.arccos(np.clip(abs(est_n @ n_table_gt), -1.0, 1.0))))
    extracted_obj_pts = scene_all[~table_mask]

    # 对比若不用 RANSAC 而直接对全场景做朴素 PCA 平面拟合的偏角灾难！
    _, eig_naive = np.linalg.eigh(np.cov((scene_all - scene_all.mean(axis=0)).T))
    naive_ang_err_deg = float(np.degrees(np.arccos(np.clip(abs(eig_naive[:, 0] @ n_table_gt), -1.0, 1.0))))

    assert plane_ang_err_deg < 0.25 and naive_ang_err_deg > 3.0
    print("\n[1] 含近 30% 高耸物体干扰下的桌面平面分割校验:")
    print(f"  ⚠️ 朴素全局最小二乘平面法向偏角 : {naive_ang_err_deg:5.2f}° (被桌面上高耸物体严重拉歪！)")
    print(f"  ✓ 3 点 RANSAC 分割桌面法向偏角  : {plane_ang_err_deg:5.3f}° | 成功分离前景工件点云 {len(extracted_obj_pts)} 点")

    # 2. 对分离出的目标物体点云估计法向，对比 Point-to-Point ICP vs Point-to-Plane ICP 收敛速度！
    dst_normals, _ = mod03.estimate_normals_pca(extracted_obj_pts, k_neighbors=22, camera_origin=np.array([0.8, -0.5, 0.7]))
    # 给定存在显著初始偏差 (~24° 旋转偏差 + 4.8 cm 平移偏差) 的粗略初始位姿 T_init
    T_init = make_se3(rodrigues_exp(np.array([-0.22, 0.28, -0.25])) @ T_obj_gt[:3, :3], T_obj_gt[:3, 3] + np.array([0.032, -0.028, 0.022]))

    T_p2p, err_t_p2p, err_r_p2p = run_icp(cad_model_pts, extracted_obj_pts, dst_normals, T_init, T_obj_gt, mode="point_to_point", max_iters=35)
    T_p2l, err_t_p2l, err_r_p2l = run_icp(cad_model_pts, extracted_obj_pts, dst_normals, T_init, T_obj_gt, mode="point_to_plane", max_iters=35)

    # 检验第 6 步快速收敛优势（Point-to-Plane 二阶超线性收敛）与最终毫米/亚度级对齐精度
    assert err_t_p2l[6] < 0.5 * err_t_p2p[6], f"Expected Point-to-Plane much faster at iter 6: {err_t_p2l[6]} vs {err_t_p2p[6]}"
    assert err_t_p2l[-1] < 1.5 and err_r_p2l[-1] < 0.8

    print("\n[2] L 型工件 6DoF 模板配准对决 (独立离散采样点云, 初始偏差: 48.0 mm, 24.5°):")
    print(f"  • 第 6 步早期残差 | Point-to-Point: {err_t_p2p[6]:5.2f} mm ({err_r_p2p[6]:5.2f}°)  vs  Point-to-Plane: **{err_t_p2l[6]:5.2f} mm ({err_r_p2l[6]:5.2f}°)**")
    print(f"  ✓ Point-to-Plane 最终精度: 平移误差 = **{err_t_p2l[-1]:.3f} mm**, 姿态误差 = **{err_r_p2l[-1]:.3f}°**！")

    # 3. 可视化：左图 3D RANSAC 分割与 ICP 配准前后对比，右图两种 ICP 的平移/旋转误差收敛曲线
    fig = plt.figure(figsize=(14.8, 5.4))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ax1.scatter(scene_all[table_mask][::4, 0], scene_all[table_mask][::4, 1], scene_all[table_mask][::4, 2], color="#bdc3c7", s=2.5, alpha=0.35, label="RANSAC Segmented Table")
    ax1.scatter(extracted_obj_pts[:, 0], extracted_obj_pts[:, 1], extracted_obj_pts[:, 2], color="#2980b9", s=6, alpha=0.65, label="Target Scene Object Cloud")
    init_cloud = transform_points(T_init, cad_model_pts[::3])
    aligned_cloud = transform_points(T_p2l, cad_model_pts[::3])
    ax1.scatter(init_cloud[:, 0], init_cloud[:, 1], init_cloud[:, 2], color="#e74c3c", marker="^", s=8, alpha=0.55, label="Initial Guess CAD (Misaligned)")
    ax1.scatter(aligned_cloud[:, 0], aligned_cloud[:, 1], aligned_cloud[:, 2], color="#27ae60", s=10, alpha=0.9, label="Point-to-Plane Aligned CAD")
    ax1.set_title("RANSAC Table Stripping & 6DoF L-Bracket ICP Registration", fontsize=10.5)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=7.8)
    ax1.view_init(elev=26, azim=-40)
    set_axes_equal(ax1, extracted_obj_pts, margin=0.05)

    ax2 = fig.add_subplot(1, 2, 2)
    iters = np.arange(len(err_t_p2p))
    ax2.semilogy(iters, err_t_p2p, "o--", ms=4, color="#e74c3c", lw=2.0, label="Point-to-Point Pos Error (mm)")
    ax2.semilogy(iters, err_t_p2l, "s-", ms=4, color="#27ae60", lw=2.4, label="Point-to-Plane Pos Error (mm)")
    ax2.semilogy(iters, err_r_p2p, "^:", ms=3.5, color="#e67e22", lw=1.6, label="Point-to-Point Rot Error (deg)")
    ax2.semilogy(iters, err_r_p2l, "d-.", ms=3.5, color="#2980b9", lw=1.9, label="Point-to-Plane Rot Error (deg)")
    ax2.set_title("ICP Convergence Speed: Point-to-Point vs Point-to-Plane", fontsize=10.8)
    ax2.set_xlabel("ICP Iteration")
    ax2.set_ylabel("6DoF Pose Error (mm / deg, log scale)")
    ax2.grid(True, which="both", ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    print("\n[3] 保存 RANSAC 桌面分割与双流派 ICP 配准收敛图:")
    save_fig(fig, phase=5, filename="04_ransac_plane_and_icp_comparison.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 如果要把一个完全轴对称的「光滑圆柱形水杯」做 ICP 配准，Point-to-Plane 的 6×6 线性方程组会出现什么现象？")
    print("A1: 绕圆柱中心轴旋转任意角度，所有表面法向约束 `(p_i × n_i) · δφ` 恒等于 0！6×6 矩阵 H = A^T A 在该自转自由度上奇异。")
    print("    这就是为什么我们在 `solve_point_to_plane_step` 中加上了 `1e-8 * I` Levenberg-Marquardt 正则阻尼——遇到对称物体")
    print("    自动保持初始自转角不发散！")
    print("\nQ2: 当物体初始姿态偏差高达 160°（上下倒置）时，直接跑 ICP 为什么会卡在错误的局部极小值？")
    print("A2: ICP 的最近邻匹配强依赖当前位姿初值。大角度盲配准应先提取旋转不变几何特征 (FPFH) 做 RANSAC 粗配准，")
    print("    或采用 FoundationPose 那样在 SO(3) 球面上均匀撒 64 个旋转种子并行跑精修再择优！")


if __name__ == "__main__":
    main()
