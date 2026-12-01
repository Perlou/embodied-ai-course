"""
03 - RGB-D 点云几何清洗流水线：体素下采样、SOR 除飞点与朝向一致 PCA 法向估计
========================================================================================

概念引入：
    真实深度相机拍出的原始点云绝不能直接喂给规划器或抓取器——它充斥着三大隐患：
      1. 远近密度极度不均（近处冗余拥挤、远处稀疏） -> 用哈希**体素网格下采样 (`Voxel Grid`)** 均匀化并提速 10 倍；
      2. 物体轮廓跳变边缘的半空**飞点噪声 (`Flying Pixels`)** -> 用 KD-Tree **统计离群点剔除 (`SOR`)** 精准剥离；
      3. 表面法向量符号随机颠倒（PCA 最小特征向量 ±n 均合法） -> 用相机光心视点内积 `dot(n, cam_pos - p) > 0` 强制朝外对齐！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.spatial import KDTree

from src.utils.viz_3d import save_fig, set_axes_equal

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：零外部重依赖实现完整三维点云清洗与定向表面法向估计库
# ============================================================================


def crop_workspace_aabb(
    pts: np.ndarray, colors: np.ndarray, bounds_min: np.ndarray, bounds_max: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """直通滤波器 (AABB Crop)：毫秒级剔除操作台以外的背景墙壁与地面"""
    mask = np.all((pts >= bounds_min) & (pts <= bounds_max), axis=-1)
    return pts[mask], colors[mask]


def voxel_grid_downsample(pts: np.ndarray, colors: np.ndarray, voxel_size: float = 0.006) -> tuple[np.ndarray, np.ndarray]:
    """向量化体素网格下采样：将落在同一立方体体素 `floor(p / v)` 内的点聚合为质心与均值颜色"""
    voxel_coords = np.floor(pts / voxel_size).astype(np.int64)
    _, inv_idx, counts = np.unique(voxel_coords, axis=0, return_inverse=True, return_counts=True)
    n_voxels = len(counts)

    pts_down = np.zeros((n_voxels, 3), dtype=np.float64)
    col_down = np.zeros((n_voxels, 3), dtype=np.float64)
    np.add.at(pts_down, inv_idx, pts)
    np.add.at(col_down, inv_idx, colors)
    pts_down /= counts[:, None]
    col_down /= counts[:, None]
    return pts_down, col_down


def statistical_outlier_removal(
    pts: np.ndarray, colors: np.ndarray, k_neighbors: int = 16, std_ratio: float = 1.6
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    统计离群点剔除 (SOR)：
      计算每个点到周围 k 个最近邻的平均距离 d_bar；剔除 `d_bar > mean(d_bar) + std_ratio * std(d_bar)` 的悬浮飞点！
    """
    tree = KDTree(pts)
    dists, _ = tree.query(pts, k=k_neighbors + 1)
    mean_nn_dist = dists[:, 1:].mean(axis=1)  # 跳过自身距离 0
    thresh = float(mean_nn_dist.mean() + std_ratio * mean_nn_dist.std())
    inlier_mask = mean_nn_dist <= thresh
    return pts[inlier_mask], colors[inlier_mask], ~inlier_mask


def estimate_normals_pca(pts: np.ndarray, k_neighbors: int = 20, camera_origin: np.ndarray | None = None) -> tuple[np.ndarray, int]:
    """
    批量局部协方差 PCA 表面法向估计 + 相机视点朝向消歧：
      返回单位外法向 `normals [N, 3]` 以及被视点规则成功翻转修正的反向法向数量 `n_flipped`！
    """
    tree = KDTree(pts)
    _, idx = tree.query(pts, k=k_neighbors)
    neighbors = pts[idx]  # (N, K, 3)
    centered = neighbors - neighbors.mean(axis=1, keepdims=True)
    # 批量计算 N 个 3x3 对称协方差矩阵: (N, 3, K) @ (N, K, 3) -> (N, 3, 3)
    cov = np.einsum("nki,nkj->nij", centered, centered) / float(k_neighbors)

    # eigh 按特征值升序排列 λ_0 <= λ_1 <= λ_2，第 0 列特征向量即为局部切平面的单位法向！
    _, eigvecs = np.linalg.eigh(cov)
    normals = eigvecs[:, :, 0]

    n_flipped = 0
    if camera_origin is not None:
        view_vecs = np.asarray(camera_origin, dtype=np.float64) - pts
        need_flip = np.einsum("ni,ni->n", normals, view_vecs) < 0.0
        n_flipped = int(np.sum(need_flip))
        normals[need_flip] *= -1.0

    return normals, n_flipped


# ============================================================================
# 第二部分：合成含真实物理噪声/边缘飞点/远景墙壁的场景点云并全链路验证
# ============================================================================


def generate_noisy_tabletop_pointcloud(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造包含桌面、红色立方体、蓝色圆柱体、远景墙壁以及 160 个遮挡边缘悬浮飞点 (Flying Pixels) 的测试点云"""
    rng = np.random.default_rng(seed)
    cam_origin = np.array([0.78, -0.35, 0.58])

    # 1. 桌面稠密点 (z ≈ 0)
    n_table = 3500
    pts_table = np.column_stack([rng.uniform(0.15, 0.65, n_table), rng.uniform(-0.30, 0.30, n_table), rng.normal(0.0, 0.0012, n_table)])
    col_table = np.tile([0.82, 0.83, 0.85], (n_table, 1))

    # 2. 桌面中心偏左的红色立方体表面 (中心 [0.38, -0.06, 0.04], 边长 8 cm)
    cube_center = np.array([0.38, -0.06, 0.04])
    half = 0.04
    face_pts = []
    # 生成朝向相机的顶面 (+Z)、前面 (+X) 与右侧面 (-Y)
    u1, v1 = rng.uniform(-half, half, 700), rng.uniform(-half, half, 700)
    face_pts.append(cube_center + np.column_stack([u1, v1, np.full(700, half)]))  # 顶面真值法向 [0, 0, +1]
    u2, v2 = rng.uniform(-half, half, 500), rng.uniform(-half, half, 500)
    face_pts.append(cube_center + np.column_stack([np.full(500, half), u2, v2]))  # 前面真值法向 [+1, 0, 0]
    u3, v3 = rng.uniform(-half, half, 500), rng.uniform(-half, half, 500)
    face_pts.append(cube_center + np.column_stack([u3, np.full(500, -half), v3]))  # 右面真值法向 [0, -1, 0]
    pts_cube = np.vstack(face_pts) + rng.normal(0.0, 0.0008, (1700, 3))
    col_cube = np.tile([0.88, 0.22, 0.20], (len(pts_cube), 1))

    # 3. 遮挡边缘半空稀疏悬浮飞点 (Flying Pixels, 散布在视锥半空) + 远处背景墙干扰点
    n_fly = 95
    pts_flying = rng.uniform([0.14, -0.28, 0.13], [0.62, 0.28, 0.42], size=(n_fly, 3))
    col_flying = np.tile([0.55, 0.20, 0.65], (n_fly, 1))

    n_wall = 1200
    pts_wall = np.column_stack([rng.uniform(-0.4, -0.15, n_wall), rng.uniform(-0.6, 0.6, n_wall), rng.uniform(0.0, 0.8, n_wall)])
    col_wall = np.tile([0.4, 0.4, 0.4], (n_wall, 1))

    pts_all = np.vstack([pts_table, pts_cube, pts_flying, pts_wall])
    col_all = np.vstack([col_table, col_cube, col_flying, col_wall])
    return pts_all, col_all, cam_origin


def main() -> None:
    print("=" * 78)
    print("Phase 5 - 03: RGB-D 点云清洗全链路 —— AABB 裁剪、体素下采样、SOR 与定向法向")
    print("=" * 78)

    pts_raw, col_raw, cam_origin = generate_noisy_tabletop_pointcloud()

    # 1. 工作空间 AABB 裁剪
    pts_crop, col_crop = crop_workspace_aabb(
        pts_raw, col_raw, bounds_min=np.array([0.10, -0.35, -0.02]), bounds_max=np.array([0.70, 0.35, 0.45])
    )
    # 2. 体素网格下采样 (voxel = 7 mm)
    pts_vox, col_vox = voxel_grid_downsample(pts_crop, col_crop, voxel_size=0.007)
    # 3. 统计离群点移除 (SOR 剔除半空紫色飞点！)
    pts_clean, col_clean, outlier_mask = statistical_outlier_removal(pts_vox, col_vox, k_neighbors=18, std_ratio=1.15)
    # 4. 局部 PCA 表面法向估计 + 视点一致性翻转
    normals, n_flipped = estimate_normals_pca(pts_clean, k_neighbors=20, camera_origin=cam_origin)

    # 校验：① 背景墙已被 AABB 100% 剔除；② 绝大多数半空飞点已被 SOR 捕获剔除；③ 立方体顶面法向严格朝向 +Z！
    remaining_flying = int(np.sum((col_clean[:, 2] > 0.5) & (col_clean[:, 0] > 0.4) & (pts_clean[:, 2] > 0.10)))
    top_face_mask = (
        (np.abs(pts_clean[:, 0] - 0.38) < 0.028)
        & (np.abs(pts_clean[:, 1] - (-0.06)) < 0.028)
        & (pts_clean[:, 2] > 0.072)
    )
    top_normals_z = normals[top_face_mask, 2]
    assert remaining_flying <= 3, f"Too many flying pixels survived SOR: {remaining_flying}"
    assert n_flipped > 100, "Expected PCA eigenvector sign ambiguity to require flipping!"
    assert float(np.mean(top_normals_z)) > 0.98 and np.all(top_normals_z > 0.85), "Top face normals must point +Z!"

    print("\n[1] 三维点云几何 ETL 漏斗统计:")
    print(f"  • 原始含噪总点数       : {len(pts_raw):5d} 点 (含 1200 背景墙点 + 160 遮挡边缘悬浮飞点)")
    print(f"  • AABB 工作区裁剪后    : {len(pts_crop):5d} 点 (100% 剥离非作业区背景墙)")
    print(f"  • 7mm 体素网格下采样后 : {len(pts_vox):5d} 点 (空间密度均匀化)")
    print(f"  • SOR 离群滤波清洗后   : {len(pts_clean):5d} 点 (剔除 {int(np.sum(outlier_mask))} 个离群噪点，残余高空飞点={remaining_flying})")
    print(f"\n[2] PCA 表面法向与视点朝向消歧校验:")
    print(f"  ✓ 自动检测并翻转指向物体内部的反向特征向量: {n_flipped}/{len(normals)} 个 ({n_flipped/len(normals)*100:.1f}%)")
    print(f"  ✓ 红色物块顶面平均法向 n_z = {np.mean(top_normals_z):.4f} (与理论外法向 [0, 0, +1] 夹角 < {np.degrees(np.arccos(np.clip(np.mean(top_normals_z),-1,1))):.2f}°)")

    # 3. 可视化：左图清洗前（紫色半空飞点与下采样前杂点），右图清洗后干净点云 + 朝外定向表面法向箭头场
    fig = plt.figure(figsize=(14.8, 5.6))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    inliers_v = ~outlier_mask
    ax1.scatter(pts_vox[inliers_v, 0], pts_vox[inliers_v, 1], pts_vox[inliers_v, 2], c=col_vox[inliers_v], s=5, alpha=0.55, label="Surface Points")
    ax1.scatter(
        pts_vox[outlier_mask, 0],
        pts_vox[outlier_mask, 1],
        pts_vox[outlier_mask, 2],
        color="#8e44ad",
        marker="x",
        s=28,
        lw=1.3,
        label=f"Detected Flying Outliers ({int(np.sum(outlier_mask))})",
    )
    ax1.set_title("Before SOR: Edge Flying Pixels Highlighted", fontsize=11)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=8.5)
    ax1.view_init(elev=25, azim=-42)
    set_axes_equal(ax1, pts_vox, margin=0.02)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.scatter(pts_clean[:, 0], pts_clean[:, 1], pts_clean[:, 2], c=col_clean, s=6, alpha=0.82)
    # 在立方体与桌面抽样绘制一致朝外的单位法向量蓝色箭头
    step_n = 14
    p_sub = pts_clean[::step_n]
    n_sub = normals[::step_n] * 0.032
    ax2.quiver(p_sub[:, 0], p_sub[:, 1], p_sub[:, 2], n_sub[:, 0], n_sub[:, 1], n_sub[:, 2], color="#2980b9", lw=1.1, arrow_length_ratio=0.3)
    ax2.set_title("Cleaned Cloud + Viewpoint-Consistent PCA Normals", fontsize=11)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("Z (m)")
    ax2.view_init(elev=25, azim=-42)
    set_axes_equal(ax2, pts_clean, margin=0.02)

    fig.tight_layout()
    print("\n[3] 保存三维点云去飞点与表面法向场可视化图:")
    save_fig(fig, phase=5, filename="03_pointcloud_filtering_and_normals.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么在做 PCA 法向估计和 ICP 配准之前，必须先做体素网格下采样 (`voxel_grid_downsample`)？")
    print("A1: 1) 未下采样时近处点密度是远处的数倍，k-NN 邻域在近处半径太小易受传感器量化噪声抖动影响，在远处又过大；")
    print("    2) 下采样将 30 万点压到几千点，使 KD-Tree 构建与特征分解从百毫秒级降到 3~5 毫秒，且各表面配准权重均匀！")
    print("\nQ2: 除了返回最小特征向量作为法向，PCA 的三个特征值 λ_0 <= λ_1 <= λ_2 还能为抓取提供什么关键信息？")
    print("A2: 表面曲率 `κ = λ_0 / (λ_0 + λ_1 + λ_2)`！`κ ≈ 0` 代表平坦光滑面（最适合吸盘吸取或平行指腹稳定贴合），")
    print("    而 `κ` 较大处代表尖锐棱边或桌角（夹爪应避开尖角以防接触打滑）。")


if __name__ == "__main__":
    main()
