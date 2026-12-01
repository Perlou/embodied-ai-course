"""
05 - 多视角离屏 RGB-D 相机渲染、z-buffer 反线性化与三维点云反投影
========================================================================

概念引入：
    具身操作标准视觉配置是「第三视角全局相机 (`table_cam`) + 第一视角腕部相机 (`wrist_cam`)」黄金双摄组合。
    打通“2D 仿真图像 -> 3D 真实世界物理坐标”必须跨越三道数学关卡：
      1. 针孔内参推导：由 `fovy`（注意 MuJoCo 中始终为角度 deg！）计算焦距 fy = (H/2) / tan(fovy * π / 360)；
      2. 非线性 z-buffer 反解：OpenGL 原始深度缓冲 z_buf ∈ [0, 1] 与真实米制深度 z_m 呈双曲线非线性关系：
             z_m = (z_near * z_far) / (z_far - z_buf * (z_far - z_near))
         若误将原始 z_buf 当作线性深度直接反投影，平坦桌面会严重畸变成一口弯曲的锅！
      3. 外参轴向翻转：MuJoCo `cam_xmat` 采用 OpenGL (`+X右, +Y上, -Z前`)，而针孔反投影采用 OpenCV (`+X右, +Y下, +Z前`)，
         必须右乘 R_gl_from_cv = diag(1, -1, -1) 完成对齐！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mujoco
import numpy as np

from src.utils.viz_3d import draw_frame, save_fig, set_axes_equal

import matplotlib.pyplot as plt  # noqa: E402

R_GL_FROM_CV = np.diag([1.0, -1.0, -1.0])


# ============================================================================
# 第一部分：相机内参/外参解析、z-buffer 反线性化与双后端离屏 RGB-D 渲染器
# ============================================================================


def get_camera_intrinsics(model: mujoco.MjModel, cam_name: str, width: int, height: int) -> np.ndarray:
    """从 MuJoCo 相机垂直视场角 fovy (单位: deg) 精确计算 3x3 针孔内参矩阵 K"""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    assert cam_id >= 0, f"Camera {cam_name} not found"
    fovy_rad = np.deg2rad(float(model.cam_fovy[cam_id]))
    fy = (height / 2.0) / np.tan(0.5 * fovy_rad)
    fx = fy
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def get_camera_extrinsics_cv(model: mujoco.MjModel, data: mujoco.MjData, cam_name: str) -> np.ndarray:
    """返回标准 OpenCV 光学坐标系 (`+X右, +Y下, +Z光轴向前`) 在世界系下的位姿 T_world_cam_cv ∈ SE(3)"""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    T_wc = np.eye(4, dtype=np.float64)
    R_world_gl = data.cam_xmat[cam_id].reshape(3, 3)
    T_wc[:3, :3] = R_world_gl @ R_GL_FROM_CV
    T_wc[:3, 3] = data.cam_xpos[cam_id]
    return T_wc


def metric_to_opengl_zbuffer(z_metric: np.ndarray, z_near: float, z_far: float) -> np.ndarray:
    """模拟底层 OpenGL 透视投影将真实平面深度 z_m ∈ [z_near, z_far] 压缩为非线性 z_buf ∈ [0, 1]"""
    z_clamped = np.clip(z_metric, z_near, z_far)
    return (z_far * (z_clamped - z_near)) / (z_clamped * (z_far - z_near))


def opengl_zbuffer_to_metric(z_buf: np.ndarray, z_near: float, z_far: float) -> np.ndarray:
    """将 OpenGL 非线性深度缓冲 z_buf ∈ [0, 1] 精确还原为真实物理米制深度 z_metric (m)"""
    return (z_near * z_far) / (z_far - z_buf * (z_far - z_near))


class OffscreenRGBDRenderer:
    """
    自适应离屏 RGB-D 渲染器：
      - 优先使用硬件 OpenGL `mujoco.Renderer`；
      - 若运行在无 GPU 上下文的无头服务器/容器/沙盒环境，自动无缝切换至 C++ `mujoco.mj_multiRay` 精确针孔光线投射！
    """

    def __init__(self, model: mujoco.MjModel, width: int = 160, height: int = 120) -> None:
        self.model = model
        self.width = width
        self.height = height
        self._gl_renderer: mujoco.Renderer | None = None
        self.backend = "opengl"
        try:
            self._gl_renderer = mujoco.Renderer(model, height=height, width=width)
        except Exception:
            self._gl_renderer = None
            self.backend = "mj_multiRay_raycast"

    def render_rgbd(self, data: mujoco.MjData, cam_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """返回 (rgb_uint8 [H,W,3], depth_m [H,W], K [3,3], T_world_cam_cv [4,4])"""
        K = get_camera_intrinsics(self.model, cam_name, self.width, self.height)
        T_wc = get_camera_extrinsics_cv(self.model, data, cam_name)

        if self._gl_renderer is not None:
            self._gl_renderer.update_scene(data, camera=cam_name)
            self._gl_renderer.disable_depth_rendering()
            rgb = self._gl_renderer.render().copy()
            self._gl_renderer.enable_depth_rendering()
            depth_m = self._gl_renderer.render().copy()
            return rgb, depth_m, K, T_wc

        # 无 OpenGL 上下文时的 C++ 原生批量光线追踪渲染（精确还原针孔平面深度与 Lambertian 明暗着色）
        H, W = self.height, self.width
        u_grid, v_grid = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        dirs_cv = np.stack([(u_grid - cx) / fx, (v_grid - cy) / fy, np.ones_like(u_grid)], axis=-1)  # [H, W, 3]
        ray_scales = np.linalg.norm(dirs_cv, axis=-1)  # 斜射线长度与光轴平面深度之比 s = r / z_metric
        unit_dirs_cv = dirs_cv / ray_scales[..., None]
        unit_dirs_world = (unit_dirs_cv.reshape(-1, 3) @ T_wc[:3, :3].T).astype(np.float64)

        n_rays = H * W
        pnt = T_wc[:3, 3].astype(np.float64).copy()
        geomid = np.full(n_rays, -1, dtype=np.int32)
        dist = np.full(n_rays, -1.0, dtype=np.float64)
        normal = np.zeros((n_rays, 3), dtype=np.float64)
        z_far = float(self.model.vis.map.zfar * self.model.stat.extent)

        # flg_static=1 包含静态桌面，group=bytearray([1,1,1,0,0,0]) 包含默认碰撞与视觉几何
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        mujoco.mj_multiRay(
            self.model, data, pnt, unit_dirs_world.ravel(), geomgroup, 1, -1, geomid, dist, normal.ravel(), n_rays, z_far
        )

        hit = geomid >= 0
        # 关键几何转换：斜向欧氏射线距离 r -> 标准针孔平面深度 z_metric = r / s(u, v)！
        depth_flat = np.where(hit, dist / ray_scales.ravel(), z_far)
        depth_m = depth_flat.reshape(H, W).astype(np.float32)

        # 基于命中几何体 rgba 与光线方向做清爽的 Lambertian 漫反射着色
        rgb_flat = np.full((n_rays, 3), [235.0, 238.0, 245.0], dtype=np.float64)
        if np.any(hit):
            hit_gids = geomid[hit]
            base_colors = self.model.geom_rgba[hit_gids, :3] * 255.0
            light_dir = np.array([0.25, -0.20, 0.95])
            light_dir /= np.linalg.norm(light_dir)
            lambert = 0.38 + 0.62 * np.clip(normal[hit] @ light_dir, 0.0, 1.0)
            rgb_flat[hit] = np.clip(base_colors * lambert[:, None], 0.0, 255.0)
        rgb = rgb_flat.reshape(H, W, 3).astype(np.uint8)
        return rgb, depth_m, K, T_wc

    def close(self) -> None:
        if self._gl_renderer is not None:
            self._gl_renderer.close()


def unproject_rgbd_to_world(
    rgb: np.ndarray, depth_m: np.ndarray, K: np.ndarray, T_world_cam_cv: np.ndarray, max_depth: float = 1.5
) -> tuple[np.ndarray, np.ndarray]:
    """将米制深度图反投影为世界坐标系下的彩色三维点云 (N, 3) 与归一化颜色 (N, 3)"""
    H, W = depth_m.shape
    u, v = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    valid = (depth_m > 0.01) & (depth_m < max_depth)

    z = depth_m[valid].astype(np.float64)
    x_cam = (u[valid] - K[0, 2]) * z / K[0, 0]
    y_cam = (v[valid] - K[1, 2]) * z / K[1, 1]
    pts_cam = np.stack([x_cam, y_cam, z], axis=-1)

    pts_world = pts_cam @ T_world_cam_cv[:3, :3].T + T_world_cam_cv[:3, 3]
    colors = rgb[valid].astype(np.float64) / 255.0
    return pts_world, colors


def main() -> None:
    print("=" * 78)
    print("Phase 3 - 05: 双视角离屏 RGB-D 渲染、z-buffer 反线性化与三维点云精度校验")
    print("=" * 78)

    xml_path = Path(__file__).resolve().parent / "tabletop_arm_pick.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    # 将机械臂移动到目标物块斜上方，使全局相机与腕部相机都能清晰拍到红色物块！
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
    data.qpos[0:3] = [0.0, -0.09, -0.11]  # 腕部悬停在物块上方约 18cm 处
    mujoco.mj_forward(model, data)

    # 1. 验证 OpenGL z-buffer 压缩与反线性化闭环精度，以及直接使用非线性 z_buf 的灾难性深度畸变
    z_near = float(model.vis.map.znear * model.stat.extent)
    z_far = float(model.vis.map.zfar * model.stat.extent)
    z_true = np.linspace(0.15, 1.20, 100)
    z_buf = metric_to_opengl_zbuffer(z_true, z_near, z_far)
    z_recovered = opengl_zbuffer_to_metric(z_buf, z_near, z_far)
    naive_linear_z = z_near + z_buf * (z_far - z_near)  # 错误示范：误把 z_buf 当线性比例！
    assert np.allclose(z_true, z_recovered, atol=1e-12)
    distortion_err = float(np.max(np.abs(naive_linear_z - z_true)))
    print(f"\n[1] OpenGL 深度缓冲反线性化验证 (z_near={z_near:.3f}m, z_far={z_far:.2f}m):")
    print(f"  ✓ 正确双曲反解公式最大误差 : {np.max(np.abs(z_true - z_recovered)):.2e} m")
    print(f"  ⚠️ 误将 z_buf 当线性比例误差: 高达 {distortion_err:.2f} m (平面桌面会被扭曲成深坑！)")

    # 2. 离屏渲染双视角相机 (`table_cam` + `wrist_cam`) 并反投影融合到世界坐标系
    renderer = OffscreenRGBDRenderer(model, width=160, height=120)
    rgb_table, dep_table, K_table, T_wc_table = renderer.render_rgbd(data, "table_cam")
    rgb_wrist, dep_wrist, K_wrist, T_wc_wrist = renderer.render_rgbd(data, "wrist_cam")
    renderer.close()

    pts_table, col_table = unproject_rgbd_to_world(rgb_table, dep_table, K_table, T_wc_table, max_depth=1.4)
    pts_wrist, col_wrist = unproject_rgbd_to_world(rgb_wrist, dep_wrist, K_wrist, T_wc_wrist, max_depth=0.6)
    pts_fused = np.vstack([pts_table, pts_wrist])
    col_fused = np.vstack([col_table, col_wrist])

    # 3. 黄金精度自检：利用红色颜色掩码 + 高度 > 1cm 提取物块表面点云，与 MuJoCo 真值 `data.xpos` 比对！
    cube_gt_pos = data.xpos[cube_id].copy()
    is_red_cube = (col_fused[:, 0] > 0.45) & (col_fused[:, 0] > 1.8 * col_fused[:, 2]) & (pts_fused[:, 2] > 0.012)
    assert np.sum(is_red_cube) >= 15, f"Too few red cube points segmented: {np.sum(is_red_cube)}"
    cube_pc_centroid_xy = pts_fused[is_red_cube, :2].mean(axis=0)
    xy_reproj_err_mm = float(np.linalg.norm(cube_pc_centroid_xy - cube_gt_pos[:2]) * 1000.0)
    assert xy_reproj_err_mm < 10.0, f"Point cloud XY localization error too large: {xy_reproj_err_mm:.2f} mm"

    print(f"\n[2] 双视角相机渲染与世界系三维点云融合校验 (Backend: {renderer.backend}):")
    print(f"  • 全局相机点云数: {len(pts_table)} | 腕部相机近景加密点云数: {len(pts_wrist)}")
    print(f"  • 物块地面真值 XY = {np.round(cube_gt_pos[:2], 4)} m  vs  双摄反投影质心 XY = {np.round(cube_pc_centroid_xy, 4)} m")
    print(f"  ✓ 端到端内外参 + OpenGL/OpenCV 翻转对齐精度: {xy_reproj_err_mm:.2f} mm (< 10 mm 阈值)")

    # 4. 四合一可视化：全局 RGB、腕部近景 RGB、z-buffer 非线性曲线、双视角融合 3D 彩色点云与相机视锥系
    fig = plt.figure(figsize=(15.5, 8.8))

    ax1 = fig.add_subplot(2, 2, 1)
    ax1.imshow(rgb_table)
    ax1.set_title("Global Eye-to-Hand RGB (`table_cam`)", fontsize=11)
    ax1.axis("off")

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(rgb_wrist)
    ax2.set_title("Eye-in-Hand Wrist RGB (`wrist_cam` Close-Up)", fontsize=11)
    ax2.axis("off")

    ax3 = fig.add_subplot(2, 2, 3)
    ax3.plot(z_true, z_buf, "-", color="#2980b9", lw=2.5, label="OpenGL Non-Linear z_buf ∈ [0, 1]")
    ax3.plot(z_true, z_true / z_true.max(), "--", color="#27ae60", lw=2.0, label="Normalized True Metric Depth (Linear)")
    ax3.set_title("Why Raw OpenGL z-buffer Cannot Be Used Directly!", fontsize=10.8)
    ax3.set_xlabel("True Metric Depth z_m (m)")
    ax3.set_ylabel("Buffer Value")
    ax3.grid(True, ls="--", alpha=0.35)
    ax3.legend(loc="lower right", fontsize=8.5)

    ax4 = fig.add_subplot(2, 2, 4, projection="3d")
    stride = 6
    ax4.scatter(
        pts_fused[::stride, 0],
        pts_fused[::stride, 1],
        pts_fused[::stride, 2],
        c=col_fused[::stride],
        s=3.5,
        alpha=0.85,
    )
    draw_frame(ax4, T_wc_table, label="table_cam(CV)", length=0.08, lw=1.8)
    draw_frame(ax4, T_wc_wrist, label="wrist_cam(CV)", length=0.06, lw=1.8)
    draw_frame(ax4, np.eye(4), label="World", length=0.09, lw=2.0)
    ax4.set_title("Fused 3D Point Cloud in World Frame (Aligned Extrinsics)", fontsize=10.8)
    ax4.set_xlabel("X (m)")
    ax4.set_ylabel("Y (m)")
    ax4.set_zlabel("Z (m)")
    ax4.view_init(elev=28, azim=-40)
    set_axes_equal(ax4, np.array([[-0.05, -0.45, 0.0], [0.72, 0.35, 0.52]]), margin=0.02)

    fig.tight_layout()
    print("\n[3] 保存双视角 RGB-D 与融合三维点云图:")
    save_fig(fig, phase=3, filename="05_dual_rgbd_and_pointcloud.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么在 ALOHA 和 π0 等模仿学习系统中，加上一个几十块钱的腕部相机 (`wrist_cam`) 能让精细插拔成功率暴涨 30%+？")
    print("A1: 1) 零遮挡高分辨率近景：夹爪靠近目标瞬间恰好挡住全局相机视线，而腕部相机越靠近越清晰；")
    print("    2) 局部相对平移不变性：只要夹爪对准物块，无论物块在桌面左边还是右边，腕部画面看起来完全一样，泛化极强！")
    print("\nQ2: 如果漏乘了 `R_GL_FROM_CV = diag(1, -1, -1)`，反投影出的三维点云会出现什么症状？")
    print("A2: 因为 OpenGL 光轴是 `-Z` 而针孔公式沿 `+Z` 投射，整团点云会跑到相机后脑勺去，且上下颠倒！")


if __name__ == "__main__":
    main()
