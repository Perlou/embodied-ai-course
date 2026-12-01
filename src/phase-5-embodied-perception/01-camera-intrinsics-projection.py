"""
01 - 针孔相机内参、图像裁剪缩放同步变换与畸变校正 (Camera Intrinsics, Crop/Resize & Distortion)
==================================================================================================

概念引入：
    从 2D 视觉转入具身三维感知的第一课，是把内参矩阵 K ∈ R^{3×3} 当作与图像张量强绑定的“物理几何契约”：
      1. **裁剪与缩放陷阱**：深度学习检测框常对原图先 Crop 再 Resize 送入网络；若反投影时仍拿原始出厂内参 K_0 去算，
         三维点云会瞬间偏离真实位置数厘米！正确做法是将 `crop()` 与 `resize()` 封装为 `CameraIntrinsics` 的原子方法。
      2. **Brown-Conrady 径向/切向透镜畸变**：广角腕部镜头边缘存在明显的桶形弯曲，必须通过不动点迭代反解无畸变归一化射线，
         才能避免桌面边缘抓取偏出 5~10 mm。
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：原子化同步变换的针孔相机内参类与 Brown-Conrady 畸变正/逆映射
# ============================================================================


@dataclass(frozen=True)
class CameraIntrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    def crop(self, u0: int, v0: int, crop_w: int, crop_h: int) -> CameraIntrinsics:
        """从左上角 (u0, v0) 裁剪子图：焦距不变，主点平移 (cx - u0, cy - v0)"""
        return CameraIntrinsics(crop_w, crop_h, self.fx, self.fy, self.cx - u0, self.cy - v0)

    def resize(self, new_w: int, new_h: int) -> CameraIntrinsics:
        """缩放图像分辨率：fx, cx 按水平比例 sx 缩放；fy, cy 按垂直比例 sy 缩放"""
        sx = new_w / float(self.width)
        sy = new_h / float(self.height)
        return CameraIntrinsics(new_w, new_h, self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy)

    def project(self, pts_cam: np.ndarray) -> np.ndarray:
        """相机光学系 3D 点 (N, 3) [RDF: X右 Y下 Z前] -> 理想像素坐标 (N, 2)"""
        z = pts_cam[..., 2]
        u = self.fx * (pts_cam[..., 0] / z) + self.cx
        v = self.fy * (pts_cam[..., 1] / z) + self.cy
        return np.stack([u, v], axis=-1)

    def unproject(self, uv: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
        """像素坐标 (N, 2) + 米制平面深度 (N,) -> 相机光学系 3D 点 (N, 3)"""
        x = (uv[..., 0] - self.cx) * depth_m / self.fx
        y = (uv[..., 1] - self.cy) * depth_m / self.fy
        return np.stack([x, y, depth_m], axis=-1)


def distort_normalized(xy_n: np.ndarray, dist_coeffs: np.ndarray) -> np.ndarray:
    """Brown-Conrady 5 参数模型 (k1, k2, p1, p2, k3)：理想归一化坐标 (x_n, y_n) -> 畸变归一化坐标 (x_d, y_d)"""
    k1, k2, p1, p2, k3 = dist_coeffs
    x, y = xy_n[..., 0], xy_n[..., 1]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * (r2**2) + k3 * (r2**3)
    dx_tan = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    dy_tan = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    return np.stack([x * radial + dx_tan, y * radial + dy_tan], axis=-1)


def undistort_normalized(xy_d: np.ndarray, dist_coeffs: np.ndarray, n_iters: int = 12) -> np.ndarray:
    """牛顿/不动点迭代去畸变（OpenCV `undistortPoints` 同款数值核）：从畸变坐标精确恢复理想线性射线"""
    k1, k2, p1, p2, k3 = dist_coeffs
    xy_est = xy_d.copy()
    for _ in range(n_iters):
        x, y = xy_est[..., 0], xy_est[..., 1]
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * (r2**2) + k3 * (r2**3)
        dx_tan = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        dy_tan = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        xy_est = np.stack([(xy_d[..., 0] - dx_tan) / radial, (xy_d[..., 1] - dy_tan) / radial], axis=-1)
    return xy_est


def main() -> None:
    print("=" * 78)
    print("Phase 5 - 01: 针孔相机内参 K、Crop/Resize 同步变换与 Brown-Conrady 畸变校正")
    print("=" * 78)

    # 1. 验证原图 (640x480) -> 裁剪左上偏右 ROI -> 缩放至 VLA 输入 (224x224) 时的内参同步变换
    cam_raw = CameraIntrinsics(width=640, height=480, fx=580.0, fy=580.0, cx=320.0, cy=240.0)
    rng = np.random.default_rng(42)
    # 采样落在 ROI 视野内的真实三维特征点 (相机前方 0.45~0.75 m)
    pts_3d_gt = np.column_stack(
        [
            rng.uniform(-0.08, 0.16, size=40),
            rng.uniform(-0.06, 0.12, size=40),
            rng.uniform(0.45, 0.75, size=40),
        ]
    )
    uv_raw = cam_raw.project(pts_3d_gt)

    # 图像预处理流水线：先裁剪 [u0=160, v0=80, w=360, h=320]，再缩放到 224x224
    u0, v0, cw, ch = 160, 80, 360, 320
    new_w, new_h = 224, 224
    cam_updated = cam_raw.crop(u0, v0, cw, ch).resize(new_w, new_h)

    # 模拟像素坐标经历同样的 Crop + Resize 图像变换
    uv_cropped_resized = np.column_stack(
        [
            (uv_raw[:, 0] - u0) * (new_w / cw),
            (uv_raw[:, 1] - v0) * (new_h / ch),
        ]
    )

    # ✅ 正例：用同步更新后的 K' 反投影
    pts_recovered = cam_updated.unproject(uv_cropped_resized, pts_3d_gt[:, 2])
    err_updated_m = float(np.max(np.linalg.norm(pts_recovered - pts_3d_gt, axis=-1)))

    # ❌ 反例踩坑：在 224x224 图上预测出关键点后，误拿原始 640x480 的 K_0 直接反投影！
    pts_buggy = cam_raw.unproject(uv_cropped_resized, pts_3d_gt[:, 2])
    err_buggy_cm = float(np.mean(np.linalg.norm(pts_buggy - pts_3d_gt, axis=-1)) * 100.0)

    assert err_updated_m < 1e-13, f"Updated K unprojection error too large: {err_updated_m}"
    assert err_buggy_cm > 15.0
    print("\n[1] 图像 Crop + Resize (640x480 -> ROI -> 224x224) 内参同步性校验:")
    print(f"  ✓ 同步变换后 K' 反投影最大三维误差 : {err_updated_m:.2e} m (机器精度零损失!)")
    print(f"  ⚠️ 漏改内参沿用原 K_0 平均三维误差  : {err_buggy_cm:.2f} cm (夹爪直接抓到空气里!)")

    # 2. 广角腕部相机桶形畸变影响评估与不动点去畸变验证
    # 典型广角镜头畸变系数: k1 = -0.28 (显著桶形畸变), k2 = 0.08, p1 = 0.002, p2 = -0.001, k3 = 0.0
    dist_coeffs = np.array([-0.28, 0.08, 0.002, -0.001, 0.0])
    gx, gy = np.meshgrid(np.linspace(-0.48, 0.48, 13), np.linspace(-0.36, 0.36, 10))
    grid_ideal_n = np.stack([gx, gy], axis=-1)
    grid_dist_n = distort_normalized(grid_ideal_n, dist_coeffs)
    grid_undist_n = undistort_normalized(grid_dist_n, dist_coeffs, n_iters=14)

    undist_residual = float(np.max(np.abs(grid_undist_n - grid_ideal_n)))
    assert undist_residual < 1e-10, f"Undistortion residual too high: {undist_residual}"

    # 计算在距离镜头 Z = 0.40 m 桌面边缘处，忽略去畸变造成的像素偏差与物理毫米误差
    uv_ideal_px = grid_ideal_n * np.array([cam_raw.fx, cam_raw.fy]) + np.array([cam_raw.cx, cam_raw.cy])
    uv_dist_px = grid_dist_n * np.array([cam_raw.fx, cam_raw.fy]) + np.array([cam_raw.cx, cam_raw.cy])
    edge_px_shift = float(np.max(np.linalg.norm(uv_dist_px - uv_ideal_px, axis=-1)))
    z_table = 0.40
    edge_3d_err_mm = float(np.max(np.linalg.norm((grid_dist_n - grid_ideal_n) * z_table, axis=-1)) * 1000.0)

    print(f"\n[2] 广角镜头畸变 (k1=-0.28) 在 Z=0.40m 工作距离下的定量影响:")
    print(f"  ⚠️ 未去畸变画面四角最大像素偏移 : {edge_px_shift:.1f} px -> 导致边缘抓取偏出 **{edge_3d_err_mm:.2f} mm**！")
    print(f"  ✓ 14 步不动点去畸变恢复射线精度 : {undist_residual:.2e} (< 1e-10)")

    # 3. 可视化：左图畸变桶形网格 vs 理想网格与校正点，右图漏改内参导致的三维点云巨幅偏移对比
    fig = plt.figure(figsize=(14.6, 5.3))

    ax1 = fig.add_subplot(1, 2, 1)
    for r in range(grid_ideal_n.shape[0]):
        ax1.plot(uv_ideal_px[r, :, 0], uv_ideal_px[r, :, 1], "k:", lw=0.9, alpha=0.5)
        ax1.plot(uv_dist_px[r, :, 0], uv_dist_px[r, :, 1], "-", color="#e74c3c", lw=1.4, alpha=0.8)
    for c in range(grid_ideal_n.shape[1]):
        ax1.plot(uv_ideal_px[:, c, 0], uv_ideal_px[:, c, 1], "k:", lw=0.9, alpha=0.5)
        ax1.plot(uv_dist_px[:, c, 0], uv_dist_px[:, c, 1], "-", color="#e74c3c", lw=1.4, alpha=0.8)
    uv_undist_px = grid_undist_n * np.array([cam_raw.fx, cam_raw.fy]) + np.array([cam_raw.cx, cam_raw.cy])
    ax1.scatter(uv_undist_px[..., 0], uv_undist_px[..., 1], color="#27ae60", s=16, zorder=4, label="Undistorted Points (Exact Match)")
    ax1.plot([], [], "k:", label="Ideal Pinhole Grid")
    ax1.plot([], [], "-", color="#e74c3c", label=f"Barrel Distorted (Corner Err={edge_px_shift:.1f}px)")
    ax1.invert_yaxis()
    ax1.set_title("Lens Barrel Distortion vs Undistorted Grid (640x480)", fontsize=10.8)
    ax1.set_xlabel("Pixel Column u (px)")
    ax1.set_ylabel("Pixel Row v (px)")
    ax1.legend(loc="lower right", fontsize=8.0)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.scatter(pts_3d_gt[:, 0], pts_3d_gt[:, 1], pts_3d_gt[:, 2], color="k", marker="+", s=65, label="Ground-Truth 3D Points")
    ax2.scatter(pts_recovered[:, 0], pts_recovered[:, 1], pts_recovered[:, 2], color="#27ae60", s=26, alpha=0.85, label="Unprojected with Updated K'")
    ax2.scatter(pts_buggy[:, 0], pts_buggy[:, 1], pts_buggy[:, 2], color="#e74c3c", marker="^", s=28, alpha=0.8, label="Buggy: Stale Original K_0!")
    ax2.set_title("3D Back-Projection After Crop+Resize: Updated K' vs Stale K_0", fontsize=10.5)
    ax2.set_xlabel("X_cam (m)")
    ax2.set_ylabel("Y_cam (m)")
    ax2.set_zlabel("Z_cam (m)")
    ax2.legend(loc="upper left", fontsize=8.0)
    ax2.view_init(elev=22, azim=-50)

    fig.tight_layout()
    print("\n[3] 保存相机内参变换与镜头畸变校正图:")
    save_fig(fig, phase=5, filename="01_intrinsics_crop_and_distortion.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 对 RGB-D 图像做 Resize 缩放时，RGB 图可以用双线性/双三次插值，深度图 `depth` 也能用双线性插值吗？")
    print("A1: 绝对禁止！在杯子边缘 (z=0.4m) 与背景墙 (z=1.5m) 交界处，双线性插值会凭空造出 `z = 0.95m` 的半空悬浮鬼影点")
    print("    (Flying Pixels)！深度图和实例分割掩码缩放一律必须使用最近邻插值 (`INTER_NEAREST`)。")
    print("\nQ2: 如果相机图像做了水平镜像翻转 (`flip_horizontal`)，内参矩阵 K 需要怎么改？")
    print("A2: 水平翻转等价于 `u' = (W - 1) - u`，不仅主点变成 `cx' = (W - 1) - cx`，还会将右手相机系变成左手镜像系！")
    print("    因此在需要精确三维几何反投影的管线中，严禁在数据增强后直接套标准针孔公式而不翻转 u 坐标。")


if __name__ == "__main__":
    main()
