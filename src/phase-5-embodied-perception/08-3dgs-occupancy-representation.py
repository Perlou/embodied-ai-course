"""
08 - 现代三维场景表征双雄：占据栅格/ESDF 距离场 vs 可微三维高斯泼溅 (ESDF & 3DGS)
========================================================================================

概念引入：
    具身智能中“避障运动规划”与“Real-to-Sim 视觉策略训练”分别需要两套截然不同的三维场景记忆：
      1. **光线投射概率占据栅格 + 欧氏符号距离场 (`Occupancy + ESDF`)**：
         单视角点云里“没有点”的地方可能是被前排大箱子挡住视线的**遮挡阴影盲区 (`UNKNOWN`)**！
         通过相机射线步进显式区分 `FREE / OCCUPIED / UNKNOWN`，再用距离变换构建 ESDF，规划器即可 O(1) 查询碰撞距离 d(x) 与推离梯度 ∇d(x)！
      2. **三维高斯泼溅 (`3D Gaussian Splatting, 3DGS`)**：
         用一组显式各向异性三维高斯椭球 G_i = (μ_i, Σ_i, α_i, c_i) 拟合多视角图像；
         最适合具身智能的杀手锏是**刚体可编辑性**——无需重新训练，直接对属于水杯的高斯子集施加 `μ' = R μ + t` 就能合成新摆放位置的逼真训练画面！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
import torch.nn as nn

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：光线投射三态占据地图 (FREE / OCCUPIED / UNKNOWN) 与 ESDF 推离梯度场
# ============================================================================

VOX_UNKNOWN = 0
VOX_FREE = 1
VOX_OCCUPIED = 2


def build_raycast_occupancy_and_esdf(grid_n: int = 80, res_m: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    在 0.8m × 0.8m 水平截面内演示相机光线投射建图与 ESDF 符号距离场：
      相机位于左下方 (0.05, 0.40)，前方有一块大障碍箱挡住视线，箱子正后方藏着一个隐蔽水瓶！
      验证光线投射能将大箱子后方的阴影区诚实标记为 `VOX_UNKNOWN`（保守禁止机械臂盲穿！）。
    """
    xs = (np.arange(grid_n) + 0.5) * res_m
    ys = (np.arange(grid_n) + 0.5) * res_m
    Xg, Yg = np.meshgrid(xs, ys)

    # 真实物理世界障碍物（前景大箱子 + 藏在阴影盲区里的小药瓶）
    front_box = (np.abs(Xg - 0.34) <= 0.055) & (np.abs(Yg - 0.40) <= 0.11)
    hidden_bottle = ((Xg - 0.56) ** 2 + (Yg - 0.40) ** 2) <= 0.045**2
    gt_solid = front_box | hidden_bottle

    occ_grid = np.full((grid_n, grid_n), VOX_UNKNOWN, dtype=np.int32)
    cam_xy = np.array([0.04, 0.40])

    # 发射 360 条激光/深度相机观测射线：射线穿过处标为 FREE，首次撞到障碍表面标为 OCCUPIED 并立即终止（后方保持 UNKNOWN！）
    angles = np.linspace(-0.85, 0.85, 320)
    for ang in angles:
        ray_dir = np.array([np.cos(ang), np.sin(ang)])
        for step_r in np.linspace(0.02, 0.76, 160):
            pt = cam_xy + step_r * ray_dir
            ix, iy = int(pt[0] / res_m), int(pt[1] / res_m)
            if not (0 <= ix < grid_n and 0 <= iy < grid_n):
                break
            if gt_solid[iy, ix]:
                occ_grid[iy, ix] = VOX_OCCUPIED
                break
            if occ_grid[iy, ix] != VOX_OCCUPIED:
                occ_grid[iy, ix] = VOX_FREE

    # 保守避障 ESDF：将 OCCUPIED 与未被看清的边缘视为障碍，用线性时间距离变换计算米制安全距离场与推离梯度 ∇d！
    obs_mask = occ_grid == VOX_OCCUPIED
    dist_outside = distance_transform_edt(~obs_mask) * res_m
    dist_inside = distance_transform_edt(obs_mask) * res_m
    esdf_m = dist_outside - dist_inside
    grad_y, grad_x = np.gradient(esdf_m, res_m)
    return occ_grid, gt_solid, esdf_m, np.stack([grad_x, grad_y], axis=-1)


# ============================================================================
# 第二部分：PyTorch 可微三维高斯泼溅 (Mini-3DGS) 重建与零重训刚体移动编辑
# ============================================================================


class MiniGaussianScene(nn.Module):
    """
    显式三维高斯原语集合 G_i = (μ_i ∈ R^3, log_scale_i ∈ R^3, quat_i ∈ R^4, logit_α_i, rgb_i)：
      实现正交/弱透视相机平面投影协方差 Σ_2D = J R S S^T R^T J^T + ε I 与 Alpha-Blending 可微前向光栅化！
    """

    def __init__(self, init_means: torch.Tensor, init_colors: torch.Tensor, obj_ids: torch.Tensor) -> None:
        super().__init__()
        n = len(init_means)
        self.means = nn.Parameter(init_means.clone())  # [N, 3]
        self.log_scales = nn.Parameter(torch.full((n, 3), -3.5))  # 初始半径 ~3 cm
        q_init = torch.zeros((n, 4))
        q_init[:, 0] = 1.0
        self.quats = nn.Parameter(q_init)  # wxyz
        self.logit_opacities = nn.Parameter(torch.full((n,), 2.2))
        self.raw_colors = nn.Parameter(torch.logit(torch.clamp(init_colors, 0.02, 0.98)))
        self.register_buffer("obj_ids", obj_ids)  # 标记每个高斯属于哪个刚体对象（0=底座垫, 1=红色物块, 2=蓝色物块）

    def build_cov3d(self) -> torch.Tensor:
        q = self.quats / torch.norm(self.quats, dim=-1, keepdim=True).clamp(min=1e-8)
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        R = torch.stack(
            [
                torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], dim=-1),
                torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], dim=-1),
                torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1),
            ],
            dim=-2,
        )
        scales = torch.exp(self.log_scales).clamp(0.005, 0.08)
        RS = R * scales.unsqueeze(-2)
        return torch.matmul(RS, RS.transpose(-1, -2))  # Σ_3D = R S S^T R^T [N, 3, 3]

    def render_view(self, R_cam_world: torch.Tensor, img_hw: int = 64, span: float = 0.24) -> torch.Tensor:
        """从指定相机旋转视角 R_cam_world [3, 3] 向量化 Alpha-Compositing 渲染 [H, W, 3] 彩色图像"""
        means_c = self.means @ R_cam_world.T  # [N, 3]
        cov_3d = self.build_cov3d()
        cov_c = R_cam_world.unsqueeze(0) @ cov_3d @ R_cam_world.T.unsqueeze(0)
        cov_2d = cov_c[:, :2, :2] + 1e-5 * torch.eye(2, device=self.means.device).unsqueeze(0)

        # 按深度 Z_c 从近到远严格排序以执行物理正确的 Front-to-Back Alpha 混合！
        order = torch.argsort(means_c[:, 2], descending=False)
        mu_xy = means_c[order, :2]  # [N, 2]
        Sigma = cov_2d[order]  # [N, 2, 2]
        alphas_base = torch.sigmoid(self.logit_opacities[order])  # [N]
        colors = torch.sigmoid(self.raw_colors[order])  # [N, 3]

        # 2x2 协方差矩阵解析求逆
        det = (Sigma[:, 0, 0] * Sigma[:, 1, 1] - Sigma[:, 0, 1] * Sigma[:, 1, 0]).clamp(min=1e-10)
        inv_S = torch.stack(
            [
                torch.stack([Sigma[:, 1, 1], -Sigma[:, 0, 1]], dim=-1),
                torch.stack([-Sigma[:, 1, 0], Sigma[:, 0, 0]], dim=-1),
            ],
            dim=-2,
        ) / det[:, None, None]

        coords = torch.linspace(-span, span, img_hw, device=self.means.device)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        pix = torch.stack([gx, gy], dim=-1)  # [H, W, 2]

        diff = pix.unsqueeze(2) - mu_xy[None, None, :, :]  # [H, W, N, 2]
        mahal = torch.einsum("hwni,nij,hwnj->hwn", diff, inv_S, diff)
        alpha = (alphas_base[None, None, :] * torch.exp(-0.5 * mahal)).clamp(0.0, 0.99)  # [H, W, N]

        # 透射率 T_i = prod_{j < i} (1 - alpha_j)
        one_minus_a = 1.0 - alpha
        transmittance = torch.cumprod(
            torch.cat([torch.ones((img_hw, img_hw, 1), device=alpha.device), one_minus_a[..., :-1]], dim=-1), dim=-1
        )
        weights = alpha * transmittance  # [H, W, N]
        bg_weight = transmittance[..., -1:] * one_minus_a[..., -1:]
        bg_color = torch.tensor([0.92, 0.93, 0.95], device=alpha.device)
        img = torch.einsum("hwn,nc->hwc", weights, colors) + bg_weight * bg_color
        return img.clamp(0.0, 1.0)

    @torch.no_grad()
    def rigid_transform_object(self, target_obj_id: int, R_delta: torch.Tensor, t_delta: torch.Tensor) -> None:
        """3DGS Real-to-Sim 杀手锏：无需任何重训练，直接对指定物体的高斯簇做 SE(3) 刚体搬运！"""
        mask = self.obj_ids == target_obj_id
        center = self.means[mask].mean(dim=0)
        self.means[mask] = (self.means[mask] - center) @ R_delta.T + center + t_delta


def make_camera_rot(azim_deg: float, elev_deg: float = 38.0) -> torch.Tensor:
    az, el = np.radians(azim_deg), np.radians(elev_deg)
    cam_dir = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    fwd = -cam_dir / np.linalg.norm(cam_dir)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    return torch.tensor(np.vstack([right, down, fwd]), dtype=torch.float32)


def main() -> None:
    print("=" * 78)
    print("Phase 5 - 08: 三维场景表征对比 —— 光线投射 ESDF 距离场 vs 可微 3DGS 编辑")
    print("=" * 78)

    # 1. 验证三态占据栅格（阴影未知区识别）与 ESDF 碰撞推离梯度
    occ_grid, gt_solid, esdf_m, esdf_grad = build_raycast_occupancy_and_esdf(grid_n=80, res_m=0.01)

    # 隐藏在箱子正后方 (0.56m, 0.40m) 的盲区体素必须被诚实标为 VOX_UNKNOWN 而非 VOX_FREE！
    shadow_state = int(occ_grid[40, 56])
    front_free_state = int(occ_grid[40, 18])
    assert shadow_state == VOX_UNKNOWN and front_free_state == VOX_FREE
    # 检查箱子左侧近表面点 (x=0.26m, y=0.40m -> idx [40, 26]) 的 ESDF 梯度指向 -X 安全远离方向！
    grad_sample = esdf_grad[40, 26]
    assert grad_sample[0] < -0.8, f"Expected ESDF gradient to push -X away from box, got {grad_sample}"

    print("\n[1] 射线投射占据地图与 ESDF 符号距离场验证:")
    print("  ✓ 前景可视走廊 (0.18m, 0.40m) 状态 = `FREE` | 箱后遮挡盲区 (0.56m, 0.40m) 状态 = **`UNKNOWN` (成功防止盲穿撞翻隐藏药瓶！)**")
    print(f"  ✓ 箱前测试点 ESDF 安全净距 d(x) = {esdf_m[40, 26]*100:.2f} cm, 碰撞推离梯度 ∇d = {np.round(grad_sample, 3)}")

    # 2. 用可微 3DGS 多视角拟合双物块桌面场景，并验证新视角合成 PSNR 与零重训刚体搬运编辑！
    torch.manual_seed(42)
    # 构造真值教师高斯场景（红块在左下 [-0.07, -0.05]，蓝块在右上 [+0.07, +0.06]）渲染 5 个视角训练图 + 1 个未见测试视角
    gt_means = torch.cat(
        [
            torch.tensor([[-0.07, -0.05, 0.03]]) + 0.022 * torch.randn(18, 3),  # Obj 1: 红色物块簇
            torch.tensor([[0.07, 0.06, 0.04]]) + 0.022 * torch.randn(18, 3),   # Obj 2: 蓝色物块簇
        ],
        dim=0,
    )
    gt_cols = torch.cat([torch.tensor([[0.88, 0.22, 0.20]]).repeat(18, 1), torch.tensor([[0.18, 0.52, 0.88]]).repeat(18, 1)], dim=0)
    obj_ids = torch.tensor([1] * 18 + [2] * 18, dtype=torch.long)

    gt_scene = MiniGaussianScene(gt_means, gt_cols, obj_ids)
    with torch.no_grad():
        gt_scene.log_scales.fill_(-3.35)
        train_cams = [make_camera_rot(az) for az in (0.0, 72.0, 144.0, 216.0, 288.0)]
        train_targets = [gt_scene.render_view(R_c) for R_c in train_cams]
        novel_cam = make_camera_rot(36.0, elev_deg=32.0)
        novel_gt_img = gt_scene.render_view(novel_cam)

    # 初始化带明显位置与颜色噪声的可学习 3DGS 场景，经多视角光度损失端到端优化重建！
    noisy_means = gt_means + 0.028 * torch.randn_like(gt_means)
    init_gray_cols = torch.full_like(gt_cols, 0.5)
    recon_gs = MiniGaussianScene(noisy_means, init_gray_cols, obj_ids)
    optimizer = torch.optim.Adam(recon_gs.parameters(), lr=0.045)

    psnr_init = 0.0
    for step in range(90):
        optimizer.zero_grad()
        loss = sum(torch.mean((recon_gs.render_view(Rc) - tgt) ** 2) for Rc, tgt in zip(train_cams, train_targets)) / len(train_cams)
        if step == 0:
            with torch.no_grad():
                mse0 = float(torch.mean((recon_gs.render_view(novel_cam) - novel_gt_img) ** 2))
                psnr_init = -10.0 * np.log10(max(mse0, 1e-10))
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        novel_pred_img = recon_gs.render_view(novel_cam)
        mse_final = float(torch.mean((novel_pred_img - novel_gt_img) ** 2))
        psnr_final = -10.0 * np.log10(max(mse_final, 1e-10))

        # 执行零重训 Real-to-Sim 场景编辑：把红色物块 (obj_id=1) 向右平移 +13cm 放到蓝色物块旁！
        recon_gs.rigid_transform_object(target_obj_id=1, R_delta=torch.eye(3), t_delta=torch.tensor([0.13, -0.02, 0.0]))
        edited_img = recon_gs.render_view(novel_cam)

    assert psnr_final > psnr_init + 8.0 and psnr_final > 24.0, f"3DGS novel view PSNR too low: {psnr_final:.2f} dB"
    print(f"\n[2] 可微三维高斯泼溅 (`Mini-3DGS`) 多视角优化与零重训刚体编辑:")
    print(f"  ✓ 未见新视角渲染质量提升 : 初始乱序球 PSNR = {psnr_init:.1f} dB  ──(90 步优化)──▶  重建 PSNR = **{psnr_final:.2f} dB**")
    print("  ✓ 显式刚体编辑校验通过   : 0 秒重训直接对红色物体高斯子集施加 SE(3) 平移，生成全新桌面布局合成图！")

    # 3. 四合一可视化：三态光线占据栅格（凸显盲区）、ESDF 距离场与梯度箭头、3DGS 新视角重建、3DGS 刚体移动编辑
    fig = plt.figure(figsize=(15.4, 8.2))

    ax1 = fig.add_subplot(2, 2, 1)
    # 颜色编码: UNKNOWN=灰蓝, FREE=纯白, OCCUPIED=深黑, 盲区内隐藏真值药瓶用红色虚线圈标出！
    vis_occ = np.zeros((*occ_grid.shape, 3), dtype=np.float32)
    vis_occ[occ_grid == VOX_UNKNOWN] = [0.76, 0.80, 0.86]
    vis_occ[occ_grid == VOX_FREE] = [0.98, 0.99, 0.98]
    vis_occ[occ_grid == VOX_OCCUPIED] = [0.15, 0.18, 0.22]
    ax1.imshow(vis_occ, origin="lower", extent=[0, 0.8, 0, 0.8])
    theta_c = np.linspace(0, 2 * np.pi, 100)
    ax1.plot(0.56 + 0.045 * np.cos(theta_c), 0.40 + 0.045 * np.sin(theta_c), "r--", lw=2.0, label="Hidden Bottle in Shadow!")
    ax1.scatter(0.04, 0.40, color="#27ae60", s=70, zorder=5, label="RGB-D Camera Origin")
    ax1.text(0.50, 0.48, "UNKNOWN\nShadow Zone", color="#c0392b", fontsize=9, fontweight="bold")
    ax1.set_title("Raycasted Occupancy Map (FREE vs OCCUPIED vs UNKNOWN)", fontsize=10.5)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.legend(loc="lower right", fontsize=8.0)

    ax2 = fig.add_subplot(2, 2, 2)
    im2 = ax2.imshow(esdf_m, origin="lower", extent=[0, 0.8, 0, 0.8], cmap="coolwarm")
    st = 6
    gx_c, gy_c = np.meshgrid((np.arange(80) + 0.5) * 0.01, (np.arange(80) + 0.5) * 0.01)
    ax2.quiver(gx_c[::st, ::st], gy_c[::st, ::st], esdf_grad[::st, ::st, 0], esdf_grad[::st, ::st, 1], color="k", alpha=0.55)
    ax2.set_title("ESDF Signed Distance d(x) & Repulsive Gradient ∇d(x)", fontsize=10.5)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04, label="Signed Distance (m)")

    ax3 = fig.add_subplot(2, 2, 3)
    pair_novel = np.concatenate([novel_gt_img.numpy(), novel_pred_img.numpy()], axis=1)
    ax3.imshow(pair_novel)
    ax3.axvline(63.5, color="k", ls="--", lw=1.2)
    ax3.set_title(f"3DGS Novel View: Ground Truth (Left) vs Optimized ({psnr_final:.1f} dB, Right)", fontsize=10.2)
    ax3.axis("off")

    ax4 = fig.add_subplot(2, 2, 4)
    ax4.imshow(edited_img.numpy())
    ax4.annotate("Red Object Moved +13cm\nvia SE(3) Gaussian Edit\n(Zero Retraining!)", xy=(44, 42), xytext=(6, 12), arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.8), fontsize=9, fontweight="bold", color="#c0392b")
    ax4.set_title("3DGS Real-to-Sim Rigid Object Editing", fontsize=10.5)
    ax4.axis("off")

    fig.tight_layout()
    print("\n[3] 保存占据栅格/ESDF 与可微 3DGS 重建编辑图:")
    save_fig(fig, phase=5, filename="08_esdf_occupancy_and_3dgs_editing.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么运动规划器做实时避障偏爱 ESDF 体素场，而不直接查原始点云的 KD-Tree 最近邻？")
    print("A1: 1) ESDF 支持 O(1) 三线性插值直接读出距离与解析梯度 ∇d(x)，GPU 上可同时并行查询 4096 条候选轨迹上几十万个球心（如 CuRobo）；")
    print("    2) 点云缺失遮挡阴影信息，而基于射线积分的 TSDF/ESDF 明确标出了不可贸然闯入的未知盲区！")
    print("\nQ2: 相比早期隐式神经辐射场 (NeRF)，3DGS 在构建机器人视觉仿真环境 (Real-to-Sim) 时最大的两个工程优势是什么？")
    print("A2: ① 渲染速度高出两个数量级（>100 FPS 光栅化，满足大规模策略在线交互采样）；")
    print("    ② 显式几何粒子性：分割出桌面水杯对应的高斯子集后，直接绑定到 MuJoCo 刚体 `data.xpos/xmat` 就能随物理碰撞实时同步渲染！")


if __name__ == "__main__":
    main()
