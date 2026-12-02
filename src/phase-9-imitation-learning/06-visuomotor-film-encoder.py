"""
06 - 视觉运动编码器精髓：双视角相机 (全局+腕部)、Spatial Softmax 亚像素关键点定位与 FiLM 状态融合
========================================================================================================

概念引入（为什么图像分类神技 `GlobalAvgPool` 一搬到机械臂抓取上就变“睁眼瞎”？）：
    ResNet 最后一层的全局平均池化 (`AdaptiveAvgPool2d(1)`) 天生为了**平移不变性**设计——猫在左上角还是右下角都叫猫！
    但机械臂抓螺丝钉恰恰要求极致的**平移等变性 (Translation Equivariance)**：偏 5 毫米就会夹空！
    现代视觉运动策略（Diffusion Policy / Levine 系标配）靠三大黄金组件打通像素到毫米的桥梁：
      1. **`SpatialSoftmax` 空间期望关键点层 (`[B, C, H, W] -> [B, 2C]`)**：
         对每个通道特征图求二维 Softmax 概率分布，直接算出高响应区域亚像素期望坐标 `(E[x], E[y]) ∈ [-1, 1]^2`！
      2. **全局第三人称相机 + 腕部手眼相机 (`Eye-to-Hand + Eye-in-Hand`) 双视角互补**：
         当机械臂大臂自身挡住顶部全局相机视线时，跟随夹爪移动的腕部特写相机依然看得清清楚楚！
      3. **`GroupNorm` + `FiLM` 本体关节状态融合**：将关节角 `q_t` 调制进视觉特征，实现多模态对齐！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从零实现无参数亚像素定位神器 `SpatialSoftmax` 与双视角 FiLM 视觉运动编码器
# ============================================================================


class SpatialSoftmax(nn.Module):
    """
    Levine et al. JMLR 2016 / Diffusion Policy 核心视觉池化层：
        输入特征图 `[B, C, H, W]` -> 输出每个通道的归一化期望二维关键点 `[B, 2*C]`！
    """

    def __init__(self, temperature: float = 1.0, learnable_temp: bool = True) -> None:
        super().__init__()
        if learnable_temp:
            self.log_temp = nn.Parameter(torch.tensor(float(np.log(temperature))))
        else:
            self.register_buffer("log_temp", torch.tensor(float(np.log(temperature))))

    def forward_with_attention(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, H, W = feat.shape
        temp = self.log_temp.exp().clamp(min=1e-3)
        prob = F.softmax(feat.reshape(B, C, H * W) / temp, dim=-1).view(B, C, H, W)

        xs = torch.linspace(-1.0, 1.0, W, device=feat.device, dtype=feat.dtype)
        ys = torch.linspace(-1.0, 1.0, H, device=feat.device, dtype=feat.dtype)
        exp_x = (prob.sum(dim=2) * xs.view(1, 1, W)).sum(dim=-1)  # [B, C]
        exp_y = (prob.sum(dim=3) * ys.view(1, 1, H)).sum(dim=-1)  # [B, C]
        keypoints = torch.cat([exp_x, exp_y], dim=-1)             # [B, 2C]
        return keypoints, prob

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        kp, _ = self.forward_with_attention(feat)
        return kp


class DualViewVisuomotorPolicy(nn.Module):
    """对比 `pool_type='spatial_softmax'` vs `'global_avg_pool'`，以及单全局相机 vs 全局+腕部双相机"""

    def __init__(self, pool_type: str = "spatial_softmax", use_wrist_cam: bool = True, num_channels: int = 16) -> None:
        super().__init__()
        assert pool_type in ("spatial_softmax", "global_avg_pool")
        self.pool_type = pool_type
        self.use_wrist_cam = use_wrist_cam

        def make_cam_stem() -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),  # 40 -> 20
                nn.GroupNorm(4, 16),
                nn.SiLU(),
                nn.Conv2d(16, num_channels, kernel_size=3, stride=1, padding=1),  # 20 -> 20
                nn.GroupNorm(4, num_channels),
            )

        self.global_stem = make_cam_stem()
        self.wrist_stem = make_cam_stem()
        self.ssm_global = SpatialSoftmax(temperature=0.2)
        self.ssm_wrist = SpatialSoftmax(temperature=0.2)

        feat_per_cam = (2 * num_channels) if pool_type == "spatial_softmax" else num_channels
        vis_dim = feat_per_cam * (2 if use_wrist_cam else 1)

        # FiLM 条件层：用本体关节/夹爪坐标 `q_proprio ∈ R^2` 调制融合后的视觉特征！
        self.proprio_film = nn.Linear(2, 2 * vis_dim)
        self.policy_head = nn.Sequential(
            nn.Linear(vis_dim + 2, 64),
            nn.SiLU(),
            nn.Linear(64, 2),  # 输出精确抓取移动向量 Δp_xy ∈ R^2
        )

    def forward(self, img_global: torch.Tensor, img_wrist: torch.Tensor, q_proprio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fg = self.global_stem(img_global)
        if self.pool_type == "spatial_softmax":
            vg, attn_g = self.ssm_global.forward_with_attention(fg)
        else:
            vg = F.silu(fg).mean(dim=(-2, -1))
            attn_g = F.softmax(fg.reshape(fg.shape[0], fg.shape[1], -1), dim=-1).view_as(fg)

        if self.use_wrist_cam:
            fw = self.wrist_stem(img_wrist)
            vw = self.ssm_wrist(fw) if self.pool_type == "spatial_softmax" else F.silu(fw).mean(dim=(-2, -1))
            vis_vec = torch.cat([vg, vw], dim=-1)
        else:
            vis_vec = vg

        gamma, beta = self.proprio_film(q_proprio).chunk(2, dim=-1)
        modulated_vis = (1.0 + gamma) * vis_vec + beta
        pred_delta = self.policy_head(torch.cat([modulated_vis, q_proprio], dim=-1))
        return pred_delta, attn_g


# ============================================================================
# 第二部分：生成合成双视角桌面精细对准数据集（含全局视角随机遮挡块模拟机械臂自身遮挡！）
# ============================================================================


def render_synthetic_dual_cam_dataset(
    n_samples: int, occlude_global_prob: float = 0.0, seed: int = 0
) -> dict[str, torch.Tensor]:
    """
    工作台范围 `[-0.25, +0.25]^2 m`，分辨率 `40×40`：
      - `img_global`：俯视全场（红色方块为目标螺母 `p_obj`，蓝色圆点为夹爪当前位置 `p_grip`），
        以 `occlude_global_prob` 概率在目标上方出现黑色大臂阴影遮挡块！
      - `img_wrist`：固定在夹爪正下方的 `[-0.12, +0.12]^2 m` 局部高倍率腕部特写相机（永不被大臂顶部挡住！）
      - 监督目标：精确相对位移向量 `target_delta = p_obj - p_grip`！
    """
    rng = np.random.default_rng(seed)
    H = W = 40
    gy, gx = np.meshgrid(np.linspace(-0.25, 0.25, H), np.linspace(-0.25, 0.25, W), indexing="ij")
    wy, wx = np.meshgrid(np.linspace(-0.14, 0.14, H), np.linspace(-0.14, 0.14, W), indexing="ij")

    imgs_g = np.zeros((n_samples, 3, H, W), dtype=np.float32)
    imgs_w = np.zeros((n_samples, 3, H, W), dtype=np.float32)
    proprios = np.zeros((n_samples, 2), dtype=np.float32)
    deltas = np.zeros((n_samples, 2), dtype=np.float32)

    for i in range(n_samples):
        p_grip = rng.uniform(-0.14, 0.14, size=2).astype(np.float32)
        rel = rng.uniform(-0.10, 0.10, size=2).astype(np.float32)
        p_obj = np.clip(p_grip + rel, -0.21, 0.21)

        # 1) 渲染全局俯视图
        obj_mask_g = np.exp(-((gx - p_obj[0]) ** 2 + (gy - p_obj[1]) ** 2) / (2.0 * 0.018**2))
        grip_mask_g = np.exp(-((gx - p_grip[0]) ** 2 + (gy - p_grip[1]) ** 2) / (2.0 * 0.016**2))
        imgs_g[i, 0] = obj_mask_g
        imgs_g[i, 2] = grip_mask_g
        imgs_g[i, 1] = 0.08  # 桌面底色

        if rng.random() < occlude_global_prob:
            # 模拟大臂横穿俯视镜头挡住目标区域！
            ox0 = int((p_obj[0] + 0.25) / 0.50 * W)
            oy0 = int((p_obj[1] + 0.25) / 0.50 * H)
            imgs_g[i, :, max(0, oy0 - 5) : min(H, oy0 + 6), max(0, ox0 - 5) : min(W, ox0 + 6)] = 0.02

        # 2) 渲染腕部眼在手上 (Eye-in-Hand) 局部相机：以 `p_grip` 为图像中心！
        rel_true = p_obj - p_grip
        obj_mask_w = np.exp(-((wx - rel_true[0]) ** 2 + (wy - rel_true[1]) ** 2) / (2.0 * 0.014**2))
        crosshair_w = np.exp(-(wx**2 + wy**2) / (2.0 * 0.010**2))
        imgs_w[i, 0] = obj_mask_w
        imgs_w[i, 1] = 0.4 * crosshair_w
        imgs_w[i, 2] = crosshair_w

        proprios[i] = p_grip
        deltas[i] = rel_true

    return {
        "img_g": torch.from_numpy(imgs_g),
        "img_w": torch.from_numpy(imgs_w),
        "q": torch.from_numpy(proprios),
        "delta": torch.from_numpy(deltas),
    }


def train_vis_model(model: DualViewVisuomotorPolicy, train_ds: dict[str, torch.Tensor], epochs: int = 90) -> list[float]:
    opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
    curve = []
    N = train_ds["q"].shape[0]
    for _ in range(epochs):
        perm = torch.randperm(N)
        ep_err_mm, n_b = 0.0, 0
        for s in range(0, N, 64):
            idx = perm[s : s + 64]
            pred, _ = model(train_ds["img_g"][idx], train_ds["img_w"][idx], train_ds["q"][idx])
            loss = F.mse_loss(pred, train_ds["delta"][idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                err_mm = torch.linalg.norm(pred - train_ds["delta"][idx], dim=-1).mean().item() * 1000.0
            ep_err_mm += err_mm
            n_b += 1
        curve.append(ep_err_mm / n_b)
    return curve


def eval_error_mm(model: DualViewVisuomotorPolicy, ds: dict[str, torch.Tensor]) -> float:
    model.eval()
    with torch.no_grad():
        pred, _ = model(ds["img_g"], ds["img_w"], ds["q"])
        return float(torch.linalg.norm(pred - ds["delta"], dim=-1).mean().item() * 1000.0)


def main() -> None:
    print("=" * 78)
    print("Phase 9 - 06: 视觉运动编码器 —— Spatial Softmax 亚像素定位与双相机遮挡互补")
    print("=" * 78)

    torch.set_num_threads(1)
    torch.manual_seed(42)
    train_ds = render_synthetic_dual_cam_dataset(480, occlude_global_prob=0.35, seed=1)
    test_clean = render_synthetic_dual_cam_dataset(128, occlude_global_prob=0.0, seed=2)
    test_occluded = render_synthetic_dual_cam_dataset(128, occlude_global_prob=1.0, seed=3)

    # 1) GlobalAvgPool (单全局视角)：演示空间池化丢失坐标灾难
    m_gap = DualViewVisuomotorPolicy(pool_type="global_avg_pool", use_wrist_cam=False)
    c_gap = train_vis_model(m_gap, train_ds)

    # 2) SpatialSoftmax (仅单全局视角)：无遮挡极准，但遭遇俯视遮挡会失明
    m_ssm_single = DualViewVisuomotorPolicy(pool_type="spatial_softmax", use_wrist_cam=False)
    c_ssm_single = train_vis_model(m_ssm_single, train_ds)

    # 3) SpatialSoftmax + 全局&腕部双相机 + FiLM (现代工业顶配)：无惧俯视完全遮挡！
    m_ssm_dual = DualViewVisuomotorPolicy(pool_type="spatial_softmax", use_wrist_cam=True)
    c_ssm_dual = train_vis_model(m_ssm_dual, train_ds)

    err_gap_clean = eval_error_mm(m_gap, test_clean)
    err_single_clean = eval_error_mm(m_ssm_single, test_clean)
    err_single_occ = eval_error_mm(m_ssm_single, test_occluded)
    err_dual_clean = eval_error_mm(m_ssm_dual, test_clean)
    err_dual_occ = eval_error_mm(m_ssm_dual, test_occluded)

    assert err_single_clean < 0.35 * err_gap_clean, f"SpatialSoftmax must beat GlobalAvgPool: {err_single_clean:.1f} vs {err_gap_clean:.1f}"
    assert err_dual_occ < 0.25 * err_single_occ and err_dual_occ < 6.0, (
        f"Dual camera must survive overhead occlusion: dual={err_dual_occ:.2f}mm vs single={err_single_occ:.2f}mm"
    )

    print("\n[1] 视觉池化机制与双视角相机消融实验 (单位: 毫米 mm):")
    print(f"  ⚠️ GlobalAvgPool 单全局相机     : 无遮挡定位误差 = **{err_gap_clean:5.2f} mm** (全局平均抹平了物体空间坐标！)")
    print(f"  ✓ SpatialSoftmax 单全局相机    : 无遮挡定位误差 = **{err_single_clean:5.2f} mm** | 遭遇俯视遮挡退化至 {err_single_occ:5.2f} mm")
    print(f"  🚀 SpatialSoftmax 全局+腕部双摄 : 无遮挡误差 = **{err_dual_clean:5.2f} mm** | **100% 俯视遮挡下误差仍仅 {err_dual_occ:5.2f} mm**！")

    # 提取一张样本展示全局相机被遮挡时、腕部相机与 Spatial Softmax 学习出的关键点热力图！
    with torch.no_grad():
        _, attn_maps = m_ssm_single(test_clean["img_g"][0:1], test_clean["img_w"][0:1], test_clean["q"][0:1])
        kp_coords = m_ssm_single.ssm_global(m_ssm_single.global_stem(test_clean["img_g"][0:1]))[0].numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.9))

    axes[0].plot(c_gap, "--", color="#e74c3c", lw=2.2, label="GlobalAvgPool (Spatial Blindness)")
    axes[0].plot(c_ssm_single, "-.", color="#2980b9", lw=2.2, label="SpatialSoftmax (Global Cam Only)")
    axes[0].plot(c_ssm_dual, "-", color="#27ae60", lw=2.6, label="SpatialSoftmax + Wrist Cam + FiLM")
    axes[0].set_title("Training Localization Error (Mixed Occlusion)", fontsize=10.2)
    axes[0].set_xlabel("Training Epoch")
    axes[0].set_ylabel("Mean 2D Grasp Error (mm)")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8.0)

    # 中图：可视化全局图像上自动涌现的 Spatial Softmax 关键点期望坐标
    rgb_vis = np.transpose(test_clean["img_g"][0].numpy(), (1, 2, 0))
    axes[1].imshow(np.clip(rgb_vis * 1.15, 0.0, 1.0), extent=[-0.25, 0.25, 0.25, -0.25])
    C_ch = len(kp_coords) // 2
    kpx = kp_coords[:C_ch] * 0.25
    kpy = kp_coords[C_ch:] * 0.25
    axes[1].scatter(kpx, kpy, marker="+", s=95, c="#f1c40f", linewidths=2.0, label="Learned SpatialSoftmax Keypoints")
    axes[1].set_title("Learned Sub-Pixel Keypoints on Overhead RGB", fontsize=10.2)
    axes[1].set_xlabel("Tabletop X (m)")
    axes[1].set_ylabel("Tabletop Y (m)")
    axes[1].legend(loc="lower right", fontsize=8.0)

    # 右图：柱状对比无遮挡 vs 俯视遮挡下三种架构精度
    x_pos = np.arange(3)
    labels = ["GlobalAvgPool\n(Overhead)", "SpatialSoftmax\n(Overhead Only)", "SpatialSoftmax\n(Global + Wrist)"]
    clean_vals = [err_gap_clean, err_single_clean, err_dual_clean]
    occ_vals = [eval_error_mm(m_gap, test_occluded), err_single_occ, err_dual_occ]

    axes[2].bar(x_pos - 0.17, clean_vals, width=0.33, color="#2980b9", label="Clean View Error (mm)")
    axes[2].bar(x_pos + 0.17, occ_vals, width=0.33, color="#e67e22", label="Overhead Occluded Error (mm)")
    axes[2].set_xticks(x_pos, labels, fontsize=8.5)
    axes[2].set_title("Localization Error Under Arm Self-Occlusion", fontsize=10.2)
    axes[2].set_ylabel("Mean Localization Error (mm)")
    axes[2].grid(True, axis="y", ls="--", alpha=0.35)
    axes[2].legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    print("\n[2] 保存视觉运动编码器 Spatial Softmax 与双摄抗遮挡三联图:")
    save_fig(fig, phase=9, filename="06_visuomotor_spatial_softmax_film.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 训练视觉运动策略时，为什么几乎所有顶级代码库（Diffusion Policy / RoboMimic）都把 `RandomCrop`（随机裁剪 90%~95% 分辨率）列为必开增强？")
    print("A1: 仅 50~100 条人类演示极易让 CNN 死记硬背背景桌角某颗像素的绝对坐标过拟合！轻微随机平移裁剪 (`RandomCrop`)")
    print("    强迫卷积核真正追踪目标物体自身的局部纹理边缘，实测可让真机成功率暴涨 20%~40%！")
    print("\nQ2: 如果任务只有腕部相机、完全去掉全局相机，会有什么短板？")
    print("A2: 腕部相机视野极窄（类似拿着放大镜找钥匙）！如果开局目标不在腕部视野内，机器人不知道该往左还是往右转头寻找；")
    print("    因此工业标准永远是：**全局相机负责粗定位导航，腕部相机负责最后 5 厘米亚毫米级对准插入**！")


if __name__ == "__main__":
    main()
