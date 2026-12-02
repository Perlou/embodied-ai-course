"""
03 - 动作条件视觉特征世界模型 (DINO-WM 思想)：空间特征网格预测、反事实可控性诊断与零样本视觉目标规划
====================================================================================================

概念引入（Zhou et al., 2024 DINO-WM —— 为什么不能直接信视频生成模型的 MSE/PSNR？怎么防止“动作忽略症”？）：
    1. **为什么预测冻结视觉基础模型特征网格 (`Spatial Patch Grid F_t ∈ R^{H×W×D}`) 比预测像素快百倍又更准？**
       像素级扩散生成一帧要几秒，且容易把算力全花在墙面阴影细节上；而预测紧凑空间特征网格只需几毫秒，天然聚焦物体几何位置！
    2. 💀 **视频世界模型头号假阳性陷阱 —— “照抄上一帧捷径 / 动作忽略症” (`Causal Confusion / Copy-Shortcut`)**：
       由于 30Hz 视频相邻两帧 `F_{t+1}` 与 `F_t` 有 92% 区域完全静止重合，一个**彻底无视输入动作 `a_t`、直接输出 `F̂_{t+1} = F_t`**
       的废柴恒等映射模型，在验证集上的单步 MSE 依然极低！一旦拿去做 MPC 规划，所有候选动作评分全一样，当场瘫痪！
    3. ✅ **上线前强制单测 —— 反事实对偶动作敏感度 (`||F̂(F_t, +a) - F̂(F_t, -a)||_2`)**：
       本脚本对比“无动作调制捷径模型”与“AdaLN/FiLM 残差差分特征世界模型 (`F̂_{t+1} = F_t + Δg_ψ(F_t, a_t)`)”，
       并演示**仅凭一张目标摆放照片 `I_goal`（零奖励函数！）** 直接通过特征距离 `||F̂_{t+H} - F_goal||_2^2` 驱动机械臂把物块推到位！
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
# 第一部分：构建合成桌面物块空间特征网格编码器（模拟冻结 DINOv2 8×8 Patch Feature Map）
# ============================================================================


class FrozenSpatialPatchExtractor:
    """
    将桌面物块连续二维坐标 `p ∈ [-0.5, +0.5]^2` 映射为 `8 × 8 × 8` 空间语义特征网格 `F_t`：
      - 通道 0..3 编码物块高斯激活与边缘方向响应；通道 4..7 编码高能静态桌面背景纹理！
      - 注意：静态背景占总能量 85% 以上，完美复现真实视频中“抄上一帧就能拿极低 MSE”的诱惑陷阱！
    """

    def __init__(self, grid_size: int = 8) -> None:
        self.G = grid_size
        rng = np.random.default_rng(123)
        gy, gx = np.meshgrid(np.linspace(-0.5, 0.5, grid_size), np.linspace(-0.5, 0.5, grid_size), indexing="ij")
        self.gx = torch.from_numpy(gx.astype(np.float32))  # [8, 8]
        self.gy = torch.from_numpy(gy.astype(np.float32))
        # 固定复杂静态桌面木纹特征（不随时间变化）
        self.static_bg = torch.from_numpy(rng.normal(0.0, 1.2, size=(4, grid_size, grid_size)).astype(np.float32))

    def encode_positions(self, pos_batch: torch.Tensor) -> torch.Tensor:
        """pos_batch: [B, 2] -> Spatial Patch Grid [B, 8, 8, 8] (C=8, H=8, W=8)"""
        B = pos_batch.shape[0]
        px = pos_batch[:, 0].view(B, 1, 1)
        py = pos_batch[:, 1].view(B, 1, 1)
        dx = self.gx.unsqueeze(0) - px
        dy = self.gy.unsqueeze(0) - py

        blob = torch.exp(-(dx.pow(2) + dy.pow(2)) / (2.0 * 0.14**2))
        c0 = 2.2 * blob
        c1 = 1.8 * blob * dx * 4.0
        c2 = 1.8 * blob * dy * 4.0
        c3 = 1.2 * torch.exp(-(dx.pow(2) + dy.pow(2)) / (2.0 * 0.28**2))
        fg = torch.stack([c0, c1, c2, c3], dim=1)  # [B, 4, 8, 8]
        bg = self.static_bg.unsqueeze(0).expand(B, -1, -1, -1)
        return torch.cat([fg, bg], dim=1)


# ============================================================================
# 第二部分：对比“朴素直接重建网络 (易患动作忽略症)” vs “AdaLN 残差特征转移世界模型 (DINO-WM)”
# ============================================================================


class ActionBlindShortcutModel(nn.Module):
    """反面教材：直接卷积重建全图且动作仅微弱拼接，极易退化为原样照抄上一帧静态特征！"""

    def __init__(self, channels: int = 8) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(channels, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, channels, kernel_size=3, padding=1),
        )
        # 模拟动作通道被高维背景特征淹没或权重衰减归零
        self.weak_act = nn.Linear(2, channels, bias=False)
        with torch.no_grad():
            self.weak_act.weight.zero_()

    def forward(self, feat_t: torch.Tensor, act_t: torch.Tensor) -> torch.Tensor:
        # 故意锁死/忽略动作分支以复现只看验证集 MSE 根本查不出的“动作盲”故障模型！
        return feat_t + 0.02 * self.conv(feat_t) + 0.0 * self.weak_act(act_t).unsqueeze(-1).unsqueeze(-1)


class ActionConditionedFeatureWM(nn.Module):
    """
    正统 DINO-WM 空间特征动力学架构：
      1) 强制预测帧间特征残差 `F̂_{t+1} = F_t + ΔF_ψ(F_t, a_t)`（自动剥离静态背景诱惑，100% 梯度聚焦运动变化量！）
      2) 用动作向量 `a_t` 生成 FiLM / AdaLN 通道调制系数 `(γ, β)` 强注入空间卷积核！
    """

    def __init__(self, channels: int = 8, act_dim: int = 2) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, 32, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(4, 32)
        self.act_adaln = nn.Sequential(nn.Linear(act_dim, 64), nn.SiLU(), nn.Linear(64, 64))
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.out_delta = nn.Conv2d(32, channels, kernel_size=3, padding=1)

    def forward(self, feat_t: torch.Tensor, act_t: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(feat_t)))
        gamma, beta = self.act_adaln(act_t).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = F.silu((1.0 + gamma) * self.conv2(h) + beta)
        return feat_t + self.out_delta(h)


@torch.no_grad()
def counterfactual_action_sensitivity(model: nn.Module, sample_feats: torch.Tensor) -> float:
    """工程上线必测护栏：固定相同初始画面 `F_t`，测试 `+a_max` 与 `-a_max` 激发的未来特征分歧度！"""
    B = sample_feats.shape[0]
    a_pos = torch.tensor([[1.0, 0.8]]).expand(B, 2)
    a_neg = torch.tensor([[-1.0, -0.8]]).expand(B, 2)
    f_pos = model(sample_feats, a_pos)
    f_neg = model(sample_feats, a_neg)
    return float(torch.linalg.norm((f_pos - f_neg).reshape(B, -1), dim=-1).mean().item())


def main() -> None:
    print("=" * 78)
    print("Phase 11 - 03: DINO-WM 特征世界模型 —— 反事实可控性单测与零样本视觉目标 MPC 伺服")
    print("=" * 78)

    torch.set_num_threads(1)
    torch.manual_seed(42)
    rng = np.random.default_rng(42)

    extractor = FrozenSpatialPatchExtractor(grid_size=8)

    # 1. 生成 900 对桌面推块状态转移 `(p_t, a_t -> p_{t+1} = clip(p_t + 0.11 * a_t))`
    N = 900
    p_now = torch.from_numpy(rng.uniform(-0.38, 0.38, size=(N, 2)).astype(np.float32))
    acts = torch.from_numpy(rng.uniform(-1.0, 1.0, size=(N, 2)).astype(np.float32))
    p_next = torch.clamp(p_now + 0.11 * acts, -0.45, 0.45)

    F_now = extractor.encode_positions(p_now)
    F_next = extractor.encode_positions(p_next)

    F_tr, A_tr, Fn_tr = F_now[:768], acts[:768], F_next[:768]
    F_val, A_val, Fn_val = F_now[768:], acts[768:], F_next[768:]

    # 训练偷懒模型 vs 正统残差 AdaLN 特征世界模型
    blind_wm = ActionBlindShortcutModel()
    proper_wm = ActionConditionedFeatureWM()

    opt_b = torch.optim.AdamW(blind_wm.parameters(), lr=3e-3)
    opt_p = torch.optim.AdamW(proper_wm.parameters(), lr=3.5e-3)

    for _ in range(180):
        idx = torch.randint(0, len(F_tr), (128,))
        lb = F.mse_loss(blind_wm(F_tr[idx], A_tr[idx]), Fn_tr[idx])
        opt_b.zero_grad()
        lb.backward()
        opt_b.step()

        lp = F.mse_loss(proper_wm(F_tr[idx], A_tr[idx]), Fn_tr[idx])
        opt_p.zero_grad()
        lp.backward()
        opt_p.step()

    with torch.no_grad():
        val_mse_blind = float(F.mse_loss(blind_wm(F_val, A_val), Fn_val).item())
        val_mse_proper = float(F.mse_loss(proper_wm(F_val, A_val), Fn_val).item())

    sens_blind = counterfactual_action_sensitivity(blind_wm, F_val[:32])
    sens_proper = counterfactual_action_sensitivity(proper_wm, F_val[:32])

    # 2. 零样本视觉目标条件 MPC 规划（只给一张目标摆放照片的特征 `F_goal`，不写任何坐标奖励公式！）：
    p_start = np.array([-0.32, -0.28], dtype=np.float32)
    p_goal = np.array([0.30, 0.26], dtype=np.float32)
    F_goal = extractor.encode_positions(torch.from_numpy(p_goal).unsqueeze(0))  # [1, 8, 8, 8]

    def run_visual_goal_mpc(model: nn.Module) -> np.ndarray:
        cur_p = p_start.copy()
        traj = [cur_p.copy()]
        for _ in range(12):
            f0 = extractor.encode_positions(torch.from_numpy(cur_p).unsqueeze(0)).expand(128, -1, -1, -1)
            # 随机采样 128 条 H=4 步动作序列在特征空间前滚！
            cand_a = torch.rand((128, 4, 2)) * 2.0 - 1.0
            f_roll = f0
            with torch.no_grad():
                for h in range(4):
                    f_roll = model(f_roll, cand_a[:, h])
                # 规划代价：预测终端特征图与目标参考照片特征图的欧氏距离 `||F̂_{t+4} - F_goal||^2`！
                costs = (f_roll - F_goal).pow(2).mean(dim=(1, 2, 3))
                best_a0 = cand_a[int(costs.argmin().item()), 0].numpy()
            cur_p = np.clip(cur_p + 0.11 * best_a0, -0.45, 0.45)
            traj.append(cur_p.copy())
        return np.array(traj)

    traj_blind = run_visual_goal_mpc(blind_wm)
    traj_proper = run_visual_goal_mpc(proper_wm)

    err_blind_cm = float(np.linalg.norm(traj_blind[-1] - p_goal) * 100.0)
    err_proper_cm = float(np.linalg.norm(traj_proper[-1] - p_goal) * 100.0)

    # 严格断言：偷懒模型验证集 MSE 看似也很低 (< 0.05)，但反事实敏感度为 0，规划彻底瞎走；DINO-WM 精准推到位 (< 3.5 cm)！
    assert val_mse_blind < 0.06, "Shortcut model should deceptively show low pixel/feature MSE!"
    assert sens_blind < 1e-4 and sens_proper > 1.5
    assert err_proper_cm < 4.0 and err_blind_cm > 25.0, f"Visual MPC check failed: proper={err_proper_cm:.2f}cm, blind={err_blind_cm:.1f}cm"

    print("\n[1] 为什么绝对不能只看验证集单步 MSE？（因果混淆诊断报告）:")
    print(f"  💀 抄上一帧捷径模型 : 验证集 MSE = **{val_mse_blind:.4f}** (看似很低！) | 反事实动作敏感度 = **{sens_blind:.4f}** (彻底失聪！)")
    print(f"  ✓ AdaLN 残差特征模型 : 验证集 MSE = **{val_mse_proper:.5f}**           | 反事实动作敏感度 = **{sens_proper:.3f}** (强因果响应！)")
    print("\n[2] 零样本视觉目标图像伺服 (`min ||F̂_{t+H} - F_goal||_2^2`) 12 步推块实测:")
    print(f"  💀 动作盲模型规划终点误差 : **{err_blind_cm:5.1f} cm** (候选动作打分全相同，原地乱晃！)")
    print(f"  🚀 残差特征世界模型终点误差 : **{err_proper_cm:5.2f} cm** (仅凭一张目标图精准推块入位！)")

    # 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    # 左图：验证集 MSE 欺骗性对比 vs 反事实动作敏感度一针见血拆穿
    x_i = np.arange(2)
    ax_m = axes[0]
    ax_m.bar(x_i - 0.17, [val_mse_blind, val_mse_proper], width=0.32, color="#3498db", label="Validation 1-Step MSE (Deceptively Low!)")
    ax_m.set_xticks(x_i, ["Copy-Prev-Frame\nShortcut Model", "Residual AdaLN\nFeature WM (DINO-WM)"])
    ax_m.set_ylabel("Validation MSE", color="#3498db")
    ax_m.set_title("Deceptive MSE vs Counterfactual Sensitivity", fontsize=10.0)
    ax_m.grid(True, axis="y", ls="--", alpha=0.35)

    ax_s = ax_m.twinx()
    ax_s.bar(x_i + 0.17, [sens_blind, sens_proper], width=0.32, color="#e67e22", label="Counterfactual ||F(+a) - F(-a)||_2")
    ax_s.set_ylabel("Action Sensitivity Norm (Higher = Controllable)", color="#e67e22")
    l1, lb1 = ax_m.get_legend_handles_labels()
    l2, lb2 = ax_s.get_legend_handles_labels()
    ax_m.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=7.6)

    # 中图：展示同一初始画面下喂入向右推 (+a) 与向左推 (-a) 时预测出的第 0 通道物体热力响应图位移！
    f_init = extractor.encode_positions(torch.tensor([[0.0, 0.0]]))
    with torch.no_grad():
        f_push_right = proper_wm(f_init, torch.tensor([[1.0, 0.0]]))
        f_push_left = proper_wm(f_init, torch.tensor([[-1.0, 0.0]]))
    diff_map = (f_push_right[0, 0] - f_push_left[0, 0]).numpy()
    im = axes[1].imshow(diff_map, extent=[-0.5, 0.5, 0.5, -0.5], cmap="coolwarm")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04, label="F_hat(+a_x) - F_hat(-a_x)")
    axes[1].set_title("Counterfactual Spatial Patch Shift (+Right vs -Left)", fontsize=10.0)
    axes[1].set_xlabel("Tabletop X (m)")
    axes[1].set_ylabel("Tabletop Y (m)")

    # 右图：零样本目标照片特征伺服轨迹对比
    axes[2].plot(traj_blind[:, 0], traj_blind[:, 1], "o--", color="#e74c3c", ms=4.0, lw=2.0, label=f"Action-Blind WM Plan (Err={err_blind_cm:.1f}cm)")
    axes[2].plot(traj_proper[:, 0], traj_proper[:, 1], "s-", color="#27ae60", ms=4.5, lw=2.6, label=f"DINO-WM Visual MPC (Err={err_proper_cm:.1f}cm)")
    axes[2].scatter([p_start[0]], [p_start[1]], s=95, color="#2c3e50", zorder=6, label="Initial Puck")
    axes[2].scatter([p_goal[0]], [p_goal[1]], marker="*", s=240, color="#f1c40f", edgecolors="black", zorder=6, label="Goal Image Puck Pose")
    axes[2].set_title("Zero-Shot Goal-Image Feature Planning", fontsize=10.2)
    axes[2].set_xlabel("Tabletop X (m)")
    axes[2].set_ylabel("Tabletop Y (m)")
    axes[2].set_aspect("equal")
    axes[2].set_xlim(-0.48, 0.48)
    axes[2].set_ylim(-0.48, 0.48)
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="lower right", fontsize=7.8)

    fig.tight_layout()
    print("\n[3] 保存 DINO-WM 反事实敏感度与视觉目标规划三联图:")
    save_fig(fig, phase=11, filename="03_dinowm_counterfactual_visual_mpc.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么把网络公式改写成残差形式 `F̂_{t+1} = F_t + Δg_ψ(F_t, a_t)` 能立竿见影治愈“照抄上一帧动作忽略症”？")
    print("A1: 因为 `F_t` 已经通过恒等快捷连接免费送达输出端，残差分支 `Δg_ψ` 的唯一监督目标变成了帧间真实差分 `F_{t+1} - F_t`！")
    print("    在帧间差分里，占 90% 能量的静态背景木纹精准相减归零，100% 的损失梯度都聚焦在由动作 `a_t` 引起的运动边缘变化上！")
    print("\nQ2: DINO-WM 为什么选择冻结预训练 DINOv2 编码器，而不把编码器与动力学预测器一起端到端联合训练？")
    print("A2: 一旦放开编码器又没有解码器约束，`F_{t+1}` 与 `F_t` 极易双双坍缩成全零常数向量；而且冻结 DINOv2 直接白嫖了")
    print("    亿级互联网图像学到的跨光照、跨视角物体部件几何对应性！")


if __name__ == "__main__":
    main()
