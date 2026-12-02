"""
07 - 消费级显卡高效微调 VLA：LoRA 低秩适配、Cayley 正交微调 (OFT) 保超球语义与水平翻转左右反转大坑
====================================================================================================

概念引入（当你只有 50 条 SO-100 / ALOHA 真机演示和一张 24GB 显卡，怎么微调 3B~7B VLA 还不训崩语义常识？）：
    微调具身 VLA 模型与微调纯文本对话 LLM 有三大致命差异：
      1. **模块冻结黄金配比**：
         • VLM 预训练主干挂载 **`LoRA` (`W = W0 + (α/r) B A`, `B` 全零初始化)** 或 **`OFT` (Orthogonal Finetuning)**，仅训 `< 3%` 参数；
         • **多模态投影层 (`mm_projector`) 与动作输出头 (`action_head`) 必须全参数放开更新**！若只训主干 LoRA 却锁死动作头，新本体的机械外参根本对齐不了！
      2. **Cayley 正交微调 (`OFT: R = (I + Q)(I - Q)^{-1} ∈ SO(d), Q = -Q^T`)**：
         普通全量微调或激进学习率会破坏预训练神经元之间的超球面夹角余弦相似度（灾难性遗忘未见物体语义！）；
         而 OFT 对权重列施加**严格正交旋转 `W = R @ W0`**，任意两列神经元之间的内积与夹角 **100% 恒等不变**！
      3. 💀 **VLA 微调头号数据增强血泪坑 —— 严禁盲目 `RandomHorizontalFlip`！**
         图像分类里左右翻转猫还是猫；但对指令*“拿起左边的药瓶”*，一旦只翻转图像却不把文本 `"left"` 改写成 `"right"` 且对动作 Y 轴取反，
         训练集直接正反自相矛盾，真机左右彻底精神分裂！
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
# 第一部分：从零手写零侵入 `LoRALinear` 与保超球几何 `CayleyOFTLinear`
# ============================================================================


class LoRALinear(nn.Module):
    """Hu et al. ICLR 2022：冻结原始大矩阵 W0，并联低秩旁路 `(alpha / r) * B @ A`（B 严格零初始化！）"""

    def __init__(self, base_linear: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.scale = alpha / rank

        self.weight = nn.Parameter(base_linear.weight.data.clone(), requires_grad=False)
        self.bias = nn.Parameter(base_linear.bias.data.clone(), requires_grad=False) if base_linear.bias is not None else None

        self.lora_A = nn.Parameter(torch.randn(rank, self.in_features) * 0.02)
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank))  # 保证 step=0 时与预训练输出 100% 一致！

    def effective_weight(self) -> torch.Tensor:
        return self.weight + self.scale * (self.lora_B @ self.lora_A)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(), self.bias)


class CayleyOFTLinear(nn.Module):
    """
    Qiu et al. NeurIPS 2023 (Orthogonal Finetuning)：
      利用反对称矩阵 `Q = S - S^T` 的凯莱变换 `R = (I + Q)(I - Q)^{-1}` 构造严格正交矩阵 `R^T R = I`！
      变换后权重 `W = W0 @ R^T` 严格保持预训练神经元行向量之间的所有成对余弦相似度（超球面能量恒定）！
    """

    def __init__(self, base_linear: nn.Linear, block_size: int = 16) -> None:
        super().__init__()
        assert base_linear.in_features % block_size == 0
        self.in_features = base_linear.in_features
        self.block_size = block_size
        self.num_blocks = self.in_features // block_size

        self.weight = nn.Parameter(base_linear.weight.data.clone(), requires_grad=False)
        self.bias = nn.Parameter(base_linear.bias.data.clone(), requires_grad=False) if base_linear.bias is not None else None
        # 分块对角反对称参数张量 [num_blocks, b, b]，全 0 初始化使得 R(0) = I！
        self.skew_params = nn.Parameter(torch.zeros(self.num_blocks, block_size, block_size))

    def build_block_orthogonal_R(self) -> torch.Tensor:
        Q = 0.5 * (self.skew_params - self.skew_params.transpose(-1, -2))  # 严格反对称 Q = -Q^T
        eye = torch.eye(self.block_size, device=Q.device).unsqueeze(0)
        # R_b = (I + Q)(I - Q)^{-1} ∈ SO(b)
        R_blocks = torch.linalg.solve(eye - Q, eye + Q)
        return torch.block_diag(*[R_blocks[i] for i in range(self.num_blocks)])

    def effective_weight(self) -> torch.Tensor:
        R = self.build_block_orthogonal_R()
        return self.weight @ R.T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(), self.bias)


def hyperspherical_similarity_drift(W_orig: torch.Tensor, W_new: torch.Tensor) -> float:
    """度量微调前后神经元行向量两两余弦格拉姆矩阵 `G = W_norm @ W_norm^T` 的破坏漂移量"""
    u0 = F.normalize(W_orig, dim=-1)
    u1 = F.normalize(W_new, dim=-1)
    gram0 = u0 @ u0.T
    gram1 = u1 @ u1.T
    return float(torch.linalg.norm(gram1 - gram0).item())


# ============================================================================
# 第二部分：预训练语义保留 + 新本体校准微调实验 & 随机水平翻转灾难复现
# ============================================================================


class PretrainedBackboneVLA(nn.Module):
    def __init__(self, d_model: int = 128) -> None:
        super().__init__()
        # 模拟已在海量图文上预训练好物体类别与空间方位的编码层
        self.vis_lang_fc1 = nn.Linear(32, d_model)
        self.vis_lang_fc2 = nn.Linear(d_model, d_model)
        self.mm_projector = nn.Linear(d_model, 64)
        self.action_head = nn.Linear(64, 2)  # 输出桌面抓取 [x, y_left_right]

    def forward(self, vl_input: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.vis_lang_fc1(vl_input))
        h = F.gelu(self.vis_lang_fc2(h))
        z = F.silu(self.mm_projector(h))
        return self.action_head(z)


def run_flip_bug_experiment() -> tuple[float, float]:
    """
    模拟空间方位指令抓取：
      场景中有红瓶 `red_xy` 与蓝瓶 `blue_xy`（分别随机摆在桌子左侧 +Y 或右侧 -Y），
      语言指令：`ask_left = +1` 表示“拿左边的瓶子 (+Y 侧那瓶)”，`-1` 表示“拿右边的瓶子 (-Y 侧那瓶)”！
      对比：1) 错误开启未改写文本与标签的图像随机水平翻转 (`y_img -> -y_img`) vs 2) 严格对齐微调！
    """
    rng = np.random.default_rng(42)
    N = 256
    # 盘子随机摆在桌面任意横向位置 plate_y ∈ [-0.22, +0.22]（必须靠视觉读取！），左右两瓶位于 plate_y ± 0.10m
    plate_x = rng.uniform(0.28, 0.42, N)
    plate_y = rng.uniform(-0.22, 0.22, N)
    red_on_left = rng.random((N, 1)) < 0.5
    pos_left = np.column_stack([plate_x, plate_y + 0.10])
    pos_right = np.column_stack([plate_x, plate_y - 0.10])
    red_xy = np.where(red_on_left, pos_left, pos_right)
    blue_xy = np.where(red_on_left, pos_right, pos_left)

    ask_left = rng.choice([1.0, -1.0], size=(N, 1))
    target_xy = np.where(ask_left > 0.0, pos_left, pos_right)

    def fit_and_eval(enable_broken_image_hflip: bool) -> float:
        torch.manual_seed(10)
        net = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))
        opt = torch.optim.AdamW(net.parameters(), lr=5e-3)

        for _ in range(380):
            rx, bx = red_xy.copy(), blue_xy.copy()
            if enable_broken_image_hflip:
                # 💀 致命 Bug：50% 概率水平翻转相机图像（红瓶和蓝瓶的像素 Y 坐标全部镜像变号！），却忘了改写文本与标签！
                flip_m = rng.random((N, 1)) < 0.5
                rx = np.where(flip_m, np.column_stack([rx[:, 0], -rx[:, 1]]), rx)
                bx = np.where(flip_m, np.column_stack([bx[:, 0], -bx[:, 1]]), bx)

            inp = torch.from_numpy(np.hstack([rx, bx, ask_left]).astype(np.float32))
            tgt = torch.from_numpy(target_xy.astype(np.float32))
            loss = F.mse_loss(net(inp), tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()

        with torch.no_grad():
            clean_inp = torch.from_numpy(np.hstack([red_xy, blue_xy, ask_left]).astype(np.float32))
            pred = net(clean_inp).numpy()
        err = np.linalg.norm(pred - target_xy, axis=-1)
        return float(np.mean(err < 0.045) * 100.0)

    acc_broken = fit_and_eval(enable_broken_image_hflip=True)
    acc_clean = fit_and_eval(enable_broken_image_hflip=False)
    return acc_broken, acc_clean


def main() -> None:
    print("=" * 78)
    print("Phase 10 - 07: 高效微调 VLA —— LoRA / Cayley-OFT 超球保距验证与水平翻转左右错乱防坑")
    print("=" * 78)

    torch.set_num_threads(1)
    torch.manual_seed(2026)

    # 1. 验证 LoRA 初始零偏移、可训练参数比例与 Cayley-OFT 严格正交保超球几何性质！
    base_vla = PretrainedBackboneVLA(d_model=128)
    total_params = sum(p.numel() for p in base_vla.parameters())

    # 构造 LoRA 微调版与 OFT 微调版（冻结主干大矩阵，开放 LoRA/OFT + Projector + Action Head）
    import copy

    lora_vla = copy.deepcopy(base_vla)
    lora_vla.vis_lang_fc2 = LoRALinear(base_vla.vis_lang_fc2, rank=8, alpha=16.0)  # type: ignore[assignment]
    lora_vla.vis_lang_fc1.requires_grad_(False)

    oft_vla = copy.deepcopy(base_vla)
    oft_vla.vis_lang_fc2 = CayleyOFTLinear(base_vla.vis_lang_fc2, block_size=16)  # type: ignore[assignment]
    oft_vla.vis_lang_fc1.requires_grad_(False)

    full_ft_vla = copy.deepcopy(base_vla)

    # 校验 step=0 零初始化严格等价性
    x_probe = torch.randn(8, 32)
    with torch.no_grad():
        assert torch.allclose(base_vla(x_probe), lora_vla(x_probe), atol=1e-6)
        assert torch.allclose(base_vla(x_probe), oft_vla(x_probe), atol=1e-6)

    # 在 48 条下游新机器人外参旋转校准数据上微调三种方案
    R_extrinsic = torch.randn(32, 2) * 0.4
    x_down = torch.randn(48, 32)
    y_down = torch.tanh(x_down @ R_extrinsic)

    loss_histories: dict[str, list[float]] = {"full": [], "lora": [], "oft": []}
    for name, m in [("full", full_ft_vla), ("lora", lora_vla), ("oft", oft_vla)]:
        trainable = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable, lr=5e-3)
        for _ in range(150):
            loss = F.mse_loss(m(x_down), y_down)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_histories[name].append(float(loss.item()))

    # 检查微调后 `vis_lang_fc2` 预训练神经元超球格拉姆夹角漂移量！
    W0 = base_vla.vis_lang_fc2.weight.data
    drift_full = hyperspherical_similarity_drift(W0, full_ft_vla.vis_lang_fc2.weight.data)
    drift_lora = hyperspherical_similarity_drift(W0, lora_vla.vis_lang_fc2.effective_weight().detach())  # type: ignore[operator]
    drift_oft = hyperspherical_similarity_drift(W0, oft_vla.vis_lang_fc2.effective_weight().detach())   # type: ignore[operator]

    # 校验 Cayley 正交矩阵 R^T @ R == I
    R_mat = oft_vla.vis_lang_fc2.build_block_orthogonal_R().detach()  # type: ignore[operator]
    ortho_err = float(torch.linalg.norm(R_mat.T @ R_mat - torch.eye(128)).item())

    lora_fc2_trainable = sum(p.numel() for p in lora_vla.vis_lang_fc2.parameters() if p.requires_grad)
    orig_fc2_params = base_vla.vis_lang_fc2.weight.numel() + base_vla.vis_lang_fc2.bias.numel()
    param_ratio_pct = lora_fc2_trainable / orig_fc2_params * 100.0

    assert ortho_err < 1e-5 and drift_oft < 1e-5, f"Cayley OFT must preserve exact hyperspherical angles! drift={drift_oft}"
    assert drift_full > 0.5 and loss_histories["lora"][-1] < 0.015 and loss_histories["oft"][-1] < 0.015

    # 2. 验证盲目水平翻转毁灭空间左右指令
    acc_flip_bug, acc_no_flip = run_flip_bug_experiment()
    assert acc_flip_bug < 35.0 and acc_no_flip > 92.0, f"Flip bug check failed: bug={acc_flip_bug:.1f}%, clean={acc_no_flip:.1f}%"

    print("\n[1] 全量微调 vs LoRA (r=8) vs Cayley-OFT 正交微调对比:")
    print(f"  • 单层可训练参数占比 : Full FT = 100.0% ({orig_fc2_params})  ->  **LoRA (r=8) = {param_ratio_pct:.1f}% ({lora_fc2_trainable})**")
    print(f"  • 预训练超球语义夹角漂移 ||G_new - G_0||_F : Full FT = {drift_full:.3f} | LoRA = {drift_lora:.3f} | **Cayley-OFT = {drift_oft:.2e} (零语义畸变！)**")
    print(f"  • 下游新本体对齐末轮 MSE : Full = {loss_histories['full'][-1]:.5f} | LoRA = {loss_histories['lora'][-1]:.5f} | OFT = {loss_histories['oft'][-1]:.5f}")

    print("\n[2] VLA 图像增强头号血泪坑验证 (`pick LEFT bottle` vs `pick RIGHT bottle`):")
    print(f"  💀 开启未同步改写文本的 `RandomHorizontalFlip` : 左右抓取成功率 = **{acc_flip_bug:5.1f}%** (平均到两瓶正中间抓空气！)")
    print(f"  ✓ 禁用水平翻转 (仅用裁剪/色彩扰动)             : 左右抓取成功率 = **{acc_no_flip:5.1f}%**！")

    # 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    axes[0].plot(loss_histories["full"], "--", color="#e74c3c", lw=2.0, label="Full Finetuning (100% Params)")
    axes[0].plot(loss_histories["lora"], "-", color="#2980b9", lw=2.4, label=f"LoRA r=8 ({param_ratio_pct:.1f}% Layer Params)")
    axes[0].plot(loss_histories["oft"], "-.", color="#27ae60", lw=2.5, label="Cayley OFT (Exact Orthogonal)")
    axes[0].set_yscale("log")
    axes[0].set_title("Downstream Embodiment Adaptation Loss (Log)", fontsize=10.2)
    axes[0].set_xlabel("Finetuning Step")
    axes[0].set_ylabel("Action Alignment MSE")
    axes[0].grid(True, which="both", ls="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8.0)

    methods_d = ["Full FT\n(Distorts Geometry)", "LoRA (r=8)\n(Low-Rank Shift)", "Cayley OFT\n(Zero Angle Drift!)"]
    drifts = [drift_full, drift_lora, max(drift_oft, 1e-6)]
    axes[1].bar(methods_d, drifts, color=["#e74c3c", "#2980b9", "#27ae60"], width=0.5, alpha=0.88)
    axes[1].set_yscale("log")
    axes[1].set_title("Pretrained Hyperspherical Angle Drift ||G - G0||", fontsize=10.0)
    axes[1].set_ylabel("Pairwise Cosine Drift (Log Scale)")
    axes[1].grid(True, which="both", axis="y", ls="--", alpha=0.35)

    axes[2].bar(["With Blind Image H-Flip\n(Left/Right Destroyed!)", "Proper VLA Augmentation\n(Crop + Color Jitter Only)"], [acc_flip_bug, acc_no_flip], color=["#c0392b", "#27ae60"], width=0.48)
    axes[2].set_ylim(0, 108)
    axes[2].set_title("Left/Right Spatial Grounding Success Rate", fontsize=10.2)
    axes[2].set_ylabel("Target Bottle Grasp Accuracy (%)")
    axes[2].grid(True, axis="y", ls="--", alpha=0.35)

    fig.tight_layout()
    print("\n[3] 保存 VLA LoRA/OFT 超球保距与水平翻转防坑三联图:")
    save_fig(fig, phase=10, filename="07_vla_lora_oft_finetuning.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么 `LoRALinear` 必须把矩阵 `A` 用高斯随机初始化、把矩阵 `B` 用全 `0` 初始化，而不能把 `A` 和 `B` 都用高斯随机初始化？")
    print("A1: 若 `A, B` 都是非零随机矩阵，第 0 步初始前向就会给预训练权重叠加上一团巨大的随机噪声 `B @ A != 0`，瞬间冲垮")
    print("    预训练特征激活；而 `B = 0, A ~ N(0, σ^2)` 既保证第 0 步 `ΔW = 0` 无损起步，又保证反向传播时 `∂L/∂B = (∂L/∂y) x^T A^T != 0` 能正常打破对称性学习！")
    print("\nQ2: 在微调 `SmolVLA` 或 `openpi` 时，哪些视觉数据增强是安全且推荐开启的？")
    print("A2: **亮度/对比度/饱和度色彩抖动 (`ColorJitter`)**（抵抗实验室早晚灯光变化）以及 **小幅度随机裁剪缩放 (`RandomCrop 92%~96%`)**；")
    print("    严禁开启未经坐标与文本同步变换的水平翻转、垂直翻转或 90° 旋转！")


if __name__ == "__main__":
    main()
