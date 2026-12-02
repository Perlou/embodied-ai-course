"""
03 - 从零完整实现 ACT (Action Chunking with Transformers)：CVAE 风格隐变量编码与推理期 z=0 确定性解码
================================================================================================================

概念引入（引爆 ALOHA 低成本双臂灵巧操作革命的核心模型 —— Zhao et al., RSS 2023）：
    为什么纯 Transformer 直接回归未来 `k=16` 步动作块 `||A_t - Â_t||_1` 面对不同人类演示风格时依然会模糊卡壳？
    因为人类遥操作天然存在“左插/右插、先快后慢/匀速推进”的轨迹级多峰风格差异！
    ACT 给出的神来之笔是引入一个**仅在训练期上场的 BERT 风格条件变分自编码器 (CVAE Encoder)**：
      • **训练阶段 (`model.train()`)**：CVAE 编码器偷看未来专家动作真值 `[CLS, q_t, a_t..a_{t+k-1}]`，
        把“本段人类操作风格”浓缩为低维高斯隐向量 `z ~ q_φ(z | A_t, q_t)`；解码器收到 `z` 提示后，条件分布变成干净单峰！
      • **KL 正则 (`β * D_KL(q_φ || N(0, I))`)**：强迫所有模态的后验分布紧紧包裹原点 `z = 0`；
      • **推理部署阶段 (`model.eval()`)**：扔掉 CVAE 编码器，**直接固定令 `z = 0`（先验均值）**，
        配合 `k` 个可学习动作查询向量 (`Action Queries`) 并行一次性解码整段确定性高精度动作块！
"""

from __future__ import annotations

import math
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
# 第一部分：构造双模态人类演示数据集（双臂协同孔轴对准：左弧形切入 vs 右弧形切入 + 速度风格抖动）
# ============================================================================


def generate_multimodal_bimanual_demos(num_demos: int = 80, T: int = 32) -> dict[str, np.ndarray]:
    """
    模拟双手协同向中心插槽 `target_slot` 交接对准任务（观测含关节角 `q_t ∈ R^2` + 槽位视觉坐标 `slot_xy ∈ R^2`）：
      - 人类操作员存在两套截然不同的弧线切入习惯：50% 从上方弓形弧 (`+arch`) 切入，50% 从下方弓形弧 (`-arch`) 切入！
      - 若不用 CVAE 吸收弧线方向隐变量 `z`，纯确定性回归会把上下两条弧线平均成穿过中间挡板禁区的废轨迹！
    """
    rng = np.random.default_rng(2026)
    all_trajs = []
    slot_goals = []

    for i in range(num_demos):
        goal = np.array([0.32 + rng.uniform(-0.04, 0.04), rng.uniform(-0.05, 0.05)], dtype=np.float32)
        style_sign = 1.0 if (i % 2 == 0) else -1.0
        arch_amp = style_sign * float(rng.uniform(0.13, 0.17))

        u = np.linspace(0.0, 1.0, T, dtype=np.float32)
        # 平滑起停参数化 s(u) = 3u^2 - 2u^3
        s = 3.0 * u**2 - 2.0 * u**3
        x = s * goal[0]
        y = s * goal[1] + arch_amp * np.sin(np.pi * s)
        traj = np.stack([x, y], axis=-1)
        all_trajs.append(traj)
        slot_goals.append(goal)

    return {"trajs": np.array(all_trajs, dtype=np.float32), "goals": np.array(slot_goals, dtype=np.float32)}


# ============================================================================
# 第二部分：从零手写完整 ACT 模型（CVAE Style Encoder + Transformer Policy Decoder）
# ============================================================================


class ACTPolicy(nn.Module):
    """
    严格复现 ACT 核心组件：
      1) `cvae_encoder`: 输入 `[CLS] + proj(q_t) + proj(A_t)` 经自注意力输出 `(mu_z, logvar_z)`
      2) `policy_encoder`: 融合 `[proj(q_t), proj(scene_cond), proj(z)]` 构建上下文 Memory
      3) `policy_decoder`: `k` 个可学习 `query_embed` 通过 Cross-Attention 并行解码 `Â_t ∈ R^{k × d_a}`
    """

    def __init__(
        self,
        state_dim: int = 2,
        cond_dim: int = 2,
        act_dim: int = 2,
        chunk_size: int = 16,
        d_model: int = 64,
        latent_dim: int = 8,
        use_cvae: bool = True,
    ) -> None:
        super().__init__()
        self.k = chunk_size
        self.act_dim = act_dim
        self.latent_dim = latent_dim
        self.use_cvae = use_cvae

        # --- A. 仅训练期使用的 BERT-style CVAE 编码器 ---
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.cvae_state_proj = nn.Linear(state_dim, d_model)
        self.cvae_act_proj = nn.Linear(act_dim, d_model)
        self.cvae_pos_emb = nn.Parameter(torch.randn(1, 2 + chunk_size, d_model) * 0.02)
        cvae_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, batch_first=True)
        self.cvae_transformer = nn.TransformerEncoder(cvae_layer, num_layers=2)
        self.latent_head = nn.Linear(d_model, 2 * latent_dim)

        # --- B. 策略主体 Transformer Encoder-Decoder ---
        self.pol_state_proj = nn.Linear(state_dim, d_model)
        self.pol_cond_proj = nn.Linear(cond_dim, d_model)
        self.pol_z_proj = nn.Linear(latent_dim, d_model)
        self.mem_pos_emb = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, batch_first=True)
        self.pol_encoder = nn.TransformerEncoder(enc_layer, num_layers=2)

        # k 个并行动作步查询嵌入（DETR / ACT 非自回归一次性解码精髓！）
        self.action_queries = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.04)
        dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=4, dim_feedforward=128, batch_first=True)
        self.pol_decoder = nn.TransformerDecoder(dec_layer, num_layers=2)
        self.action_out = nn.Linear(d_model, act_dim)

    def encode_style_z(self, q_t: torch.Tensor, target_chunk: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = q_t.shape[0]
        if not self.use_cvae:
            zeros = torch.zeros((B, self.latent_dim), device=q_t.device)
            return zeros, zeros, zeros

        cls_tok = self.cls_token.expand(B, -1, -1)
        q_tok = self.cvae_state_proj(q_t).unsqueeze(1)
        a_toks = self.cvae_act_proj(target_chunk)
        seq = torch.cat([cls_tok, q_tok, a_toks], dim=1) + self.cvae_pos_emb
        h_cls = self.cvae_transformer(seq)[:, 0, :]
        stats = self.latent_head(h_cls)
        mu, logvar = stats.chunk(2, dim=-1)
        logvar = torch.clamp(logvar, -6.0, 4.0)
        std = torch.exp(0.5 * logvar)
        z = mu + std * torch.randn_like(std)
        return z, mu, logvar

    def decode_chunk(self, q_t: torch.Tensor, scene_cond: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        B = q_t.shape[0]
        tokens = torch.stack(
            [self.pol_state_proj(q_t), self.pol_cond_proj(scene_cond), self.pol_z_proj(z)],
            dim=1,
        ) + self.mem_pos_emb
        memory = self.pol_encoder(tokens)
        queries = self.action_queries.expand(B, -1, -1)
        dec_out = self.pol_decoder(tgt=queries, memory=memory)
        return self.action_out(dec_out)

    def compute_act_loss(
        self, q_t: torch.Tensor, scene_cond: torch.Tensor, target_chunk: torch.Tensor, kl_weight: float = 2.0
    ) -> tuple[torch.Tensor, dict[str, float]]:
        z, mu, logvar = self.encode_style_z(q_t, target_chunk)
        pred_chunk = self.decode_chunk(q_t, scene_cond, z)

        # ACT 标配 L1 重建损失 + KL 散度正则
        l1_loss = F.l1_loss(pred_chunk, target_chunk)
        kl_loss = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=-1).mean() if self.use_cvae else torch.tensor(0.0)
        total = l1_loss + kl_weight * kl_loss
        return total, {"l1": float(l1_loss.item()), "kl": float(kl_loss.item())}

    @torch.no_grad()
    def predict_deterministic(self, q_t: torch.Tensor, scene_cond: torch.Tensor, z_override: torch.Tensor | None = None) -> torch.Tensor:
        """推理期丢弃 CVAE 编码器，默认令 z = 0（先验高斯中心）做确定性并行输出！"""
        B = q_t.shape[0]
        z = torch.zeros((B, self.latent_dim), device=q_t.device) if z_override is None else z_override
        return self.decode_chunk(q_t, scene_cond, z)


def build_chunk_dataset(data: dict[str, np.ndarray], k: int = 16) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    trajs, goals = data["trajs"], data["goals"]
    N, T, _ = trajs.shape
    q_list, g_list, c_list = [], [], []
    for i in range(N):
        padded = np.vstack([trajs[i, 1:], np.repeat(trajs[i, -1:], k, axis=0)])
        # 取起点附近双模态完全重合但未来去向分叉的关键决策窗口 (t = 0..4) 与中段窗口
        for t in (0, 0, 1, 2, 16):
            q_list.append(trajs[i, t])
            g_list.append(goals[i])
            c_list.append(padded[t : t + k])
    return (
        torch.from_numpy(np.array(q_list, dtype=np.float32)),
        torch.from_numpy(np.array(g_list, dtype=np.float32)),
        torch.from_numpy(np.array(c_list, dtype=np.float32)),
    )


def main() -> None:
    print("=" * 78)
    print("Phase 9 - 03: 从零实现 ACT (CVAE + Transformer) —— 风格隐变量解耦与并行动作解码")
    print("=" * 78)

    torch.manual_seed(42)
    np.random.seed(42)

    k_chunk = 16
    demos = generate_multimodal_bimanual_demos(num_demos=80, T=32)
    Q_tr, G_tr, C_tr = build_chunk_dataset(demos, k=k_chunk)

    # 对比实验：1) 砍掉 CVAE 的纯确定性 Transformer (`use_cvae=False`) vs 2) 完整 ACT (`use_cvae=True, kl_weight=0.15`)
    det_tf = ACTPolicy(chunk_size=k_chunk, use_cvae=False)
    act_model = ACTPolicy(chunk_size=k_chunk, use_cvae=True)

    opt_det = torch.optim.AdamW(det_tf.parameters(), lr=3e-3, weight_decay=1e-4)
    opt_act = torch.optim.AdamW(act_model.parameters(), lr=3e-3, weight_decay=1e-4)

    l1_det_hist, l1_act_hist, kl_act_hist = [], [], []
    batch_size = 128
    for _ in range(140):
        perm = torch.randperm(Q_tr.shape[0])
        ep_l1_d, ep_l1_a, ep_kl_a, n_mb = 0.0, 0.0, 0.0, 0
        for s in range(0, Q_tr.shape[0], batch_size):
            idx = perm[s : s + batch_size]
            loss_d, info_d = det_tf.compute_act_loss(Q_tr[idx], G_tr[idx], C_tr[idx])
            opt_det.zero_grad()
            loss_d.backward()
            opt_det.step()

            loss_a, info_a = act_model.compute_act_loss(Q_tr[idx], G_tr[idx], C_tr[idx], kl_weight=0.0025)
            opt_act.zero_grad()
            loss_a.backward()
            opt_act.step()

            ep_l1_d += info_d["l1"]
            ep_l1_a += info_a["l1"]
            ep_kl_a += info_a["kl"]
            n_mb += 1

        l1_det_hist.append(ep_l1_d / n_mb)
        l1_act_hist.append(ep_l1_a / n_mb)
        kl_act_hist.append(ep_kl_a / n_mb)

    # 验证 1：CVAE 解锁了双峰风格解释能力，使解码器条件重建误差显著低于无隐变量 Transformer！
    assert l1_act_hist[-1] < 0.55 * l1_det_hist[-1], f"CVAE should dramatically lower conditional L1 loss: {l1_act_hist[-1]} vs {l1_det_hist[-1]}"

    # 验证 2：探索隐空间 z 的物理语义（抽取上弧线演示与下弧线演示编码出的真实后验均值 mu_z，对比 z=0 先验解码！）
    q0 = torch.tensor([[0.0, 0.0]], dtype=torch.float32)
    g_test = torch.tensor([[0.33, 0.01]], dtype=torch.float32)
    with torch.no_grad():
        _, mu_up, _ = act_model.encode_style_z(Q_tr[0:1], C_tr[0:1])      # 偶数样本：上弓形切入风格
        _, mu_down, _ = act_model.encode_style_z(Q_tr[16:17], C_tr[16:17])  # 奇数样本：下弓形切入风格

    # 闭环两段分块推演 (`T = 32 = 2 × 16`)
    def rollout_policy(model: ACTPolicy, z_vec: torch.Tensor | None) -> np.ndarray:
        q_cur = q0.clone()
        pts = [q_cur.squeeze(0).numpy().copy()]
        for _ in range(2):
            ch = model.predict_deterministic(q_cur, g_test, z_override=z_vec).squeeze(0).numpy()
            for step_p in ch:
                pts.append(step_p.copy())
            q_cur = torch.from_numpy(pts[-1]).unsqueeze(0)
        return np.array(pts)

    path_z_up = rollout_policy(act_model, mu_up)
    path_z_down = rollout_policy(act_model, mu_down)
    path_z_zero = rollout_policy(act_model, None)

    end_err_mm = float(np.linalg.norm(path_z_zero[-1] - g_test.squeeze(0).numpy()) * 1000.0)
    arch_sep_cm = float((np.max(path_z_up[:, 1]) - np.min(path_z_down[:, 1])) * 100.0)
    assert arch_sep_cm > 18.0 and end_err_mm < 18.0, f"ACT latent/goal check failed: sep={arch_sep_cm:.1f}cm, err={end_err_mm:.1f}mm"

    print("\n[1] ACT CVAE 条件重建与隐空间解耦检验:")
    print(f"  ⚠️ 无 CVAE 纯 Transformer (`z=None`) 末轮 L1 重建误差 : {l1_det_hist[-1]:.4f} m (上下弧线风格打架模糊！)")
    print(f"  ✓ 完整 ACT (`CVAE + L1 + β*KL`) 末轮 L1 重建误差      : **{l1_act_hist[-1]:.4f} m** (误差降低 {(1 - l1_act_hist[-1]/l1_det_hist[-1])*100:.1f}%！)")
    print(f"  ✓ 隐变量 z 调控双弧线跨度 = **{arch_sep_cm:.1f} cm** | 推理期固定 `z = 0` 插槽终点误差 = **{end_err_mm:.1f} mm**！")

    # 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    axes[0].plot(l1_det_hist, "--", color="#e74c3c", lw=2.2, label="Transformer w/o CVAE (Mode Conflict)")
    axes[0].plot(l1_act_hist, "-", color="#27ae60", lw=2.5, label="Full ACT (With CVAE Style Latent z)")
    axes[0].set_title("Action Chunk L1 Reconstruction Loss (k=16)", fontsize=10.2)
    axes[0].set_xlabel("Training Epoch")
    axes[0].set_ylabel("Mean L1 Chunk Error (m)")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8.2)

    # 中图：可视化训练集全部样本在 CVAE 隐空间前两维 (z_0, z_1) 的自动聚类分流！
    with torch.no_grad():
        _, all_mu, _ = act_model.encode_style_z(Q_tr[::8], C_tr[::8])
    mu_np = all_mu.numpy()
    labels_style = np.arange(len(Q_tr))[::8] // 16 % 2
    axes[1].scatter(mu_np[labels_style == 0, 0], mu_np[labels_style == 0, 1], c="#2980b9", s=28, alpha=0.75, label="Style A Demos (+Arch)")
    axes[1].scatter(mu_np[labels_style == 1, 0], mu_np[labels_style == 1, 1], c="#e67e22", s=28, alpha=0.75, label="Style B Demos (-Arch)")
    axes[1].scatter([0.0], [0.0], marker="P", s=180, color="#27ae60", edgecolors="black", zorder=6, label="Inference Prior Mean z = 0")
    axes[1].set_title("CVAE Posterior Latent Space q_phi(z | A_t, q_t)", fontsize=10.2)
    axes[1].set_xlabel("Latent Dimension z[0]")
    axes[1].set_ylabel("Latent Dimension z[1]")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="best", fontsize=8.0)

    # 右图：不同隐变量 z 解码出的完整动作序列与 z=0 确定性部署轨迹
    for i in range(0, 16, 3):
        axes[2].plot(demos["trajs"][i, :, 0], demos["trajs"][i, :, 1], "-", color="#bdc3c7", lw=0.9, alpha=0.5)
    axes[2].plot(path_z_up[:, 0], path_z_up[:, 1], "--", color="#2980b9", lw=2.3, label="Decoded Chunk (z = mu_style_A)")
    axes[2].plot(path_z_down[:, 0], path_z_down[:, 1], "--", color="#e67e22", lw=2.3, label="Decoded Chunk (z = mu_style_B)")
    axes[2].plot(path_z_zero[:, 0], path_z_zero[:, 1], "o-", color="#27ae60", ms=3.5, lw=2.6, label="Eval Deployment (z = 0 Prior Mean)")
    axes[2].scatter([0.33], [0.01], marker="*", s=220, color="#f1c40f", edgecolors="black", zorder=6, label="Target Slot")
    axes[2].set_title("ACT Multi-Style Decoding & z=0 Deployment", fontsize=10.2)
    axes[2].set_xlabel("Workspace X (m)")
    axes[2].set_ylabel("Workspace Y (m)")
    axes[2].set_aspect("equal")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="lower right", fontsize=7.6)

    fig.tight_layout()
    print("\n[2] 保存 ACT CVAE 隐空间聚类与多风格解码三联图:")
    save_fig(fig, phase=9, filename="03_act_cvae_transformer.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么 ACT 训练时要用较大的 KL 权重 `β`，如果设 `β = 0`（退化为普通确定性自编码器 AE）推理时会发生什么事故？")
    print("A1: 若 `β = 0`，编码器会把风格推到远离原点的任意角落（如 `z = +50` 和 `z = -50`），原点 `z = 0` 变成训练期")
    print("    从未见过的真空荒漠！推理时强制塞入 `z = 0` 会让解码器输出完全错乱的飞车轨迹！")
    print("\nQ2: ACT 的解码器采用 DETR 式的 `k` 个并行 `action_queries` 一次性输出整块，相比 GPT 自回归逐帧生成有什么优势？")
    print("A2: 1) **推理速度快 `k` 倍**：`k=100` 步动作只需 1 次前向传播（~8ms），而非串行循环 100 次；")
    print("    2) 双向全局注意力让第 1 步动作和第 100 步收尾动作相互协调，避免自回归单向累积漂移！")


if __name__ == "__main__":
    main()
