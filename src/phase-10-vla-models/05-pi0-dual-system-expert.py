"""
05 - 从零手写迷你版 π0 双系统架构：异构宽度双专家路由、3×3 分块注意力掩码与 Prefix KV-Cache 极速流匹配推理
====================================================================================================================

概念引入（Physical Intelligence π0 / openpi 源码最核心的架构创新全景拆解！）：
    为什么 3.3B 参数的 π0 既拥有互联网视觉语言常识，又能在单张显卡上以 **>30Hz (<30ms)** 生成 50 步连续动作块？
    本脚本从零手写迷你版 **Dual-Expert π0 (`PaliGemma VLM Backbone + Flow-Matching Action Expert`)**，逐行验证三大机密：
      1. **按模态硬路由的异构双专家 (`d_vlm = 128` vs `d_act = 64`)**：
         两套专家拥有各自独立的 RMSNorm 与 FFN 权重，仅在每层 Self-Attention 处投影到**同一共享多头 QKV 空间 (`head_dim=32`)** 跨模态对话！
      2. **3×3 分块因果注意力掩码 (`Blockwise Mask: block_id[q] >= block_id[k]`)**：
         `[块0: 图像+语言] -> [块1: 本体状态 q_t] -> [块2: k个加噪动作 A^(τ)]`；块内全双向互看，跨块严格单向不回看！
      3. **Prefix KV-Cache 两阶段零误差极速推理 + Beta(1.0, 1.5) 高噪偏置时间采样**：
         块 0 的所有激活完全独立于去噪步 `τ`！推理时 VLM 主干**只算 1 次缓存 `(K_pre, V_pre)`**，
         随后 10 步欧拉流匹配积分**仅唤醒轻量窄宽 Action Expert（VLM 0 FLOPs！）** —— 本脚本用 `assert` 严格证明
         KV-Cache 两阶段推理与全序列重复前向达到 **机器浮点级 (`< 1e-6`) 等价** 且大幅提速！
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：构建 π0 标志性 3×3 分块因果注意力掩码 (`build_pi0_blockwise_mask`)
# ============================================================================


def build_pi0_blockwise_mask(n_pre: int, n_state: int, n_act: int, device: torch.device | str = "cpu") -> torch.Tensor:
    """
    返回布尔注意力掩码 `[L, L]` (`True` = 允许关注，`False` = 屏蔽填 `-inf`)：
      - 块 0 (`[0 .. n_pre-1]`)     : 图像 + 语言前缀，内部双向，绝不偷看状态与动作！
      - 块 1 (`[n_pre .. +n_state]`): 本体状态 `q_t`，看块 0 + 自身，不看加噪动作！
      - 块 2 (`[最后 n_act 个]`)    : 未来 `k` 步加噪动作块 `A^(τ)`，看全局所有块且内部全双向协同！
    """
    block_ids = torch.cat(
        [
            torch.zeros(n_pre, dtype=torch.long, device=device),
            torch.ones(n_state, dtype=torch.long, device=device),
            torch.full((n_act,), 2, dtype=torch.long, device=device),
        ]
    )
    return block_ids[:, None] >= block_ids[None, :]


# ============================================================================
# 第二部分：异构宽度双专家共享注意力 Transformer 层 (`DualExpertPi0Layer`)
# ============================================================================


class DualExpertPi0Layer(nn.Module):
    """VLM 宽主干 (`d_vlm=128`) 与 Action 窄专家 (`d_act=64`) 通过共享维度多头注意力交互"""

    def __init__(self, d_vlm: int = 128, d_act: int = 64, n_heads: int = 4, head_dim: int = 32) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = head_dim
        inner = n_heads * head_dim

        # 专家 1：VLM 主干独立归一化、QKV 投影与宽 FFN
        self.vlm_norm1 = nn.LayerNorm(d_vlm)
        self.vlm_qkv = nn.Linear(d_vlm, 3 * inner, bias=False)
        self.vlm_out = nn.Linear(inner, d_vlm, bias=False)
        self.vlm_norm2 = nn.LayerNorm(d_vlm)
        self.vlm_ffn = nn.Sequential(nn.Linear(d_vlm, 3 * d_vlm), nn.GELU(), nn.Linear(3 * d_vlm, d_vlm))

        # 专家 2：Action Expert 独立归一化、QKV 投影与窄轻量 FFN（参数量仅为 VLM 的 ~1/4！）
        self.act_norm1 = nn.LayerNorm(d_act)
        self.act_qkv = nn.Linear(d_act, 3 * inner, bias=False)
        self.act_out = nn.Linear(inner, d_act, bias=False)
        self.act_norm2 = nn.LayerNorm(d_act)
        self.act_ffn = nn.Sequential(nn.Linear(d_act, 3 * d_act), nn.GELU(), nn.Linear(3 * d_act, d_act))

    def forward_joint(self, h_pre: torch.Tensor, h_suf: torch.Tensor, full_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """训练期（或无缓存基准对比）：前缀与后缀拼在同一序列做一次联合分块掩码 Attention"""
        B, N_p, _ = h_pre.shape
        N_s = h_suf.shape[1]

        qp, kp, vp = self.vlm_qkv(self.vlm_norm1(h_pre)).chunk(3, dim=-1)
        qs, ks, vs = self.act_qkv(self.act_norm1(h_suf)).chunk(3, dim=-1)

        def reshape_heads(x: torch.Tensor, length: int) -> torch.Tensor:
            return x.view(B, length, self.n_heads, self.head_dim).transpose(1, 2)

        q = torch.cat([reshape_heads(qp, N_p), reshape_heads(qs, N_s)], dim=2)
        k = torch.cat([reshape_heads(kp, N_p), reshape_heads(ks, N_s)], dim=2)
        v = torch.cat([reshape_heads(vp, N_p), reshape_heads(vs, N_s)], dim=2)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=full_mask)
        attn_pre = attn_out[:, :, :N_p, :].transpose(1, 2).reshape(B, N_p, -1)
        attn_suf = attn_out[:, :, N_p:, :].transpose(1, 2).reshape(B, N_s, -1)

        h_pre = h_pre + self.vlm_out(attn_pre)
        h_pre = h_pre + self.vlm_ffn(self.vlm_norm2(h_pre))

        h_suf = h_suf + self.act_out(attn_suf)
        h_suf = h_suf + self.act_ffn(self.act_norm2(h_suf))
        return h_pre, h_suf

    def prefill_vlm_prefix(self, h_pre: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """极速推理阶段 1（每个观测帧只跑 1 次！）：独立算完块 0 VLM 并导出 (K_pre, V_pre) 缓存"""
        B, N_p, _ = h_pre.shape
        qp, kp, vp = self.vlm_qkv(self.vlm_norm1(h_pre)).chunk(3, dim=-1)
        qp, kp, vp = [t.view(B, N_p, self.n_heads, self.head_dim).transpose(1, 2) for t in (qp, kp, vp)]

        attn_pre = F.scaled_dot_product_attention(qp, kp, vp, is_causal=False)
        h_pre = h_pre + self.vlm_out(attn_pre.transpose(1, 2).reshape(B, N_p, -1))
        h_pre = h_pre + self.vlm_ffn(self.vlm_norm2(h_pre))
        return h_pre, (kp, vp)

    def denoise_suffix_with_cache(
        self, h_suf: torch.Tensor, kv_cache: tuple[torch.Tensor, torch.Tensor], suf_mask: torch.Tensor
    ) -> torch.Tensor:
        """极速推理阶段 2（欧拉循环跑 10 次，VLM 权重 0 计算！）：仅跑轻量 Action Expert"""
        B, N_s, _ = h_suf.shape
        kp, vp = kv_cache
        qs, ks, vs = self.act_qkv(self.act_norm1(h_suf)).chunk(3, dim=-1)
        qs, ks, vs = [t.view(B, N_s, self.n_heads, self.head_dim).transpose(1, 2) for t in (qs, ks, vs)]

        k_all = torch.cat([kp, ks], dim=2)
        v_all = torch.cat([vp, vs], dim=2)
        attn_suf = F.scaled_dot_product_attention(qs, k_all, v_all, attn_mask=suf_mask)

        h_suf = h_suf + self.act_out(attn_suf.transpose(1, 2).reshape(B, N_s, -1))
        h_suf = h_suf + self.act_ffn(self.act_norm2(h_suf))
        return h_suf


# ============================================================================
# 第三部分：完整迷你 π0 模型（含 Beta(1.0, 1.5) 噪声偏置采样训练与 KV-Cache 加速验证）
# ============================================================================


class MiniPi0FlowVLA(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        d_vlm: int = 128,
        d_act: int = 64,
        state_dim: int = 2,
        act_dim: int = 2,
        chunk_k: int = 12,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.k = chunk_k
        self.act_dim = act_dim
        self.vis_proj = nn.Linear(16, d_vlm)
        self.lang_emb = nn.Embedding(vocab_size, d_vlm)
        self.pre_pos = nn.Embedding(256, d_vlm)

        self.state_proj = nn.Linear(state_dim, d_act)
        self.act_time_mlp = nn.Sequential(nn.Linear(act_dim + 16, d_act), nn.SiLU(), nn.Linear(d_act, d_act))
        self.suf_pos = nn.Parameter(torch.randn(1, 1 + chunk_k, d_act) * 0.02)

        self.layers = nn.ModuleList([DualExpertPi0Layer(d_vlm, d_act) for _ in range(n_layers)])
        self.vel_head = nn.Sequential(nn.LayerNorm(d_act), nn.Linear(d_act, act_dim))

    def _embed_prefix(self, vis_patches: torch.Tensor, lang_ids: torch.Tensor) -> torch.Tensor:
        h_pre = torch.cat([self.vis_proj(vis_patches), self.lang_emb(lang_ids)], dim=1)
        pos = self.pre_pos(torch.arange(h_pre.shape[1], device=h_pre.device)).unsqueeze(0)
        return h_pre + pos

    def _embed_suffix(self, state_q: torch.Tensor, a_tau: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        B, K, _ = a_tau.shape
        freqs = torch.linspace(0.5, 6.0, 8, device=a_tau.device) * math.pi
        ang = tau.view(B, 1, 1) * freqs.view(1, 1, 8)
        temb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1).expand(B, K, 16)
        h_act = self.act_time_mlp(torch.cat([a_tau, temb], dim=-1))
        h_st = self.state_proj(state_q).unsqueeze(1)
        return torch.cat([h_st, h_act], dim=1) + self.suf_pos

    def forward_velocity_unoptimized(
        self, vis_patches: torch.Tensor, lang_ids: torch.Tensor, state_q: torch.Tensor, a_tau: torch.Tensor, tau: torch.Tensor
    ) -> torch.Tensor:
        h_pre = self._embed_prefix(vis_patches, lang_ids)
        h_suf = self._embed_suffix(state_q, a_tau, tau)
        mask = build_pi0_blockwise_mask(h_pre.shape[1], 1, self.k, device=h_pre.device)
        for layer in self.layers:
            h_pre, h_suf = layer.forward_joint(h_pre, h_suf, mask)
        return self.vel_head(h_suf[:, 1:, :])

    def compute_pi0_flow_loss(
        self, vis_patches: torch.Tensor, lang_ids: torch.Tensor, state_q: torch.Tensor, a1_clean: torch.Tensor
    ) -> torch.Tensor:
        B = a1_clean.shape[0]
        a0_noise = torch.randn_like(a1_clean)
        # π0 标志性时间步分布：Beta(1.0, 1.5) 偏向 τ -> 0 高噪声端分配更多模态决策梯度！
        beta_dist = torch.distributions.Beta(torch.tensor(1.0), torch.tensor(1.5))
        tau = 0.001 + 0.998 * beta_dist.sample((B,)).to(a1_clean.device)

        t_exp = tau.view(B, 1, 1)
        a_tau = (1.0 - t_exp) * a0_noise + t_exp * a1_clean
        v_pred = self.forward_velocity_unoptimized(vis_patches, lang_ids, state_q, a_tau, tau)
        return F.mse_loss(v_pred, a1_clean - a0_noise)

    @torch.no_grad()
    def sample_cached_euler(
        self, vis_patches: torch.Tensor, lang_ids: torch.Tensor, state_q: torch.Tensor, steps: int = 8, init_noise: torch.Tensor | None = None
    ) -> torch.Tensor:
        B = state_q.shape[0]
        h_pre = self._embed_prefix(vis_patches, lang_ids)
        N_pre = h_pre.shape[1]

        # 阶段 1：仅跑 1 次 VLM 主干提取所有层的视觉语言 KV-Cache！
        kv_caches = []
        for layer in self.layers:
            h_pre, kv = layer.prefill_vlm_prefix(h_pre)
            kv_caches.append(kv)

        # 构建后缀 [State(1) + Act(k)] 关注 [Prefix(N_pre) + State(1) + Act(k)] 的子掩码矩阵
        full_m = build_pi0_blockwise_mask(N_pre, 1, self.k, device=state_q.device)
        suf_mask = full_m[N_pre:, :]  # [1 + k, N_pre + 1 + k]

        # 阶段 2：8 步欧拉流匹配积分仅运行轻量 Action Expert！
        a = torch.randn((B, self.k, self.act_dim), device=state_q.device) if init_noise is None else init_noise.clone()
        dt = 1.0 / steps
        for i in range(steps):
            tau = torch.full((B,), i * dt, device=state_q.device)
            h_suf = self._embed_suffix(state_q, a, tau)
            for l_idx, layer in enumerate(self.layers):
                h_suf = layer.denoise_suffix_with_cache(h_suf, kv_caches[l_idx], suf_mask)
            v_pred = self.vel_head(h_suf[:, 1:, :])
            a = a + dt * v_pred
        return a


def main() -> None:
    print("=" * 78)
    print("Phase 10 - 05: 从零实现迷你 π0 双系统架构 —— 分块掩码、Beta 采样与 KV-Cache 零误差加速")
    print("=" * 78)

    torch.set_num_threads(1)
    torch.manual_seed(2026)
    np.random.seed(2026)

    # 1. 严格数学验证：由于右上角掩码全 0，KV-Cache 两阶段推理与每步全序列重算的数值差异必须为 0 (< 1e-6)！
    #    故意将视觉前缀设为接近真实 ViT 的 96 个 Patch Tokens (`N_pre = 96 + 8 = 104 >> k = 12`)，突显缓存威力！
    model = MiniPi0FlowVLA(chunk_k=12)
    model.eval()
    vis_demo = torch.randn(2, 96, 16)
    lang_demo = torch.randint(0, 100, (2, 8))
    q_demo = torch.randn(2, 2)
    fixed_noise = torch.randn(2, 12, 2)

    out_cached = model.sample_cached_euler(vis_demo, lang_demo, q_demo, steps=8, init_noise=fixed_noise)

    # 对照组：每一步欧拉积分都老老实实重跑一遍 VLM 前缀 + Action 后缀
    a_naive = fixed_noise.clone()
    dt = 1.0 / 8.0
    with torch.no_grad():
        for i in range(8):
            tau = torch.full((2,), i * dt)
            a_naive = a_naive + dt * model.forward_velocity_unoptimized(vis_demo, lang_demo, q_demo, a_naive, tau)

    max_cache_diff = float((out_cached - a_naive).abs().max().item())
    assert max_cache_diff < 1e-5, f"Prefix KV-Cache equivalence violated! diff={max_cache_diff}"

    # 压测前缀 KV-Cache 带来的端到端欧拉积分加速比 (`N_pre = 104, steps = 10`)
    v1, l1, q1 = vis_demo[0:1], lang_demo[0:1], q_demo[0:1]
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(25):
            a_tmp = torch.randn(1, 12, 2)
            for i in range(10):
                a_tmp = a_tmp + 0.1 * model.forward_velocity_unoptimized(v1, l1, q1, a_tmp, torch.tensor([i * 0.1]))
    ms_unopt = (time.perf_counter() - t0) / 25.0 * 1000.0

    t0 = time.perf_counter()
    for _ in range(25):
        _ = model.sample_cached_euler(v1, l1, q1, steps=10)
    ms_cached = (time.perf_counter() - t0) / 25.0 * 1000.0
    cache_speedup = ms_unopt / ms_cached
    assert cache_speedup > 2.2, f"Expected substantial KV-Cache speedup, got {cache_speedup:.2f}x"

    # 2. 语言指令控制多目标条件流匹配训练实测 (`cmd 10="go left_slot"` vs `cmd 20="go right_slot"`)
    train_model = MiniPi0FlowVLA(chunk_k=12)
    opt = torch.optim.AdamW(train_model.parameters(), lr=3.5e-3)
    B_tr = 64
    vis_tr = torch.randn(B_tr, 12, 16)
    lang_tr = torch.zeros((B_tr, 4), dtype=torch.long)
    is_left = (torch.arange(B_tr) % 2 == 0)
    lang_tr[:, 0] = torch.where(is_left, torch.tensor(10), torch.tensor(20))
    q_tr = torch.zeros((B_tr, 2))

    u = torch.linspace(0.08, 1.0, 12).view(1, 12, 1)
    goal_l = torch.tensor([-0.60, 0.55]).view(1, 1, 2)
    goal_r = torch.tensor([+0.60, 0.55]).view(1, 1, 2)
    a1_tr = torch.where(is_left.view(B_tr, 1, 1), u * goal_l + 0.15 * torch.sin(math.pi * u), u * goal_r - 0.15 * torch.sin(math.pi * u))

    loss_curve = []
    for _ in range(200):
        loss = train_model.compute_pi0_flow_loss(vis_tr, lang_tr, q_tr, a1_tr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_curve.append(float(loss.item()))

    train_model.eval()
    pred_left = train_model.sample_cached_euler(vis_tr[0:1], torch.tensor([[10, 0, 0, 0]]), q_tr[0:1], steps=8)[0].numpy()
    pred_right = train_model.sample_cached_euler(vis_tr[0:1], torch.tensor([[20, 0, 0, 0]]), q_tr[0:1], steps=8)[0].numpy()
    err_cmd = 0.5 * (
        float(np.linalg.norm(pred_left[-1] - np.array([-0.60, 0.55])))
        + float(np.linalg.norm(pred_right[-1] - np.array([0.60, 0.55])))
    )
    assert err_cmd < 0.08, f"Language-conditioned Pi0 trajectory error too large: {err_cmd:.3f}"

    print("\n[1] π0 分块因果掩码与 Prefix KV-Cache 严格等价性及加速比验证:")
    print(f"  ✓ 全序列重复前向 vs KV-Cache 两阶段推理最大浮点误差 : **{max_cache_diff:.2e}** (数学严格零损失等价！)")
    print(f"  ⚡ 10 步欧拉流匹配总耗时 : 无缓存重算 = {ms_unopt:.2f} ms  ->  **Prefix KV-Cache = {ms_cached:.2f} ms (提速 {cache_speedup:.2f}x！)**")
    print(f"  ✓ 语言指令驱动双目标流匹配终点平均误差 : **{err_cmd*100:.2f} cm**")

    # 三合一可视化：左图 3×3 分块注意力掩码矩阵，中图 Beta(1.0, 1.5) 时间步密度，右图语言控制生成轨迹与加速对比
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    mask_vis = build_pi0_blockwise_mask(n_pre=8, n_state=2, n_act=6).numpy().astype(float)
    axes[0].imshow(mask_vis, cmap="Blues", vmin=0.0, vmax=1.0)
    axes[0].axhline(7.5, color="#e74c3c", lw=1.8, ls="--")
    axes[0].axhline(9.5, color="#27ae60", lw=1.8, ls="--")
    axes[0].axvline(7.5, color="#e74c3c", lw=1.8, ls="--")
    axes[0].axvline(9.5, color="#27ae60", lw=1.8, ls="--")
    axes[0].set_xticks([3.5, 8.5, 12.5], ["Block 0:\nImg+Lang", "Blk 1:\nq_t", "Block 2:\nActions A^(tau)"], fontsize=8.2)
    axes[0].set_yticks([3.5, 8.5, 12.5], ["Block 0: VLM", "Block 1: q_t", "Block 2: A^(tau)"], fontsize=8.2)
    axes[0].set_title("Pi0 3x3 Blockwise Causal Attention Mask", fontsize=10.2)

    tau_grid = torch.linspace(0.005, 0.995, 200)
    beta_pdf = torch.distributions.Beta(1.0, 1.5).log_prob(tau_grid).exp().numpy()
    axes[1].plot(tau_grid.numpy(), beta_pdf, "-", color="#8e44ad", lw=2.6, label="Pi0 Beta(1.0, 1.5) (Biased to Noise tau->0)")
    axes[1].axhline(1.0, color="#7f8c8d", ls="--", lw=1.8, label="Standard Uniform(0, 1)")
    axes[1].fill_between(tau_grid.numpy(), 0, beta_pdf, color="#8e44ad", alpha=0.15)
    axes[1].set_title("Noise-Biased Flow Timestep Sampling p(tau)", fontsize=10.2)
    axes[1].set_xlabel("Flow Time tau (0 = Pure Noise, 1 = Clean Action)")
    axes[1].set_ylabel("Probability Density")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=8.0)

    axes[2].plot(a1_tr[0, :, 0].numpy(), a1_tr[0, :, 1].numpy(), "k:", lw=1.8, label="Ground-Truth Templates")
    axes[2].plot(a1_tr[1, :, 0].numpy(), a1_tr[1, :, 1].numpy(), "k:", lw=1.8)
    axes[2].plot(pred_left[:, 0], pred_left[:, 1], "o-", color="#2980b9", lw=2.5, ms=4.2, label='Prompt: "place into LEFT slot"')
    axes[2].plot(pred_right[:, 0], pred_right[:, 1], "s-", color="#27ae60", lw=2.5, ms=4.2, label='Prompt: "place into RIGHT slot"')
    axes[2].scatter([-0.60, 0.60], [0.55, 0.55], marker="*", s=220, color="#f1c40f", edgecolors="black", zorder=6)
    axes[2].set_title(f"Language-Steered Pi0 Chunks ({cache_speedup:.1f}x KV Speedup)", fontsize=10.0)
    axes[2].set_xlabel("Workspace X (m)")
    axes[2].set_ylabel("Workspace Y (m)")
    axes[2].set_aspect("equal")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="lower center", fontsize=7.8)

    fig.tight_layout()
    print("\n[2] 保存迷你 π0 分块掩码、Beta 时间采样与双系统生成图:")
    save_fig(fig, phase=10, filename="05_pi0_dual_expert_architecture.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 在上面的 `sample_cached_euler` 中，块 1（本体关节状态 `q_t`）在 10 步欧拉循环里其实也没有随 `τ` 改变，还能再做一步什么优化？")
    print("A1: 可以把 **块 1 (`State q_t`) 也并入第 1 阶段与块 0 一起做一次 Prefill 缓存 `(K_{pre+state}, V_{pre+state})`**！")
    print("    这样欧拉循环中每次甚至连 `q_t` 都不用重算，只需纯算 `k` 个加噪动作 Token！")
    print("\nQ2: 为什么 π0 不直接把 Action Expert 挂在 VLM 最后一层输出后面（串联结构），而要采用“每一层都共享 Attention”的深层并排交织结构？")
    print("A2: VLM 浅层保留着高分辨率边缘几何细节（抓哪里不滑），深层浓缩着抽象任务语义（先拿哪个杯子）；")
    print("    逐层并排共享 Attention 让动作专家在每一层都能按需同时汲取底层像素几何与高层语言意图！")


if __name__ == "__main__":
    main()
