"""
04 - 单系统自回归 VLA 输出头剖析：词表尾部动作借壳、串行 KV-Cache 解码瓶颈与 OpenVLA-OFT 并行块跃迁
========================================================================================================

概念引入（OpenVLA 7B 为什么只跑得出 5Hz，而改了输出头的 OpenVLA-OFT 瞬间狂飙 26~50 倍？）：
    第二代开源 VLA 标杆 `OpenVLA` 为了零侵入复用 Llama-2 语言模型头 `lm_head [D, 32000]`：
      1. **借壳词表尾部 256 个生僻词**：将 `[31744..31999]` 当作 `<act_bin_0..255>`，输入 `[图像 Patch + 语言指令]`，
         用标准交叉熵训练模型逐个吐出动作 Token；
      2. ❌ **串行自回归瓶颈**：哪怕开了 KV-Cache，生成 `M = k × d_a = 8 × 7 = 56` 个动作 Token 也必须把整个 Transformer 层栈
         串行循环调用 **56 次**！在真机 50Hz 控制环里寸步难行！
      3. ✅ **OpenVLA-OFT (Kim et al., RSS 2025) 破局革命**：
         在输入末尾一次性塞入 `M` 个空白动作查询占位符 `<ACT_QUERY>`，把动作区的因果三角掩码改为**全双向注意力掩码**，
         单次 `1 Forward Pass` 并行经连续 L1 头吐出整块连续动作 —— **不仅推理提速数十倍，多模态精度还反超离散交叉熵**！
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
# 第一部分：构建支持“串行 KV-Cache 自回归词表解码”与“OFT 并行双向连续块解码”的对比 VLA 主干
# ============================================================================


class MiniDecoderLayerWithCache(nn.Module):
    def __init__(self, d_model: int = 128, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, 3 * d_model), nn.GELU(), nn.Linear(3 * d_model, d_model))

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, L, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(out.transpose(1, 2).reshape(B, L, D))
        x = x + self.ffn(self.ln2(x))
        return x, (k, v)


class AutoregressiveDiscreteVLA(nn.Module):
    """复刻 OpenVLA：借用词表尾部 `[vocab_size - 256, vocab_size)` 作为离散动作桶，自回归逐个生成！"""

    def __init__(self, vocab_size: int = 2048, n_bins: int = 256, d_model: int = 128, n_layers: int = 4) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.n_bins = n_bins
        self.act_token_start = vocab_size - n_bins
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.vis_proj = nn.Linear(32, d_model)
        self.pos_emb = nn.Embedding(512, d_model)
        self.layers = nn.ModuleList([MiniDecoderLayerWithCache(d_model) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def quantize_to_vocab_tail(self, norm_act_flat: torch.Tensor) -> torch.Tensor:
        bins = torch.round((torch.clamp(norm_act_flat, -1.0, 1.0) + 1.0) * 0.5 * (self.n_bins - 1)).long()
        return self.vocab_size - 1 - bins

    def dequantize_from_vocab_tail(self, token_ids: torch.Tensor) -> torch.Tensor:
        bins = torch.clamp(self.vocab_size - 1 - token_ids, 0, self.n_bins - 1).float()
        return (bins / (self.n_bins - 1)) * 2.0 - 1.0

    def compute_ce_loss(self, vis_tokens: torch.Tensor, lang_ids: torch.Tensor, target_act_flat: torch.Tensor) -> torch.Tensor:
        """注意训练时仅对动作槽位计算交叉熵，视觉与语言 Prompt 标签填 `-100` 忽略！"""
        B, N_v, _ = vis_tokens.shape
        N_l = lang_ids.shape[1]
        M = target_act_flat.shape[1]
        act_ids = self.quantize_to_vocab_tail(target_act_flat)  # [B, M]

        # Teacher-Forcing 输入序列: [Vis_Tokens, Lang_Tokens, Act_0 .. Act_{M-2}]
        prefix_h = torch.cat([self.vis_proj(vis_tokens), self.tok_emb(lang_ids)], dim=1)
        full_in = torch.cat([prefix_h, self.tok_emb(act_ids[:, :-1])], dim=1)  # [B, N_v + N_l + M - 1, D]
        L = full_in.shape[1]
        pos = self.pos_emb(torch.arange(L, device=full_in.device)).unsqueeze(0)
        h = full_in + pos

        causal_mask = torch.tril(torch.ones((L, L), dtype=torch.bool, device=h.device))
        for layer in self.layers:
            h, _ = layer(h, attn_mask=causal_mask)
        logits = self.lm_head(self.ln_f(h))

        # 精确对齐 Shift-by-1 预测位置：从最后一个语言 Token (索引 N_v + N_l - 1) 起预测 Act_0 .. Act_{M-1}！
        act_logits = logits[:, N_v + N_l - 1 :, :]  # [B, M, vocab_size]
        return F.cross_entropy(act_logits.reshape(-1, self.vocab_size), act_ids.reshape(-1))

    @torch.no_grad()
    def generate_actions_autoregressive(self, vis_tokens: torch.Tensor, lang_ids: torch.Tensor, num_act_tokens: int) -> torch.Tensor:
        """带 KV-Cache 的逐 Token 串行解码（严格约束仅在词表尾部 256 个动作桶内取 argmax！）"""
        B = vis_tokens.shape[0]
        prefix = torch.cat([self.vis_proj(vis_tokens), self.tok_emb(lang_ids)], dim=1)
        L_pre = prefix.shape[1]
        h = prefix + self.pos_emb(torch.arange(L_pre, device=prefix.device)).unsqueeze(0)
        causal_pre = torch.tril(torch.ones((L_pre, L_pre), dtype=torch.bool, device=h.device))

        caches = []
        for layer in self.layers:
            h, kv = layer(h, attn_mask=causal_pre)
            caches.append(kv)

        # 第 1 个动作 Token 由前缀末尾隐状态吐出
        last_logits = self.lm_head(self.ln_f(h[:, -1:, :]))[:, 0, self.act_token_start :]
        cur_tok = last_logits.argmax(dim=-1, keepdim=True) + self.act_token_start
        out_ids = [cur_tok]

        # 后续 M-1 个动作 Token 必须一步接一步串行循环！
        for step_i in range(1, num_act_tokens):
            step_h = self.tok_emb(cur_tok) + self.pos_emb(torch.tensor([[L_pre + step_i - 1]], device=h.device))
            for l_idx, layer in enumerate(self.layers):
                step_h, caches[l_idx] = layer(step_h, kv_cache=caches[l_idx])
            step_logits = self.lm_head(self.ln_f(step_h))[:, 0, self.act_token_start :]
            cur_tok = step_logits.argmax(dim=-1, keepdim=True) + self.act_token_start
            out_ids.append(cur_tok)

        pred_ids = torch.cat(out_ids, dim=1)
        return self.dequantize_from_vocab_tail(pred_ids)


class ParallelOFTContinuousVLA(nn.Module):
    """复刻 OpenVLA-OFT：输入拼接 `k` 个可学习空动作查询 Token + 双向注意力 + 单次前向并行输出连续块！"""

    def __init__(self, vocab_size: int = 2048, chunk_k: int = 8, act_dim: int = 7, d_model: int = 128, n_layers: int = 4) -> None:
        super().__init__()
        self.k = chunk_k
        self.act_dim = act_dim
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.vis_proj = nn.Linear(32, d_model)
        self.empty_act_queries = nn.Parameter(torch.randn(1, chunk_k, d_model) * 0.02)
        self.pos_emb = nn.Embedding(512, d_model)
        self.layers = nn.ModuleList([MiniDecoderLayerWithCache(d_model) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.l1_action_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, act_dim), nn.Tanh())

    def forward_chunk(self, vis_tokens: torch.Tensor, lang_ids: torch.Tensor) -> torch.Tensor:
        B = vis_tokens.shape[0]
        prefix = torch.cat([self.vis_proj(vis_tokens), self.tok_emb(lang_ids)], dim=1)
        queries = self.empty_act_queries.expand(B, -1, -1)
        seq = torch.cat([prefix, queries], dim=1)
        L = seq.shape[1]
        h = seq + self.pos_emb(torch.arange(L, device=seq.device)).unsqueeze(0)

        # 全双向注意力（或前缀因果+动作区全双向），单次前向 1 Pass 完成全部 k×7 动作预测！
        for layer in self.layers:
            h, _ = layer(h, attn_mask=None)
        h_act = self.ln_f(h[:, -self.k :, :])
        return self.l1_action_head(h_act)  # [B, k, 7]


def main() -> None:
    print("=" * 78)
    print("Phase 10 - 04: 自回归离散 VLA 词表借壳机制 vs OpenVLA-OFT 并行双向块解码加速")
    print("=" * 78)

    torch.set_num_threads(1)
    torch.manual_seed(42)

    # 1. 构造语言条件多目标抓取数据集 (`"pick red"=0` vs `"pick blue"=1`，预测未来 k=8 步 × 7-DoF = 56 浮点数)
    B_data, N_vis, N_lang, chunk_k, act_dim = 64, 16, 6, 8, 7
    vis_x = torch.randn(B_data, N_vis, 32)
    lang_x = torch.randint(10, 500, (B_data, N_lang))
    # 让第一个词 ID 决定目标分支，检验两种 VLA 头都能打通语言->动作端到端梯度！
    cmd_flag = (torch.arange(B_data) % 2).float()
    lang_x[:, 0] = torch.where(cmd_flag > 0.5, torch.tensor(101), torch.tensor(202))

    u = torch.linspace(0.1, 1.0, chunk_k).view(1, chunk_k, 1)
    target_chunks = torch.where(
        cmd_flag.view(B_data, 1, 1) > 0.5,
        0.75 * torch.sin(math.pi * u) * torch.tensor([1.0, -0.5, 0.8, 0.2, -0.3, 0.4, 1.0]),
        -0.65 * torch.sin(math.pi * u) * torch.tensor([0.8, 0.7, -0.6, -0.4, 0.5, -0.2, -1.0]),
    )
    target_flat = target_chunks.reshape(B_data, chunk_k * act_dim)

    ar_vla = AutoregressiveDiscreteVLA(vocab_size=2048, n_bins=256, d_model=128, n_layers=4)
    oft_vla = ParallelOFTContinuousVLA(vocab_size=2048, chunk_k=chunk_k, act_dim=act_dim, d_model=128, n_layers=4)

    # 校验词表尾部 ID 借壳范围：必须严格落在 `[2048 - 256, 2047] = [1792, 2047]`！
    test_ids = ar_vla.quantize_to_vocab_tail(target_flat)
    assert int(test_ids.min()) >= 1792 and int(test_ids.max()) <= 2047

    opt_ar = torch.optim.AdamW(ar_vla.parameters(), lr=3e-3)
    opt_oft = torch.optim.AdamW(oft_vla.parameters(), lr=3e-3)
    for _ in range(95):
        loss_ar = ar_vla.compute_ce_loss(vis_x, lang_x, target_flat)
        opt_ar.zero_grad()
        loss_ar.backward()
        opt_ar.step()

        pred_oft = oft_vla.forward_chunk(vis_x, lang_x)
        loss_oft = F.l1_loss(pred_oft, target_chunks)
        opt_oft.zero_grad()
        loss_oft.backward()
        opt_oft.step()

    ar_pred = ar_vla.generate_actions_autoregressive(vis_x[:8], lang_x[:8], num_act_tokens=chunk_k * act_dim)
    with torch.no_grad():
        oft_pred = oft_vla.forward_chunk(vis_x[:8], lang_x[:8]).reshape(8, -1)

    l1_err_ar = float(F.l1_loss(ar_pred, target_flat[:8]).item())
    l1_err_oft = float(F.l1_loss(oft_pred, target_flat[:8]).item())

    # 2. 压测不同动作块长度 `k ∈ {1, 4, 8, 16, 24}`（对应 `7 ~ 168` 个动作维度）下的单次推理耗时缩放规律！
    k_list = [1, 4, 8, 16, 24]
    lat_ar_ms, lat_oft_ms = [], []
    v1, l1 = vis_x[0:1], lang_x[0:1]

    for k_val in k_list:
        m_toks = k_val * act_dim
        oft_bench = ParallelOFTContinuousVLA(chunk_k=k_val, act_dim=act_dim)
        oft_bench.eval()
        ar_vla.eval()

        # 预热
        _ = ar_vla.generate_actions_autoregressive(v1, l1, num_act_tokens=7)
        with torch.no_grad():
            _ = oft_bench.forward_chunk(v1, l1)

        t0 = time.perf_counter()
        for _ in range(15):
            _ = ar_vla.generate_actions_autoregressive(v1, l1, num_act_tokens=m_toks)
        lat_ar_ms.append((time.perf_counter() - t0) / 15.0 * 1000.0)

        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(15):
                _ = oft_bench.forward_chunk(v1, l1)
        lat_oft_ms.append((time.perf_counter() - t0) / 15.0 * 1000.0)

    speedup_k24 = lat_ar_ms[-1] / lat_oft_ms[-1]
    assert l1_err_ar < 0.06 and l1_err_oft < 0.03, f"Accuracy check failed: ar={l1_err_ar:.4f}, oft={l1_err_oft:.4f}"
    assert speedup_k24 > 12.0, f"Parallel OFT decoding must dramatically beat serial AR decoding, got {speedup_k24:.1f}x"

    print("\n[1] 两种 VLA 输出头精度与词表尾部映射验证 (`k=8, 7-DoF => 56 维动作块`):")
    print(f"  ✓ 词表尾部借壳区间 : Token ID ∈ [{int(test_ids.min())}, {int(test_ids.max())}] (词表总长 2048 末尾 256 槽位)")
    print(f"  ✓ 端到端拟合 L1 误差 : 自回归 256 桶交叉熵 = {l1_err_ar:.4f} (受限于量化桶宽) | **OFT 连续并行头 = {l1_err_oft:.4f}**！")

    print("\n[2] 动作块视野扩张 (`k = 1 -> 24`, 即 `7 -> 168` 动作标量) 推理延迟缩放实测:")
    for kv, ta_ms, to_ms in zip(k_list, lat_ar_ms, lat_oft_ms):
        print(f"  • Chunk k={kv:2d} ({kv*7:3d} vals) : 自回归串行 = {ta_ms:6.2f} ms  vs  OFT 单次并行 = **{to_ms:5.2f} ms** (提速 **{ta_ms/to_ms:4.1f}x**)")

    # 双图可视化
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.9))

    m_vals = [kv * 7 for kv in k_list]
    axes[0].plot(m_vals, lat_ar_ms, "o--", color="#e74c3c", lw=2.4, ms=6.0, label="Autoregressive VLA (O(k * d_a) Serial Passes!)")
    axes[0].plot(m_vals, lat_oft_ms, "s-", color="#27ae60", lw=2.6, ms=6.0, label="Parallel OFT VLA (O(1) Single Forward Pass!)")
    axes[0].set_title(f"Inference Latency Scaling (Up to {speedup_k24:.1f}x Faster!)", fontsize=10.8)
    axes[0].set_xlabel("Total Action Scalars Decoded per Chunk (k * 7)")
    axes[0].set_ylabel("Inference Latency (ms)")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper left", fontsize=8.8)

    t_steps = np.arange(chunk_k)
    gt_c0 = target_chunks[0, :, 0].numpy()
    ar_c0 = ar_pred[0].view(chunk_k, act_dim)[:, 0].numpy()
    oft_c0 = oft_pred[0].view(chunk_k, act_dim)[:, 0].numpy()
    axes[1].plot(t_steps, gt_c0, "k:", lw=2.2, label="Ground-Truth Expert Action")
    axes[1].plot(t_steps, ar_c0, "o--", color="#e67e22", lw=2.0, label=f"256-Bin Autoregressive (L1={l1_err_ar:.4f})")
    axes[1].plot(t_steps, oft_c0, "s-", color="#2980b9", lw=2.5, label=f"Parallel Continuous L1 Head (L1={l1_err_oft:.4f})")
    axes[1].set_title("Action Chunk Trajectory Precision (k=8, Joint #0)", fontsize=10.8)
    axes[1].set_xlabel("Future Step Index Within Chunk")
    axes[1].set_ylabel("Normalized Action Value [-1, 1]")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    print("\n[3] 保存自回归离散 VLA vs 并行 OFT 延迟与精度对比图:")
    save_fig(fig, phase=10, filename="04_autoregressive_vs_parallel_oft_vla.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 在训练自回归 VLA 的 `CrossEntropyLoss` 时，为什么视觉和语言指令位置的目标 Label 必须填 `-100` (`ignore_index`)？")
    print("A1: 机器人演示数据集的语言指令高度单一重复（例如 500 条全是 `'pick up the cup'`）；如果对语言前缀也算交叉熵，")
    print("    VLM 会在几百步内严重过拟合背诵这几句短语，彻底摧毁预训练语言空间的开放词汇泛化能力！")
    print("\nQ2: OpenVLA-OFT 的连续 L1 并行头这么快又准，它在什么极端任务上仍不如 π0 的流匹配动作专家？")
    print("A2: 当下游任务存在强烈对称双峰分叉（例如既可以从左边递剪刀也可以从右边递）且训练集中没有语言消歧时，")
    print("    确定性 L1 头没有随机隐变量或噪声输入，仍可能偏向模态中位数，而 π0 的 Flow Action Expert 天然具备多峰生成能力！")


if __name__ == "__main__":
    main()
