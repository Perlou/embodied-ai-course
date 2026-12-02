"""
06 - 跨本体联合训练管线：异构自由度零填充对齐、`masked_flow_matching_loss` 与按本体隔离归一化统计量
============================================================================================================

概念引入（Open X-Embodiment / π0 如何把 7-DoF 单臂、14-DoF 双臂和 22-DoF 灵巧手塞进同一个神经网络？）：
    跨本体预训练（Cross-Embodiment Co-Training）里潜伏着两个足以毁掉千卡训练任务的工程静默炸弹：
      1. 💣 **炸弹一：漏乘 `action_mask` 引发填充位纯白噪污染！**
         设统一槽位宽度 `D_max = 24`。对于 7-DoF 单臂，真实动作后 17 维补 `0`，但流匹配起点噪声 `A^(0) ~ N(0, I)`
         在全部 24 维上都是非零随机数！若直接调 `F.mse_loss(v_pred, A1 - A0)`，网络被迫分出 `17/24 = 71%` 的容量去拟合
         无效维度的纯白噪 `-A^(0)_pad`，有效关节精度暴跌！必须使用 **`masked_flow_matching_loss`**！
      2. 💣 **炸弹二：跨本体混算一套全局 `q01 / q99` 统计量！**
         单臂第 0 维是笛卡尔微增量 `Δx ∈ [-0.015, +0.015] m`，而双臂第 0 维是肩部绝对关节角 `q_0 ∈ [-2.8, +2.8] rad`（差 180 倍！）。
         若混算全局分位数，单臂动作全被挤进 `[-0.005, +0.005]` 浮点死区！必须以 **`embodiment_id`** 隔离归一化字典！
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
# 第一部分：按 `embodiment_id` 隔离统计量的跨本体填充对齐数据管线与掩码流匹配损失
# ============================================================================

EMBODIMENT_SPECS = {
    0: {"name": "7-DoF Franka Delta-EEF", "dof": 7, "scale": 0.018},    # 毫米/厘米级微小末端增量 (±1.8 cm)
    1: {"name": "14-DoF ALOHA Bimanual", "dof": 14, "scale": 2.40},     # 弧度级大幅绝对关节角 (±2.4 rad，相差 133 倍！)
    2: {"name": "22-DoF Dexterous Hand", "dof": 22, "scale": 1.15},     # 22 自由度五指灵巧手关节角
}
D_MAX = 24


class PerEmbodimentNormalizer:
    """支持 `isolated=True`（按本体独立分位数归一化，工业标准）vs `isolated=False`（全局混算反面教材）"""

    def __init__(self, d_max: int = D_MAX, isolated: bool = True) -> None:
        self.d_max = d_max
        self.isolated = isolated
        self.stats: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def fit(self, raw_batches: dict[int, np.ndarray]) -> None:
        if self.isolated:
            for eid, arr in raw_batches.items():
                dof = arr.shape[-1]
                q01 = np.zeros(self.d_max, dtype=np.float32)
                q99 = np.ones(self.d_max, dtype=np.float32)
                flat = arr.reshape(-1, dof)
                q01[:dof] = np.percentile(flat, 1.0, axis=0)
                q99[:dof] = np.percentile(flat, 99.0, axis=0)
                self.stats[eid] = (q01, q99)
        else:
            # ❌ 反面教材：所有本体零填充后混在一起算一套全局分位数！
            padded_all = []
            for eid, arr in raw_batches.items():
                pad = np.zeros((*arr.shape[:-1], self.d_max), dtype=np.float32)
                pad[..., : arr.shape[-1]] = arr
                padded_all.append(pad.reshape(-1, self.d_max))
            cat = np.concatenate(padded_all, axis=0)
            g_q01 = np.percentile(cat, 1.0, axis=0).astype(np.float32)
            g_q99 = np.percentile(cat, 99.0, axis=0).astype(np.float32)
            for eid in raw_batches:
                self.stats[eid] = (g_q01, g_q99)

    def normalize_and_pad(self, eid: int, raw_chunk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回 `(padded_norm_chunk [N, k, D_max], action_mask [N, D_max])`"""
        N, k, dof = raw_chunk.shape
        q01, q99 = self.stats[eid]
        span = np.maximum(q99[:dof] - q01[:dof], 1e-6)
        norm_valid = np.clip(2.0 * (raw_chunk - q01[:dof]) / span - 1.0, -1.0, 1.0)

        padded = np.zeros((N, k, self.d_max), dtype=np.float32)
        padded[:, :, :dof] = norm_valid
        mask = np.zeros((N, self.d_max), dtype=np.float32)
        mask[:, :dof] = 1.0
        return padded, mask

    def unnormalize_valid(self, eid: int, padded_pred: np.ndarray) -> np.ndarray:
        dof = EMBODIMENT_SPECS[eid]["dof"]
        q01, q99 = self.stats[eid]
        span = np.maximum(q99[:dof] - q01[:dof], 1e-6)
        valid_norm = np.clip(padded_pred[..., :dof], -1.0, 1.0)
        return 0.5 * (valid_norm + 1.0) * span + q01[:dof]


def masked_flow_matching_loss(
    v_pred: torch.Tensor,
    a_noise: torch.Tensor,
    a_clean: torch.Tensor,
    act_mask: torch.Tensor,
    apply_mask: bool = True,
) -> torch.Tensor:
    """严格屏蔽无效零填充维度的跨本体条件流匹配损失函数"""
    target_v = a_clean - a_noise
    sq_err = (v_pred - target_v).pow(2)  # [B, k, D_max]
    if not apply_mask:
        return sq_err.mean()
    mask = act_mask.unsqueeze(1)          # [B, 1, D_max]
    valid_count = (mask.sum(dim=-1, keepdim=True) * v_pred.shape[1]).clamp(min=1.0)
    return ((sq_err * mask).sum(dim=(1, 2), keepdim=True) / valid_count).mean()


# ============================================================================
# 第二部分：三本体联合流匹配训练消融实验（全套规范 vs 漏加掩码 vs 全局混算统计量）
# ============================================================================


class CrossEmbodimentFlowPolicy(nn.Module):
    def __init__(self, chunk_k: int = 8, d_max: int = D_MAX) -> None:
        super().__init__()
        self.k = chunk_k
        self.d_max = d_max
        self.emb_token = nn.Embedding(4, 16)  # 本体类型嵌入向量 e_id
        in_dim = chunk_k * d_max + 8 + 16 + 16
        self.net = nn.Sequential(
            nn.Linear(in_dim, 160),
            nn.SiLU(),
            nn.Linear(160, 160),
            nn.SiLU(),
            nn.Linear(160, chunk_k * d_max),
        )

    def forward(self, a_tau: torch.Tensor, tau: torch.Tensor, task_obs: torch.Tensor, eid: torch.Tensor) -> torch.Tensor:
        B = a_tau.shape[0]
        freqs = torch.linspace(0.5, 6.0, 8, device=a_tau.device) * math.pi
        ang = tau.unsqueeze(-1) * freqs.unsqueeze(0)
        temb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        e_vec = self.emb_token(eid)
        inp = torch.cat([a_tau.reshape(B, -1), task_obs, temb, e_vec], dim=-1)
        return self.net(inp).view(B, self.k, self.d_max)


def build_heterogeneous_datasets(n_per_emb: int = 120, k: int = 8) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    rng = np.random.default_rng(42)
    u = np.linspace(0.1, 1.0, k, dtype=np.float32)[None, :, None]
    obs_dict, raw_act_dict = {}, {}
    for eid, spec in EMBODIMENT_SPECS.items():
        dof = int(spec["dof"])
        scale = float(spec["scale"])
        task_cond = rng.uniform(-1.0, 1.0, size=(n_per_emb, 8)).astype(np.float32)
        # 由 8D 任务上下文通过固定随机正交映射生成平滑物理轨迹真值
        proj = rng.normal(0.0, 0.55, size=(8, dof)).astype(np.float32)
        goals = np.tanh(task_cond @ proj) * scale
        chunks = goals[:, None, :] * np.sin(0.5 * math.pi * u)
        obs_dict[eid] = task_cond
        raw_act_dict[eid] = chunks.astype(np.float32)
    return obs_dict, raw_act_dict


def run_ablation_pipeline(isolated_stats: bool, use_loss_mask: bool) -> dict[int, float]:
    torch.manual_seed(77)
    obs_all, act_all = build_heterogeneous_datasets(n_per_emb=160, k=8)
    obs_tr = {eid: v[:128] for eid, v in obs_all.items()}
    act_tr = {eid: v[:128] for eid, v in act_all.items()}
    obs_te = {eid: v[128:] for eid, v in obs_all.items()}
    act_te = {eid: v[128:] for eid, v in act_all.items()}

    norm = PerEmbodimentNormalizer(d_max=D_MAX, isolated=isolated_stats)
    norm.fit(act_tr)

    all_o, all_a, all_m, all_id = [], [], [], []
    for eid in EMBODIMENT_SPECS:
        pad_a, mask_a = norm.normalize_and_pad(eid, act_tr[eid])
        all_o.append(obs_tr[eid])
        all_a.append(pad_a)
        all_m.append(mask_a)
        all_id.append(np.full(len(pad_a), eid, dtype=np.int64))

    O_t = torch.from_numpy(np.concatenate(all_o, axis=0))
    A_t = torch.from_numpy(np.concatenate(all_a, axis=0))
    M_t = torch.from_numpy(np.concatenate(all_m, axis=0))
    ID_t = torch.from_numpy(np.concatenate(all_id, axis=0))

    policy = CrossEmbodimentFlowPolicy(chunk_k=8, d_max=D_MAX)
    opt = torch.optim.AdamW(policy.parameters(), lr=3.5e-3)

    for _ in range(550):
        idx = torch.randint(0, len(O_t), (128,))
        a1 = A_t[idx]
        m = M_t[idx]
        # 注意：噪声 A0 在所有 24 维上均采样自标准正态分布！
        a0 = torch.randn_like(a1)
        tau = torch.rand(128)
        at = (1.0 - tau.view(-1, 1, 1)) * a0 + tau.view(-1, 1, 1) * a1
        v_pred = policy(at, tau, O_t[idx], ID_t[idx])
        loss = masked_flow_matching_loss(v_pred, a0, a1, m, apply_mask=use_loss_mask)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # 评估各本体在自身物理量程上的相对归一化误差 NRMSE (% of full scale)！
    policy.eval()
    nrmse_pct: dict[int, float] = {}
    with torch.no_grad():
        for eid, spec in EMBODIMENT_SPECS.items():
            ot = torch.from_numpy(obs_te[eid])
            e_ids = torch.full((len(ot),), eid, dtype=torch.long)
            a_cur = torch.randn((len(ot), 8, D_MAX))
            dt = 1.0 / 8.0
            for i in range(8):
                a_cur = a_cur + dt * policy(a_cur, torch.full((len(ot),), i * dt), ot, e_ids)
            phys_pred = norm.unnormalize_valid(eid, a_cur.numpy())
            rmse = float(np.sqrt(np.mean((phys_pred - act_te[eid]) ** 2)))
            nrmse_pct[eid] = rmse / float(spec["scale"]) * 100.0
    return nrmse_pct


def main() -> None:
    print("=" * 78)
    print("Phase 10 - 06: 跨本体联合训练规范 —— 异构掩码损失与按本体隔离统计量消融实验")
    print("=" * 78)

    torch.set_num_threads(1)

    res_global_bad = run_ablation_pipeline(isolated_stats=False, use_loss_mask=True)
    res_unmasked_bad = run_ablation_pipeline(isolated_stats=True, use_loss_mask=False)
    res_proper = run_ablation_pipeline(isolated_stats=True, use_loss_mask=True)

    # 严格断言：
    # 1) 混算全局统计量会让 ±1.8cm 的 7-DoF Franka 单臂被 ±2.4rad 的双臂淹没，误差飙升 3 倍以上！
    assert res_global_bad[0] > 3.0 * res_proper[0], f"Global stats must severely hurt small-scale Franka: {res_global_bad[0]:.2f}% vs {res_proper[0]:.2f}%"
    # 2) 漏加 action_mask 会污染有效自由度（尤其是填充位最多的 7-DoF 单臂），全套规范显著优于无掩码与全局混算！
    assert res_proper[0] < res_unmasked_bad[0] and res_proper[0] < 38.0

    print("\n[1] 三套异构本体 (`7-DoF 毫米增量臂` + `14-DoF 弧度双臂` + `22-DoF 灵巧手`) 相对量程误差 NRMSE (%):")
    print(f"  {'训练配置方案':<30} | {'7-DoF Franka (±1.8cm)':>22} | {'14-DoF ALOHA (±2.4rad)':>22} | {'22-DoF Hand':>13}")
    print("  " + "-" * 94)
    for title, r in [
        ("❌ 混算全局统计量 (Global Stats)", res_global_bad),
        ("⚠️ 漏加损失掩码 (No Action Mask)", res_unmasked_bad),
        ("✅ 隔离统计量 + Masked CFM (标准)", res_proper),
    ]:
        print(f"  {title:<30} | {r[0]:20.2f}% | {r[1]:20.2f}% | {r[2]:11.2f}%")

    # 双联可视化：左图展示全局统计量下 7-DoF 动作被挤压成一条死线 vs 隔离统计量满幅展开；右图三方案各本体误差柱状图
    _, raw_demo = build_heterogeneous_datasets(n_per_emb=40, k=8)
    n_bad = PerEmbodimentNormalizer(isolated=False)
    n_bad.fit(raw_demo)
    n_good = PerEmbodimentNormalizer(isolated=True)
    n_good.fit(raw_demo)
    franka_bad_norm, _ = n_bad.normalize_and_pad(0, raw_demo[0])
    franka_good_norm, _ = n_good.normalize_and_pad(0, raw_demo[0])

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 4.9))

    axes[0].hist(franka_good_norm[:, :, 0].ravel(), bins=28, color="#27ae60", alpha=0.72, label="Isolated Stats (Spans Full [-1, +1]!)")
    axes[0].hist(franka_bad_norm[:, :, 0].ravel(), bins=10, color="#e74c3c", alpha=0.88, label="Shared Global Stats (Crushed into [-0.01, +0.01]!)")
    axes[0].set_title("7-DoF Delta-EEF Distribution After Normalization", fontsize=10.5)
    axes[0].set_xlabel("Normalized Action Value in [-1, 1]")
    axes[0].set_ylabel("Sample Count")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8.4)

    x_i = np.arange(3)
    emb_labels = ["7-DoF Franka\n(17 Padded Zeros)", "14-DoF ALOHA\n(10 Padded Zeros)", "22-DoF Hand\n(2 Padded Zeros)"]
    axes[1].bar(x_i - 0.25, [res_global_bad[k] for k in range(3)], width=0.24, color="#e74c3c", label="Global Stats (Crushes Small Scale!)")
    axes[1].bar(x_i, [res_unmasked_bad[k] for k in range(3)], width=0.24, color="#f39c12", label="Unmasked Loss (Fits Noise on Pad!)")
    axes[1].bar(x_i + 0.25, [res_proper[k] for k in range(3)], width=0.24, color="#27ae60", label="Isolated Stats + Masked CFM (Proper)")
    axes[1].set_xticks(x_i, emb_labels, fontsize=8.8)
    axes[1].set_title("Cross-Embodiment Co-Training Normalized RMSE (%)", fontsize=10.5)
    axes[1].set_ylabel("Normalized RMSE (% of Embodiment Scale)")
    axes[1].grid(True, axis="y", ls="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    print("\n[2] 保存跨本体隔离统计量与掩码流匹配消融图:")
    save_fig(fig, phase=10, filename="06_cross_embodiment_masked_training.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 在推理阶段将 `D_max = 24` 的预测动作块下发给 7-DoF Franka 机械臂前，后 17 个填充维度应该怎么处理？")
    print("A1: 直接按目标机器人的自由度配置做切片截断 `pred_chunk[:, :7]` 丢弃后 17 维，再查 `embodiment_id = 0` 的专属统计表做反归一化！")
    print("\nQ2: 当引入一台全新的 6-DoF 机械臂（不在预训练 `emb_token` ID 列表里）做微调时，该如何初始化它的输入投影或统计量？")
    print("A2: 1) 用新机械臂采集的 50 条演示单独计算其专属 `q01 / q99` 统计字典；")
    print("    2) 将其有效关节排进前 6 个槽位 (`mask = [1]*6 + [0]*18`)，并将新本体嵌入初始化为预训练单臂嵌入的均值！")


if __name__ == "__main__":
    main()
