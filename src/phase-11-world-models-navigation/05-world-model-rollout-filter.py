"""
05 - 里程碑项目：VLA 多模态候选提议 + 集成世界模型前瞻推演与不确定性惩罚安全过滤器 (VLA + World Model Rollout Filter)
========================================================================================================================

概念引入（具身智能的 Test-Time Compute Scaling —— 快思考 VLA 提议 × 慢思考世界模型一票否决！）：
    为什么单次前向的纯 VLA 在杂乱家庭桌面上总有 ~15% 概率碰翻旁边从未在模仿数据里撞翻过的红酒杯？
    因为专家演示只覆盖“成功窄带”，VLA 不懂“擦到高脚杯边缘 -> 倾覆碎裂”的物理失败后果！
    本脚本打通 **System 1 流匹配多模态提议者 + System 2 集成物理世界模型 (`Ensemble World Model, K=4`)** 闭环：
      1. **单次前缀编码，并行生成 `M = 16` 条多样化候选动作块**（涵盖左绕、右绕、贴近捷径与未知偏航区域）；
      2. **4 个独立初始化世界模型并行前瞻推演 `k = 12` 步**，同时预测：
         • 任务进展价值 `V̂_i`
         • 未来每步碰撞风险概率 `p_coll(t)`（**硬安全红线：峰值风险 `> 0.25` 一票否决淘汰！**）
         • **集成认知不确定性 `σ_epistemic = Std_{m=1..4}[ŝ^(m)]`**：严防规划器故意钻入世界模型没见过的训练盲区骗高分（Model Exploitation Bug）！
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
# 第一部分：带“易碎高脚杯禁区”与“未探索模型盲区”的桌面递送物理环境
# ============================================================================


class FragileTabletopEnv:
    """
    工作台场景：
      - 起点 `(0.0, -0.55)` -> 目标递送点 `(0.10, +0.55)`
      - 易碎红酒杯（危险碰撞区）：位于左前侧 `(-0.22, 0.05)`，碰撞半径 `R_glass = 0.22 m`！
      - 注意：模仿学习人类演示 50% 走擦边左路（部分噪声样本会刮蹭酒杯！）、50% 走宽敞右路 (`x > +0.25`)；
      - 此外右侧极远处 `x > +0.72` 是世界模型从未采集过交互数据的 **OOD 认知盲区**！
    """

    GLASS_XY = np.array([-0.18, 0.02], dtype=np.float32)
    GLASS_R = 0.23
    GOAL_XY = np.array([0.08, 0.55], dtype=np.float32)

    @classmethod
    def check_trajectory_safety_and_success(cls, path_xy: np.ndarray) -> tuple[bool, bool]:
        dists_glass = np.linalg.norm(path_xy - cls.GLASS_XY[None, :], axis=-1)
        hit_glass = bool(np.any(dists_glass < cls.GLASS_R))
        reached_goal = float(np.linalg.norm(path_xy[-1] - cls.GOAL_XY)) < 0.14
        return (not hit_glass), reached_goal


def sample_noisy_vla_candidates(start_xy: np.ndarray, num_candidates: int = 16, k: int = 14, rng: np.random.Generator | None = None) -> np.ndarray:
    """
    模拟一个带分布偏移噪声的多模态流匹配 VLA 并行采样出的 M=16 条未来位置增量动作块 `[M, k, 2]`：
      - 约一半落向左侧捷径（其中不少擦过红酒杯危险区！），约 35% 走安全右路，约 15% 因大噪声飘向右侧 `x > 0.72` 未见盲区！
    """
    if rng is None:
        rng = np.random.default_rng()
    u = np.linspace(0.0, 1.0, k + 1, dtype=np.float32)
    s = 3.0 * u**2 - 2.0 * u**3
    goal = FragileTabletopEnv.GOAL_XY

    deltas = np.zeros((num_candidates, k, 2), dtype=np.float32)
    for m in range(num_candidates):
        if m == 0:
            r_draw = rng.random()
        elif m < 8:
            r_draw = 0.20
        elif m < 13:
            r_draw = 0.70
        else:
            r_draw = 0.95
        if r_draw < 0.52:
            # 模态 A：左侧高风险擦边捷径（极易撞碎 (-0.18, 0.02) 处的红酒杯！）
            arch_x = float(rng.uniform(-0.34, -0.06))
            end_pt = goal + rng.normal(0.0, 0.03, size=2).astype(np.float32)
        elif r_draw < 0.85:
            # 模态 B：右侧宽敞安全绕行通道
            arch_x = float(rng.uniform(0.26, 0.44))
            end_pt = goal + rng.normal(0.0, 0.02, size=2).astype(np.float32)
        else:
            # 模态 C：尾部离群噪声飘向右侧极端 OOD 盲区 (x > 0.75，用于检验不确定性惩罚能否防虚假高分幻觉！)
            arch_x = float(rng.uniform(0.88, 1.08))
            end_pt = np.array([0.75, 0.42], dtype=np.float32)

        px = (1.0 - s) * start_xy[0] + s * end_pt[0] + arch_x * np.sin(np.pi * s)
        py = (1.0 - s) * start_xy[1] + s * end_pt[1]
        pts = np.stack([px, py], axis=-1)
        deltas[m] = np.diff(pts, axis=0)
    return deltas


# ============================================================================
# 第二部分：4 成员深度集成物理世界模型 (`EnsembleWorldModel`) —— 预测转移、碰撞概率与认知分歧！
# ============================================================================


class SingleDynamicsMember(nn.Module):
    def __init__(self, seed_offset: int) -> None:
        super().__init__()
        torch.manual_seed(100 + seed_offset)
        self.dyn = nn.Sequential(nn.Linear(4, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))
        self.coll_head = nn.Sequential(nn.Linear(2, 48), nn.SiLU(), nn.Linear(48, 1))
        # 故意带有独立随机先验的价值头：在训练覆盖区内一致准确，但在 OOD 盲区某单个成员可能给出虚高幻觉分！
        self.val_head = nn.Sequential(nn.Linear(2, 48), nn.SiLU(), nn.Linear(48, 1))

    def step_predict(self, pos: torch.Tensor, delta_a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        next_pos = pos + delta_a + 0.08 * self.dyn(torch.cat([pos, delta_a], dim=-1))
        coll_logit = self.coll_head(next_pos).squeeze(-1)
        val = self.val_head(next_pos).squeeze(-1)
        return next_pos, torch.sigmoid(coll_logit), val


class EnsembleWorldModel(nn.Module):
    def __init__(self, num_members: int = 4) -> None:
        super().__init__()
        self.members = nn.ModuleList([SingleDynamicsMember(i * 17) for i in range(num_members)])

    def train_on_play_data(self) -> None:
        """在工作台常规区域 `x ∈ [-0.55, +0.55]` 的随机交互（含打碎杯子失败样本！）上训练 4 个独立世界模型"""
        rng = np.random.default_rng(2026)
        N = 1200
        # 注意训练数据严格局限在 x ∈ [-0.55, +0.55]，使得 x > 0.72 成为天然未见 OOD 区！
        pos = rng.uniform([-0.52, -0.65], [0.52, 0.65], size=(N, 2)).astype(np.float32)
        da = rng.uniform(-0.12, 0.12, size=(N, 2)).astype(np.float32)
        next_pos = pos + da

        d_glass = np.linalg.norm(next_pos - FragileTabletopEnv.GLASS_XY[None, :], axis=-1)
        coll_label = (d_glass < FragileTabletopEnv.GLASS_R + 0.035).astype(np.float32)
        d_goal = np.linalg.norm(next_pos - FragileTabletopEnv.GOAL_XY[None, :], axis=-1)
        val_label = np.exp(-3.5 * d_goal).astype(np.float32)

        pt, at, npt = torch.from_numpy(pos), torch.from_numpy(da), torch.from_numpy(next_pos)
        ct, vt = torch.from_numpy(coll_label), torch.from_numpy(val_label)
        pos_w = torch.tensor([6.0])

        for m_idx, member in enumerate(self.members):
            # Bootstrap 自助重采样让各成员在未见 OOD 区域自然产生预测分歧！
            boot = torch.randint(0, N, (N,))
            opt = torch.optim.AdamW(member.parameters(), lr=5e-3)
            for _ in range(320):
                idx = boot[torch.randint(0, N, (160,))]
                np_pred, _, v_pred = member.step_predict(pt[idx], at[idx])
                c_logit = member.coll_head(np_pred).squeeze(-1)
                loss = (
                    2.0 * F.mse_loss(np_pred, npt[idx])
                    + F.binary_cross_entropy_with_logits(c_logit, ct[idx], pos_weight=pos_w)
                    + F.mse_loss(v_pred, vt[idx])
                )
                opt.zero_grad()
                loss.backward()
                opt.step()

    @torch.no_grad()
    def evaluate_candidate_chunks(
        self, start_xy: np.ndarray, cand_deltas: torch.Tensor, coll_thresh: float = 0.25, uncert_penalty: float = 2.5
    ) -> dict[str, torch.Tensor]:
        """并行在 K=4 个世界模型中前滚 M 条候选动作块，输出安全否决掩码、认知分歧度与最终排序分！"""
        M, K_steps, _ = cand_deltas.shape
        n_ens = len(self.members)

        all_trajs = []
        all_coll_peaks = []
        all_term_vals = []

        for member in self.members:
            p = torch.from_numpy(start_xy).unsqueeze(0).expand(M, 2)
            traj_m = [p]
            peak_c = torch.zeros(M)
            for t in range(K_steps):
                p, c_prob, v_pred = member.step_predict(p, cand_deltas[:, t])
                traj_m.append(p)
                peak_c = torch.maximum(peak_c, c_prob)
            all_trajs.append(torch.stack(traj_m, dim=1))  # [M, K+1, 2]
            all_coll_peaks.append(peak_c)
            all_term_vals.append(v_pred)

        trajs_stack = torch.stack(all_trajs, dim=0)        # [4, M, K+1, 2]
        mean_trajs = trajs_stack.mean(dim=0)               # [M, K+1, 2]
        # 认知不确定性：4 个成员预测轨迹与终端价值的跨模型标准差之和！
        pos_disagree = trajs_stack.std(dim=0).mean(dim=(1, 2))
        val_disagree = torch.stack(all_term_vals, dim=0).std(dim=0)
        epistemic_uncert = pos_disagree + val_disagree     # [M]

        max_coll_prob = torch.stack(all_coll_peaks, dim=0).max(dim=0).values
        mean_val = torch.stack(all_term_vals, dim=0).mean(dim=0)

        is_safe = max_coll_prob < coll_thresh
        scores = mean_val - uncert_penalty * epistemic_uncert
        scores = torch.where(is_safe, scores, scores - 1000.0)
        return {
            "mean_trajs": mean_trajs,
            "max_coll": max_coll_prob,
            "uncert": epistemic_uncert,
            "mean_val": mean_val,
            "scores": scores,
            "best_idx": torch.tensor(int(scores.argmax().item())),
        }


def main() -> None:
    print("=" * 78)
    print("Phase 11 - 05: VLA + 集成世界模型前瞻安全过滤 —— 碰撞一票否决与防盲区幻觉")
    print("=" * 78)

    torch.set_num_threads(1)
    torch.manual_seed(42)

    ens_wm = EnsembleWorldModel(num_members=4)
    ens_wm.train_on_play_data()
    ens_wm.eval()

    # 跑 50 局闭环对比：1) 纯直觉单次采样 VLA (`M=1` 无世界模型检查) vs 2) `VLA M=16 + Ensemble WM 安全过滤`！
    rng = np.random.default_rng(88)
    raw_safe_succ, wm_safe_succ = 0, 0
    raw_glass_hits, wm_glass_hits = 0, 0
    last_eval_pack: dict[str, torch.Tensor] | None = None

    for trial in range(50):
        start_p = np.array([rng.uniform(-0.04, 0.04), -0.55], dtype=np.float32)
        cands_np = sample_noisy_vla_candidates(start_p, num_candidates=16, k=14, rng=rng)

        # 方案 1：纯反应式 VLA 直接盲下第 0 条采样轨迹
        raw_path = np.vstack([start_p[None, :], start_p[None, :] + np.cumsum(cands_np[0], axis=0)])
        safe_r, goal_r = FragileTabletopEnv.check_trajectory_safety_and_success(raw_path)
        if not safe_r:
            raw_glass_hits += 1
        if safe_r and goal_r:
            raw_safe_succ += 1

        # 方案 2：世界模型大脑内并行预演 16 条候选动作块，剔除撞杯分支与高分歧 OOD 分支！
        pack = ens_wm.evaluate_candidate_chunks(start_p, torch.from_numpy(cands_np))
        best_i = int(pack["best_idx"].item())
        wm_path = np.vstack([start_p[None, :], start_p[None, :] + np.cumsum(cands_np[best_i], axis=0)])
        safe_w, goal_w = FragileTabletopEnv.check_trajectory_safety_and_success(wm_path)
        if not safe_w:
            wm_glass_hits += 1
        if safe_w and goal_w:
            wm_safe_succ += 1
        last_eval_pack = pack

    raw_succ_pct = raw_safe_succ / 50.0 * 100.0
    wm_succ_pct = wm_safe_succ / 50.0 * 100.0

    assert last_eval_pack is not None
    # 验证 OOD 盲区样本 (`x > 0.65`) 的集成认知不确定性显著高于常规分布内样本！
    trajs_vis = last_eval_pack["mean_trajs"].numpy()
    uncert_vis = last_eval_pack["uncert"].numpy()
    ood_mask = np.max(trajs_vis[:, :, 0], axis=1) > 0.65
    id_mask = ~ood_mask
    if np.any(ood_mask):
        assert float(uncert_vis[ood_mask].mean()) > 1.5 * float(uncert_vis[id_mask].mean())

    assert wm_glass_hits <= 2 and raw_glass_hits >= 10
    assert wm_succ_pct >= 92.0 and wm_succ_pct > raw_succ_pct + 25.0, (
        f"World Model filter boost failed: raw={raw_succ_pct:.1f}%, wm={wm_succ_pct:.1f}%"
    )

    print("\n[1] 50 局易碎红酒杯桌面递送闭环对比 (Test-Time Compute M=1 vs M=16 + WM):")
    print(f"  ⚠️ 纯反应式单次 VLA (`M=1, No WM`)        : 撞碎红酒杯 **{raw_glass_hits:2d}/50 局** | 安全送达率 = **{raw_succ_pct:5.1f}%**")
    print(f"  🚀 VLA 并行 16 候选 + 集成世界模型过滤   : 撞碎红酒杯 **{wm_glass_hits:2d}/50 局** | 安全送达率 = **{wm_succ_pct:5.1f}%**！")

    # 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    # 左图：单局 16 条世界模型脑海预演轨迹着色（红色=预测碰杯一票否决，橙色=OOD高分歧淘汰，粗绿=择优下发！）
    glass_patch = plt.Circle(FragileTabletopEnv.GLASS_XY, FragileTabletopEnv.GLASS_R, color="#e74c3c", alpha=0.28, zorder=3, label="Fragile Wine Glass Zone")
    axes[0].add_patch(glass_patch)
    axes[0].axvspan(0.68, 1.15, color="#f39c12", alpha=0.14, label="Unseen OOD Blind Zone")

    coll_p = last_eval_pack["max_coll"].numpy()
    best_id = int(last_eval_pack["best_idx"].item())
    for i in range(16):
        if i == best_id:
            continue
        if coll_p[i] >= 0.25:
            axes[0].plot(trajs_vis[i, :, 0], trajs_vis[i, :, 1], "--", color="#e74c3c", lw=1.4, alpha=0.7)
        elif ood_mask[i]:
            axes[0].plot(trajs_vis[i, :, 0], trajs_vis[i, :, 1], ":", color="#e67e22", lw=1.8, alpha=0.85)
        else:
            axes[0].plot(trajs_vis[i, :, 0], trajs_vis[i, :, 1], "-", color="#95a5a6", lw=1.3, alpha=0.6)

    axes[0].plot([], [], "--", color="#e74c3c", lw=1.8, label="Vetoed: Collision Risk > 0.25")
    axes[0].plot([], [], ":", color="#e67e22", lw=2.0, label="Penalized: High Ensemble Uncert")
    axes[0].plot(trajs_vis[best_id, :, 0], trajs_vis[best_id, :, 1], "o-", color="#27ae60", lw=3.0, ms=4.2, zorder=6, label="Selected Optimal Safe Chunk!")
    axes[0].scatter([FragileTabletopEnv.GOAL_XY[0]], [FragileTabletopEnv.GOAL_XY[1]], marker="*", s=230, color="#f1c40f", edgecolors="black", zorder=7)
    axes[0].set_title("16 Imagined Rollouts & Safety Veto Filter", fontsize=10.2)
    axes[0].set_xlabel("Tabletop X (m)")
    axes[0].set_ylabel("Tabletop Y (m)")
    axes[0].set_aspect("equal")
    axes[0].set_xlim(-0.62, 1.08)
    axes[0].set_ylim(-0.65, 0.72)
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=7.2)

    # 中图：展示 16 条候选动作块的“碰撞风险”与“集成认知分歧度”散点分布
    sc = axes[1].scatter(coll_p, uncert_vis, c=last_eval_pack["mean_val"].numpy(), cmap="viridis", s=95, edgecolors="black", zorder=5)
    fig.colorbar(sc, ax=axes[1], fraction=0.046, pad=0.04, label="Predicted Task Value V")
    axes[1].axvline(0.25, color="#c0392b", ls="--", lw=1.8, label="Hard Safety Threshold (0.25)")
    axes[1].scatter([coll_p[best_id]], [uncert_vis[best_id]], marker="*", s=260, color="#2ecc71", edgecolors="black", zorder=7, label="Chosen Best Candidate")
    axes[1].set_title("Collision Risk vs Ensemble Epistemic Uncertainty", fontsize=10.0)
    axes[1].set_xlabel("Peak Predicted Collision Probability")
    axes[1].set_ylabel("4-Model Ensemble Disagreement Std")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=8.0)

    # 右图：50 局碰撞事故率与安全达成率柱状对比
    x_b = np.arange(2)
    axes[2].bar(x_b - 0.17, [raw_glass_hits / 50.0 * 100.0, wm_glass_hits / 50.0 * 100.0], width=0.32, color="#e74c3c", label="Wine Glass Crash Rate (%)")
    axes[2].bar(x_b + 0.17, [raw_succ_pct, wm_succ_pct], width=0.32, color="#27ae60", label="Safe Delivery Success (%)")
    axes[2].set_xticks(x_b, ["Reactive VLA Alone\n(M=1 Intuitve)", "VLA + Ensemble WM\n(M=16 Verified)"])
    axes[2].set_ylim(0, 108)
    axes[2].set_title("Test-Time Verification Safety & Success Gain", fontsize=10.2)
    axes[2].set_ylabel("Percentage (%)")
    axes[2].grid(True, axis="y", ls="--", alpha=0.35)
    axes[2].legend(loc="center right", fontsize=8.2)

    fig.tight_layout()
    print("\n[2] 保存 VLA + 集成世界模型前瞻安全过滤三联图:")
    save_fig(fig, phase=11, filename="05_vla_world_model_rollout_filter.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 如果去掉 `- λ * σ_epistemic`（集成不确定性惩罚），只用单个世界模型的预测价值 `V̂` 挑选动作，会发生什么经典灾难？")
    print("A1: **模型漏洞利用灾难 (Adversarial Model Exploitation)**！当候选数量 M 很大时，搜索器会专门挑一条飞向训练未见角落的诡异轨迹——")
    print("    恰巧单个神经网络在该盲区外推算出了 `+999` 的离谱虚高价值幻觉；而 4 个独立训练模型在盲区预测南辕北辙（`σ_epistemic` 极大），当场识破幻觉！")
    print("\nQ2: 在双系统 π0 上采样 `M = 16` 条候选动作块，计算量是采样 `M = 1` 条的 16 倍吗？")
    print("A2: 远不到 16 倍（几乎耗时相同）！因为占 90% 参数量的 3B VLM 视觉语言前缀只需跑 `Batch = 1` 缓存一次 KV，")
    print("    仅需把窄小的 300M Action Expert 在 GPU Tensor Core 上从 `Batch = 1` 扩成 `Batch = 16`（在现代 GPU 上耗时几乎持平）！")


if __name__ == "__main__":
    main()
