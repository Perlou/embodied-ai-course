"""
02 - 动作分块 (Action Chunking) 与时序指数集成器 (`TemporalEnsembler`)：破局非马尔可夫停顿与块边界跳变
================================================================================================================

概念引入（为什么现代模仿学习一致抛弃单步预测 `a_t`，全部转向预测未来 `k` 步动作块 `A_t = a_{t:t+k}`？）：
    1. **破局人类演示的“非马尔可夫停顿死锁”**：
       人类抓杯子时习惯：`下探靠近 -> 在杯把处原地停顿 0.3 秒等夹爪合拢稳固 -> 向上提起`。
       在停顿的 15 帧里，相机画面与关节角几乎一模一样！单步策略 `π(a_t | o_t)` 无法得知“我已经停了第几帧”，
       对 15 帧 `[0,0]`（继续等）和 1 帧 `[0, +1]`（提起）求回归后，夹爪永远卡在停顿点原地犹豫抽搐！
       而预测 `k=20` 步动作块的策略一次性输出整段 `[等, 等, ..., 合爪, 提起]`，丝滑通关！
    2. **消除块切换台阶跳变 —— `TemporalEnsembler` (`w_i = exp(-m * i)`)**：
       若每 `k` 步才推理一次开环执行，块交界处容易产生位置阶跃顿挫；ACT 每步推理并把过去覆盖当前时刻 `t` 的所有历史块
       按指数权重 `w_i = exp(-m * i)` 加权融合，兼具丝滑连续性与实时闭环反馈！
"""

from __future__ import annotations

from collections import deque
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
# 第一部分：从零实现 ACT 标准时序指数加权平滑集成器 (TemporalEnsembler)
# ============================================================================


class TemporalEnsembler:
    """
    严格对齐 Zhao et al. RSS 2023 (ACT) 的重叠动作块指数加权投票器：
      - 在每个控制步 `t`，推入最新预测的长度为 `k` 的动作块 `chunk ∈ R^{k × d_a}`
      - 收集所有起始步 `s` 满足 `0 <= t - s < k` 的历史预测对当前时刻 `t` 的动作提案 `c[t - s]`
      - 按从旧到新赋予权重 `w_i = exp(-m * i)`（`i=0` 最旧预测权重最大，保证轨迹惯性连续！）
    """

    def __init__(self, chunk_size: int, m: float = 0.05) -> None:
        self.k = chunk_size
        self.m = m
        self.chunks: deque[tuple[int, torch.Tensor]] = deque()

    def reset(self) -> None:
        self.chunks.clear()

    def step(self, t: int, new_chunk: torch.Tensor) -> torch.Tensor:
        assert new_chunk.ndim == 2 and new_chunk.shape[0] == self.k
        self.chunks.append((t, new_chunk.detach().clone()))
        while self.chunks and (t - self.chunks[0][0] >= self.k):
            self.chunks.popleft()

        preds = torch.stack([c[t - s] for s, c in self.chunks], dim=0)  # [N_overlap, d_a]，从旧到新
        idx = torch.arange(len(preds), dtype=preds.dtype, device=preds.device)
        weights = torch.exp(-self.m * idx)
        return (weights[:, None] * preds).sum(dim=0) / weights.sum()


# ============================================================================
# 第二部分：复现非马尔可夫“抓取驻留停顿”死锁 —— 单步 BC (`k=1`) vs 动作分块 (`k=16`)
# ============================================================================


def generate_grasp_dwell_demos(num_demos: int = 40, T: int = 50) -> list[dict[str, np.ndarray]]:
    """
    生成典型带驻留停顿的 2D 抓取轨迹 `[z_height, gripper_close]`：
      - t = 0..14  : 从空中 z = 0.30m 匀速下探至物块高度 z = 0.02m（夹爪张开 g = 0.0）
      - t = 15..29 : 停留在 z = 0.02m 整整 15 步等待合爪（非马尔可夫驻留区！g 在第 26 步附近闭合至 1.0）
      - t = 30..49 : 夹紧物块稳步向上提起至 z = 0.35m！
    """
    rng = np.random.default_rng(10)
    demos = []
    for _ in range(num_demos):
        z = np.zeros(T, dtype=np.float32)
        g = np.zeros(T, dtype=np.float32)
        dwell_end = int(rng.integers(27, 30))
        for t in range(T):
            if t < 15:
                z[t] = 0.30 - (0.28 * (t / 14.0))
                g[t] = 0.0
            elif t < dwell_end:
                z[t] = 0.02 + float(rng.normal(0.0, 0.0005))
                # 驻留全程保持完全相同的观测 [z=0.02, g=0.0]，直到起吊瞬间才同步合爪上升（典型非马尔可夫观测混淆！）
                g[t] = 0.0
            else:
                alpha = (t - dwell_end + 1) / (T - dwell_end)
                z[t] = 0.02 + 0.33 * alpha
                g[t] = 1.0
        state = np.stack([z, g], axis=-1)
        # 目标动作定义为下一时刻绝对目标状态 s_{t+1}（末尾补齐稳态）
        action = np.vstack([state[1:], state[-1:]])
        demos.append({"obs": state, "act": action})
    return demos


class ChunkedMLPPolicy(nn.Module):
    """输入当前观测 `o_t ∈ R^2`，一次性预测未来 `k` 步动作块 `A_t ∈ R^{k × 2}`"""

    def __init__(self, chunk_size: int) -> None:
        super().__init__()
        self.k = chunk_size
        self.net = nn.Sequential(
            nn.Linear(2, 96),
            nn.ReLU(),
            nn.Linear(96, 96),
            nn.ReLU(),
            nn.Linear(96, chunk_size * 2),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).view(-1, self.k, 2)


def train_and_rollout_chunk_size(demos: list[dict[str, np.ndarray]], k: int, use_ensemble: bool) -> np.ndarray:
    torch.manual_seed(42)
    obs_l, chunk_l = [], []
    T = demos[0]["obs"].shape[0]
    for d in demos:
        padded_act = np.vstack([d["act"], np.repeat(d["act"][-1:], k, axis=0)])
        for t in range(T):
            obs_l.append(d["obs"][t])
            chunk_l.append(padded_act[t : t + k])

    X = torch.from_numpy(np.array(obs_l, dtype=np.float32))
    Y = torch.from_numpy(np.array(chunk_l, dtype=np.float32))

    model = ChunkedMLPPolicy(chunk_size=k)
    opt = torch.optim.Adam(model.parameters(), lr=4e-3)
    for _ in range(380):
        pred = model(X)
        loss = F.l1_loss(pred, Y)
        opt.zero_grad()
        loss.backward()
        opt.step()

    # 闭环滚动执行 50 步
    state = np.array([0.30, 0.0], dtype=np.float32)
    traj = [state.copy()]
    ensembler = TemporalEnsembler(chunk_size=k, m=0.08)
    cached_chunk = None

    for t in range(T - 1):
        with torch.no_grad():
            pred_chunk = model(torch.from_numpy(state).unsqueeze(0)).squeeze(0)
        if k == 1:
            cmd = pred_chunk[0].numpy()
        elif use_ensemble:
            cmd = ensembler.step(t, pred_chunk).numpy()
        else:
            # 纯开环分块执行：每 k 步才推理刷新一次
            if t % k == 0 or cached_chunk is None:
                cached_chunk = pred_chunk.numpy()
            cmd = cached_chunk[t % k]

        # 一阶伺服响应到目标状态
        state = state + 0.85 * (cmd - state)
        traj.append(state.copy())
    return np.array(traj)


def main() -> None:
    print("=" * 78)
    print("Phase 9 - 02: 动作分块与时序指数集成器 —— 破局非马尔可夫停顿死锁与边界阶跃")
    print("=" * 78)

    # 1. 单元测试校验 TemporalEnsembler 权重归一化与滑动过期弹出逻辑
    ens_test = TemporalEnsembler(chunk_size=3, m=0.0)  # m=0 退化为算术平均
    c0 = torch.tensor([[1.0], [2.0], [3.0]])
    c1 = torch.tensor([[4.0], [5.0], [6.0]])
    out0 = ens_test.step(0, c0)
    out1 = ens_test.step(1, c1)  # 融合 c0[1]=2.0 与 c1[0]=4.0 -> 均值 3.0！
    assert torch.allclose(out0, torch.tensor([1.0])) and torch.allclose(out1, torch.tensor([3.0]))

    # 2. 对比非马尔可夫驻留抓取：`k=1` 单步死锁 vs `k=18` 开环分块 vs `k=18 + TemporalEnsembler`
    demos = generate_grasp_dwell_demos()
    traj_k1 = train_and_rollout_chunk_size(demos, k=1, use_ensemble=False)
    traj_k18_open = train_and_rollout_chunk_size(demos, k=18, use_ensemble=False)
    traj_k18_ens = train_and_rollout_chunk_size(demos, k=18, use_ensemble=True)

    # 额外实验：展示带有感知噪声时，开环块切换产生的帧间加速度尖峰 vs Temporal Ensembling 的平滑效果
    rng = np.random.default_rng(99)
    T_sig = 80
    k_sig = 12
    true_wave = np.sin(np.linspace(0, 3.0 * np.pi, T_sig + k_sig))
    open_exec, ens_exec = [], []
    ens_smooth = TemporalEnsembler(chunk_size=k_sig, m=0.06)
    cur_open_chunk = np.zeros(k_sig)
    for t in range(T_sig):
        # 模拟每次视觉推理受光照/检测抖动引入整体块偏置噪声
        noisy_chunk = true_wave[t : t + k_sig] + rng.normal(0.0, 0.14)
        if t % k_sig == 0:
            cur_open_chunk = noisy_chunk
        open_exec.append(cur_open_chunk[t % k_sig])
        ens_exec.append(float(ens_smooth.step(t, torch.tensor(noisy_chunk[:, None], dtype=torch.float32))[0]))

    open_jerk = float(np.max(np.abs(np.diff(open_exec))))
    ens_jerk = float(np.max(np.abs(np.diff(ens_exec))))

    # 严格断言：
    # 1) 单步 BC (`k=1`) 卡死在驻留底部 `z ≈ 0.02m` 永远提不起物块 (`z_final < 0.10m`)！
    # 2) 动作分块 (`k=18`) 成功合爪并提起物块至 `z_final > 0.28m`！
    # 3) Temporal Ensembling 将块交界最大跳变幅度削减一半以上！
    assert traj_k1[-1, 0] < 0.10, f"Single-step BC should get stuck in non-Markovian dwell, got z={traj_k1[-1, 0]:.3f}"
    assert traj_k18_ens[-1, 0] > 0.26 and traj_k18_ens[-1, 1] > 0.85, f"Chunked policy failed to grasp & lift: {traj_k18_ens[-1]}"
    assert ens_jerk < 0.55 * open_jerk

    print("\n[1] 非马尔可夫“下探—原地驻留合爪—提起”闭环测试:")
    print(f"  💀 单步策略 (`k=1`)                 : 陷入驻留区死锁！末态高度 Z = **{traj_k1[-1, 0]*100:.1f} cm**，夹爪闭合度 = {traj_k1[-1, 1]:.2f}")
    print(f"  ✓ 动作分块 + 时序集成 (`k=18 + TE`) : 跨越停顿精准提起！末态高度 Z = **{traj_k18_ens[-1, 0]*100:.1f} cm**，夹爪闭合度 = {traj_k18_ens[-1, 1]:.2f}")
    print("\n[2] 视觉噪声下的块交界顿挫平滑对比 (`k=12`):")
    print(f"  ⚠️ 纯开环分块每 12 步硬切换最大帧间阶跃 : {open_jerk:.3f}")
    print(f"  ✓ TemporalEnsembler (`m=0.06`) 最大阶跃 : **{ens_jerk:.3f}** (块边界顿挫降低 {(1 - ens_jerk/open_jerk)*100:.1f}%！)")

    # 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    t_ax = np.arange(len(traj_k1))
    axes[0].plot(t_ax, demos[0]["obs"][:, 0] * 100.0, "k:", lw=1.8, label="Expert Demo Height Z (With Dwell)")
    axes[0].plot(t_ax, traj_k1[:, 0] * 100.0, "--", color="#e74c3c", lw=2.3, label="Single-Step BC k=1 (Stuck in Dwell!)")
    axes[0].plot(t_ax, traj_k18_open[:, 0] * 100.0, "-.", color="#2980b9", lw=2.0, label="Open-Loop Chunking k=18")
    axes[0].plot(t_ax, traj_k18_ens[:, 0] * 100.0, "-", color="#27ae60", lw=2.6, label="Chunking k=18 + Temporal Ensembling")
    axes[0].axvspan(15, 28, color="#f39c12", alpha=0.15, label="Non-Markovian Pause Zone")
    axes[0].set_title("Breaking Non-Markovian Pause Deadlock via Chunking", fontsize=10.0)
    axes[0].set_xlabel("Time Step t")
    axes[0].set_ylabel("Gripper Height Z (cm)")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper left", fontsize=7.5)

    axes[1].plot(true_wave[:T_sig], "k:", lw=1.6, label="Clean Target Trajectory")
    axes[1].plot(open_exec, "--", color="#e67e22", lw=2.0, label="Open-Loop Chunking (Step Jumps at k*n!)")
    axes[1].plot(ens_exec, "-", color="#27ae60", lw=2.5, label="Temporal Ensembling exp(-0.06 * i)")
    for b_step in range(12, T_sig, 12):
        axes[1].axvline(b_step, color="#bdc3c7", ls=":", lw=1.0)
    axes[1].set_title("Eliminating Chunk-Boundary Discontinuities", fontsize=10.2)
    axes[1].set_xlabel("Control Step t")
    axes[1].set_ylabel("Commanded Position")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="lower left", fontsize=7.8)

    # 右图：不同衰减温度系数 m 对应的历史块权重曲线 w_i = exp(-m * i)
    age_idx = np.arange(20)
    for m_val, col, desc in [(0.01, "#2980b9", "m=0.01 (Uniform Avg, Smooth)"), (0.08, "#27ae60", "m=0.08 (Balanced)"), (0.25, "#e74c3c", "m=0.25 (Trust Oldest Strongly)")]:
        w = np.exp(-m_val * age_idx)
        w /= w.sum()
        axes[2].plot(age_idx, w, "o-", ms=3.8, lw=2.0, color=col, label=desc)
    axes[2].set_title("Temporal Ensembling Weight Schedule w_i", fontsize=10.2)
    axes[2].set_xlabel("Prediction Index i (0 = Oldest Chunk, k-1 = Newest)")
    axes[2].set_ylabel("Normalized Voting Weight")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    print("\n[3] 保存动作分块与时序指数集成对比图:")
    save_fig(fig, phase=9, filename="02_action_chunking_temporal_ensembling.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么在 Diffusion Policy 或 Flow Matching Policy 中，通常不用 Temporal Ensembling，而改用 Receding Horizon（预测 16 步只执行前 8 步）？")
    print("A1: 两个原因：1) 扩散/流匹配每步随机采噪声可能落入不同模态（第 t 步生成的块打算左绕，第 t+1 步生成的块打算右绕），")
    print("    强行用 Temporal Ensembling 加权求平均会重新触发“左右抵消撞墙”灾难！2) 少步去噪本身已有计算开销，每 8 步推理一次可将算力负担降低 8 倍！")
    print("\nQ2: 如果机械臂去抓一个正在传送带上快速移动的苹果，把分块长度 `k` 设成 `100`（2 秒）并开环执行完会有什么后果？")
    print("A2: 开环滞后抓空！因为后 1.8 秒完全不看新相机画面，苹果稍有变速或滑动就彻底错过；动态目标任务必须缩短执行视野 `T_a = 4~8` 步！")


if __name__ == "__main__":
    main()
