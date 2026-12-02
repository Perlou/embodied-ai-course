"""
03 - 人在回路交互接管数据飞轮 (HG-DAgger)：OOD 边界精准修补、200ms 交叉淡出平滑交接与加权回流微调
====================================================================================================

概念引入（Kelly et al., ICRA 2019 —— 当策略成功率卡在 ~55% 瓶颈时，为什么再录 50 条普通演示远不如接管 15 次？）：
    真实部署中最常见的长尾失败是**协变量偏移滚雪球**：风吹或摩擦微扰把夹爪推离中心线 `3cm` 进入训练演示盲区 `s_ood`，
    策略在 `s_ood` 乱猜动作直接撞上卡具边缘！
      • ❌ **傻瓜式盲目补采全量演示 (`Naive Full Demos`)**：人类从起点完美操作到终点，95% 的步数仍然走在早已学会的中心坦途上，
        偏航边缘 `s_ood` 依旧空空如也——白费 10 倍人力，成功率原地踏步！
      • ✅ **HG-DAgger 人在回路守门接管飞轮 (`Human-Gated DAgger`)**：
        1. 让当前策略 `π_k` 自己跑，人类手握主臂在旁守候；
        2. 仅当策略即将漂出安全包络进入 `s_ood` 时，人类按下接管键花 **6~8 步** 把它拉回正轨随即松手交还策略；
        3. **平滑交接铁律 (`Cross-Fade Handover`)**：人工松手切回策略时施加 `4` 步 (`200ms`) 线性交叉淡入淡出，根除切换瞬间的加速度猛抖；
        4. 将人工接管纠偏片段赋予 **`3:1` 高优先级采样权重** 与原数据集联合微调——仅用 **1/7 的人工总步数** 即可把成功率拉升至 `>95%`！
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
# 第一部分：带侧向扰动与精密漏斗卡槽边界的桌面插装环境 + 人类专家守门员模型
# ============================================================================


class NarrowFunnelInsertionEnv:
    """
    2D 精密对准插槽环境 (`dt = 0.05s`, 20Hz 高层控制, 共 `T = 40` 步):
      - 起点 `(0.0, y0 ≈ 0.0)` 沿 `+X` 推进至 `x = 1.0m` 处的窄卡槽 `(1.0, 0.0)`（允许终点公差 `|y| < 0.032m`）
      - 沿途 `x ∈ [0.20, 0.45]` 存在随机风阻/接触打滑侧向扰动，且上下两侧 `|y| > 0.16m` 为夹具硬护墙（触碰即任务失败！）
    """

    DT = 0.05
    HORIZON = 40
    WALL_Y = 0.16
    SLOT_TOL = 0.032

    @classmethod
    def reference_y(cls, x: float) -> float:
        return 0.05 * math.sin(2.0 * math.pi * x)

    @classmethod
    def human_expert_action(cls, x: float, y: float) -> np.ndarray:
        """人类遥操作员：知晓参考轨迹，且在偏离时能果断施加向心纠偏速度 `[vx, vy]`"""
        y_ref = cls.reference_y(x)
        dy_dx = 0.05 * 2.0 * math.pi * math.cos(2.0 * math.pi * x)
        vx = 0.50
        vy = np.clip(vx * dy_dx + 3.6 * (y_ref - y), -0.65, 0.65)
        return np.array([vx, vy], dtype=np.float32)

    @classmethod
    def step_env(cls, pos: np.ndarray, act: np.ndarray, disturbance_vy: float = 0.0) -> np.ndarray:
        a = np.clip(act, -0.75, 0.75).astype(np.float32)
        a[0] = max(-0.1, float(a[0]))
        nxt = (pos + cls.DT * (a + np.array([0.0, disturbance_vy], dtype=np.float32))).astype(np.float32)
        nxt[0] = min(1.02, float(nxt[0]))
        return nxt


def collect_clean_full_demos(n_demos: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """普通离线演示采集：人类在无风扰理想条件下从头录到尾（轨迹高度集中在参考线 ±4mm 极窄流形内！）"""
    rng = np.random.default_rng(seed)
    obs_l, act_l = [], []
    for _ in range(n_demos):
        p = np.array([0.0, float(rng.normal(0.0, 0.004))], dtype=np.float32)
        for _ in range(NarrowFunnelInsertionEnv.HORIZON):
            a = NarrowFunnelInsertionEnv.human_expert_action(float(p[0]), float(p[1]))
            a_noisy = a + rng.normal(0.0, 0.015, size=2).astype(np.float32)
            obs_l.append(p.copy())
            act_l.append(a_noisy)
            p = NarrowFunnelInsertionEnv.step_env(p, a_noisy, disturbance_vy=0.0)
    return np.array(obs_l, dtype=np.float32), np.array(act_l, dtype=np.float32)


class PolicyMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 2))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def train_weighted_policy(
    base_obs: np.ndarray,
    base_act: np.ndarray,
    int_obs: np.ndarray | None = None,
    int_act: np.ndarray | None = None,
    intervention_weight: float = 3.0,
    seed: int = 42,
) -> PolicyMLP:
    torch.manual_seed(seed)
    model = PolicyMLP()
    opt = torch.optim.AdamW(model.parameters(), lr=4.5e-3, weight_decay=1e-4)

    if int_obs is not None and len(int_obs) > 0:
        X = torch.from_numpy(np.vstack([base_obs, int_obs]))
        Y = torch.from_numpy(np.vstack([base_act, int_act]))  # type: ignore[arg-type]
        w = np.concatenate([np.ones(len(base_obs), dtype=np.float32), np.full(len(int_obs), intervention_weight, dtype=np.float32)])
        wt = torch.from_numpy(w / w.mean())
    else:
        X = torch.from_numpy(base_obs)
        Y = torch.from_numpy(base_act)
        wt = torch.ones(len(base_obs), dtype=torch.float32)

    for _ in range(320):
        pred = model(X)
        per_sample = (pred - Y).pow(2).sum(dim=-1)
        loss = (wt * per_sample).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def evaluate_closed_loop(model: PolicyMLP, n_eval: int = 60, seed: int = 777) -> tuple[float, list[np.ndarray]]:
    rng = np.random.default_rng(seed)
    model.eval()
    succ = 0
    sample_paths: list[np.ndarray] = []

    for ep in range(n_eval):
        p = np.array([0.0, float(rng.normal(0.0, 0.010))], dtype=np.float32)
        # 随机遭遇真实环境中等偏航扰动（部分局扰动较小，约半数局遭遇显著侧风推入 OOD 区！）
        wind_mag = float(rng.choice([-0.42, -0.32, 0.0, 0.32, 0.42]))
        crashed = False
        traj = [p.copy()]

        for k in range(NarrowFunnelInsertionEnv.HORIZON):
            with torch.no_grad():
                a = model(torch.from_numpy(p).unsqueeze(0)).squeeze(0).numpy()
            dist_vy = wind_mag if (7 <= k <= 14) else 0.0
            p = NarrowFunnelInsertionEnv.step_env(p, a, disturbance_vy=dist_vy)
            traj.append(p.copy())
            if abs(float(p[1])) > NarrowFunnelInsertionEnv.WALL_Y:
                crashed = True
                break

        sample_paths.append(np.array(traj))
        if (not crashed) and float(p[0]) > 0.92 and abs(float(p[1])) < NarrowFunnelInsertionEnv.SLOT_TOL:
            succ += 1

    return succ / n_eval * 100.0, sample_paths


def run_hg_dagger_collection_round(
    policy: PolicyMLP, n_rollouts: int = 12, use_crossfade: bool = True, seed: int = 100
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    执行一轮人在回路守门交互：
      - 当偏离参考轨道超过 `|y - y_ref| > 0.032 m` 时，人类操作员按键接管；
      - 纠偏回到 `|y - y_ref| < 0.012 m` 后人类松手交还策略，并对比 `200ms (4步)` Cross-Fade 柔和交接 vs 生硬瞬切！
    """
    rng = np.random.default_rng(seed)
    policy.eval()
    int_obs, int_act = [], []
    jerk_profile: list[float] = []

    for ep in range(n_rollouts):
        p = np.array([0.0, float(rng.normal(0.0, 0.01))], dtype=np.float32)
        wind_mag = float(rng.choice([-0.44, 0.44]))
        human_active = False
        fade_steps_left = 0
        prev_cmd = np.array([0.50, 0.0], dtype=np.float32)

        for k in range(NarrowFunnelInsertionEnv.HORIZON):
            err_ref = abs(float(p[1]) - NarrowFunnelInsertionEnv.reference_y(float(p[0])))
            if (not human_active) and err_ref > 0.032:
                human_active = True
            elif human_active and err_ref < 0.010:
                human_active = False
                fade_steps_left = 4 if use_crossfade else 0

            with torch.no_grad():
                a_pi = policy(torch.from_numpy(p).unsqueeze(0)).squeeze(0).numpy()
            a_hum = NarrowFunnelInsertionEnv.human_expert_action(float(p[0]), float(p[1]))

            if human_active:
                # 仅记录人工接管期间的高含金量 OOD 恢复样本！
                int_obs.append(p.copy())
                int_act.append(a_hum.copy())
                a_exec = a_hum
            elif fade_steps_left > 0:
                # 200ms 线性交叉淡出 (Cross-Fade)：消除松开接管键瞬间的速度阶跃顿挫！
                beta = fade_steps_left / 4.0
                a_exec = beta * a_hum + (1.0 - beta) * a_pi
                fade_steps_left -= 1
            else:
                a_exec = a_pi

            if ep == 0:
                jerk_profile.append(float(np.linalg.norm(a_exec - prev_cmd) / NarrowFunnelInsertionEnv.DT))
            prev_cmd = a_exec.copy()
            dist_vy = wind_mag if (7 <= k <= 14) else 0.0
            p = NarrowFunnelInsertionEnv.step_env(p, a_exec, disturbance_vy=dist_vy)

    return np.array(int_obs, dtype=np.float32), np.array(int_act, dtype=np.float32), np.array(jerk_profile)


def main() -> None:
    torch.set_num_threads(1)
    print("=" * 78)
    print("Phase 12 - 03: HG-DAgger 人在回路交互接管飞轮 —— OOD 修补与平滑交接过渡")
    print("=" * 78)

    # 1. 初始基础策略 π0（30 条全量干净演示 = 1,200 步人工遥操作）
    base_obs, base_act = collect_clean_full_demos(n_demos=30, seed=1)
    pi_0 = train_weighted_policy(base_obs, base_act, seed=10)
    succ_0, paths_0 = evaluate_closed_loop(pi_0)

    # 2. 傻瓜对照路线：再辛苦录制 +35 条完整演示（新增 1,400 步人工成本，总计 2,600 步！）
    extra_obs, extra_act = collect_clean_full_demos(n_demos=35, seed=2)
    pi_naive_more = train_weighted_policy(np.vstack([base_obs, extra_obs]), np.vstack([base_act, extra_act]), seed=11)
    succ_naive, _ = evaluate_closed_loop(pi_naive_more)

    # 3. HG-DAgger 飞轮迭代 2 轮（每轮仅跑 12 局，人类仅在出界边缘短促接管几步，总新增人工步数 < 220 步！）
    int_o1, int_a1, jerk_smooth = run_hg_dagger_collection_round(pi_0, n_rollouts=12, use_crossfade=True, seed=101)
    _, _, jerk_abrupt = run_hg_dagger_collection_round(pi_0, n_rollouts=12, use_crossfade=False, seed=101)
    pi_dag1 = train_weighted_policy(base_obs, base_act, int_o1, int_a1, intervention_weight=3.0, seed=12)
    succ_dag1, _ = evaluate_closed_loop(pi_dag1)

    int_o2, int_a2, _ = run_hg_dagger_collection_round(pi_dag1, n_rollouts=12, use_crossfade=True, seed=102)
    all_int_o = np.vstack([int_o1, int_o2]) if len(int_o2) > 0 else int_o1
    all_int_a = np.vstack([int_a1, int_a2]) if len(int_a2) > 0 else int_a1
    pi_dag2 = train_weighted_policy(base_obs, base_act, all_int_o, all_int_a, intervention_weight=3.0, seed=13)
    succ_dag2, paths_dag2 = evaluate_closed_loop(pi_dag2)

    human_steps_naive_added = len(extra_obs)
    human_steps_dagger_added = len(all_int_o)
    peak_accel_abrupt = float(np.max(jerk_abrupt))
    peak_accel_smooth = float(np.max(jerk_smooth))

    print("\n[1] 为什么到了 ~50% 瓶颈期千万别再盲目重头录普通演示？（人工数采 ROI 实测）:")
    print(f"  • 初始基础策略 π0 (1,200 步离线演示)            : 抗扰动插槽成功率 = **{succ_0:5.1f}%**")
    print(f"  💀 盲目补录 +35 条完整演示 (+{human_steps_naive_added} 步人工劳动)  : 抗扰动插槽成功率 = **{succ_naive:5.1f}%** (OOD 盲区毫无改善！)")
    print(f"  🚀 HG-DAgger 迭代 2 轮 (**仅 +{human_steps_dagger_added} 步精准接管！**) : 第 1 轮 **{succ_dag1:5.1f}%** -> 第 2 轮 **{succ_dag2:5.1f}%** (省力 {human_steps_naive_added / max(1, human_steps_dagger_added):.1f} 倍！)")

    print("\n[2] 接管松手交接瞬态加速度冲击对比 (`CONCEPT.md` 坑 #5 验证):")
    print(f"  ⚠️ 0ms 生硬松键瞬切峰值加速度 = **{peak_accel_abrupt:5.2f} m/s²**  vs  ✓ 200ms Cross-Fade 柔和交接 = **{peak_accel_smooth:5.2f} m/s²**")

    assert succ_naive < 55.0 and succ_dag2 >= 93.0, f"HG-DAgger boost check failed: naive={succ_naive}, dag2={succ_dag2}"
    assert human_steps_dagger_added < 0.25 * human_steps_naive_added, "HG-DAgger should require far fewer human steps!"
    assert peak_accel_smooth < 0.78 * peak_accel_abrupt

    # 三合一飞轮看板可视化
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    # 左图：对比新增人工标注步数 vs 成功率跃迁曲线
    axes[0].plot([0, human_steps_naive_added], [succ_0, succ_naive], "o--", color="#e74c3c", lw=2.3, ms=7, label="Naive Full Demos (+1400 Human Steps)")
    axes[0].plot(
        [0, len(int_o1), human_steps_dagger_added],
        [succ_0, succ_dag1, succ_dag2],
        "s-",
        color="#27ae60",
        lw=2.8,
        ms=7,
        label=f"HG-DAgger Flywheel (+{human_steps_dagger_added} Targeted Steps!)",
    )
    axes[0].set_title("Human Labeling Efficiency: HG-DAgger vs Full Demos", fontsize=10.0)
    axes[0].set_xlabel("Additional Human Teleop Steps Collected")
    axes[0].set_ylabel("Disturbed Insertion Success Rate (%)")
    axes[0].set_ylim(0, 106)
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="lower right", fontsize=8.0)

    # 中图：空间分布热力图 —— 展示原始窄带演示、人工 OOD 纠偏向量与修复后闭环轨迹！
    axes[1].scatter(base_obs[::6, 0], base_obs[::6, 1], s=10, color="#bdc3c7", alpha=0.5, label="Initial Clean Demos (Narrow Manifold)")
    axes[1].quiver(
        all_int_o[::2, 0],
        all_int_o[::2, 1],
        all_int_a[::2, 0] * 0.08,
        all_int_a[::2, 1] * 0.08,
        angles="xy",
        scale_units="xy",
        scale=1.0,
        color="#e67e22",
        width=0.005,
        label="Human Gated Recovery Vectors (OOD Boundary)",
    )
    for p0 in paths_0[:4]:
        axes[1].plot(p0[:, 0], p0[:, 1], "--", color="#e74c3c", lw=1.4, alpha=0.65)
    for pd in paths_dag2[:5]:
        axes[1].plot(pd[:, 0], pd[:, 1], "-", color="#27ae60", lw=2.0, alpha=0.85)
    axes[1].axhline(0.16, color="#2c3e50", lw=2.0)
    axes[1].axhline(-0.16, color="#2c3e50", lw=2.0, label="Fixture Collision Walls (±16cm)")
    axes[1].set_title("OOD Recovery Vector Field & Closed-Loop Rollouts", fontsize=10.0)
    axes[1].set_xlabel("Insertion Progress X (m)")
    axes[1].set_ylabel("Lateral Offset Y (m)")
    axes[1].set_ylim(-0.20, 0.20)
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="lower left", fontsize=7.2)

    # 右图：生硬松开接管键 vs 200ms Cross-Fade 平滑过渡的指令加速度对比
    t_ep = np.arange(len(jerk_abrupt)) * NarrowFunnelInsertionEnv.DT
    axes[2].plot(t_ep, jerk_abrupt, "--", color="#c0392b", lw=2.1, label=f"0ms Hard Release (Peak={peak_accel_abrupt:.1f} m/s^2)")
    axes[2].plot(t_ep, jerk_smooth, "-", color="#2980b9", lw=2.4, label=f"200ms Cross-Fade Handover (Peak={peak_accel_smooth:.1f} m/s^2)")
    axes[2].set_title("Takeover Release Handover Smoothness", fontsize=10.2)
    axes[2].set_xlabel("Episode Time (s)")
    axes[2].set_ylabel("Command Acceleration |dv/dt| (m/s^2)")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    print("\n[3] 保存 HG-DAgger 人在回路纠偏数据飞轮三联图:")
    save_fig(fig, phase=12, filename="03_hg_dagger_data_flywheel.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么在 HG-DAgger 微调时，要把占样本总数不到 15% 的人工接管片段赋予 `3:1` 过采样权重，而不直接等权混合？")
    print("A1: 原始成功演示动辄几十万帧，而珍贵的 OOD 接管片段往往只有几千帧；若等权平均，梯度会被 90% 的常规巡航帧淹没，")
    print("    过采样或加权损失能强迫网络优先把最致命的边界悬崖修补牢固！")
    print("\nQ2: 如果部署的是动作分块策略（如 ACT 或 π0，每次输出 20 步缓存队列），人工松开接管键交还控制权的瞬间必须额外做什么一步操作？")
    print("A2: **必须立即清空 (`flush/clear`) 接管前残留的旧动作块历史缓冲队列**，并以当前最新对齐图像重新触发一次完整动作块推理！")


if __name__ == "__main__":
    main()
