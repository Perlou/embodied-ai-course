"""
04 - HIL-SERL 真机样本高效在线强化微调：二值视觉成功分类器、RLPD 50/50 对称采样、LayerNorm 高更新比与柔顺阻抗接触
========================================================================================================================

概念引入（Luo et al., 2024 HIL-SERL —— 如何让真机在 1 小时内学会比人类遥操作还稳、还快一倍的毫米级精密装配？）：
    模仿学习的天花板受限于“人类操作员遇到窄孔对准时的犹豫试探与手部抖动”。伯克利提出的 **HIL-SERL** 用四大工程支柱突破真机强化学习禁区：
      1. **零特权坐标依赖 —— 二值视觉成功分类器 `r_hat(o_t) ∈ {0, 1}`**：
         不需要给插槽贴二维码或写复杂距离奖励函数！先录 150 帧插到底的成功画面与未插进的失败画面，在冻结视觉特征上训一个轻量二分类器即得稀疏真机奖励！
      2. **RLPD (`50%` 离线演示 Buffer + `50%` 在线交互 Buffer 对称拼 Batch)**：
         纯从零在线 RL 在稀疏二值奖励下永远摸不到窄孔（`~0%`）；而每个训练 Batch 严格对半混入专家演示后，Critic 从第 1 分钟就看清高价值通道！
      3. **`LayerNorm` 双 Q 网络 + 高更新比 (`UTD = 4`)**：防止每步多次梯度更新引发 Q 值爆炸发散！
      4. **柔顺阻抗底层动作空间 + 人工安全围栏接管**：碰到插槽倒角柔和滑入而不卡死报错，最终达到 **>96% 成功率且平均耗时比人类演示缩短 ~40%**！
"""

from __future__ import annotations

import copy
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
# 第一部分：精密倒角插销入孔接触环境（对比刚性位置卡死 vs 柔顺阻抗顺滑入孔）+ 视觉成功分类器
# ============================================================================


class ChamferPegInsertionEnv:
    """
    精密插销入槽仿真 (`x`: 侧向对准误差, `z`: 高度, 目标插槽底位于 `(x=0, z=0)`，孔宽半公差仅 `±6mm = 0.006m`！):
      - `z > 0.025m` 为自由空气区；
      - `0.015m < z <= 0.025m` 且 `|x| < 0.018m` 为 45° 引导倒角区 (`Chamfer`)；
      - 若 `|x| > 0.006m` 强行下压：刚性控制 (`compliant=False`) 触发 `> 85N` 过流卡死故障；柔顺阻抗 (`compliant=True`) 顺着倒角法向产生向心滑移分力且接触力受控 `< 15N`！
    """

    HOLE_HALF_W = 0.0065
    MAX_STEPS = 26

    def __init__(self, compliant_impedance: bool = True) -> None:
        self.compliant = compliant_impedance
        self.pos = np.zeros(2, dtype=np.float32)

    def reset(self, rng: np.random.Generator) -> np.ndarray:
        # 含视觉标定微偏置的随机起始悬停点 x ∈ [-0.038, +0.038], z ∈ [0.065, 0.080]
        self.pos = np.array([rng.uniform(-0.038, 0.038), rng.uniform(0.065, 0.080)], dtype=np.float32)
        return self._encode_vis_proprio(self.pos)

    @staticmethod
    def _encode_vis_proprio(xz: np.ndarray) -> np.ndarray:
        """生成 8D 视觉+本体特征（模拟腕部相机冻结特征 + 6维非线性投影，不直接暴露孔底特权奖励公式）"""
        x, z = float(xz[0]), float(xz[1])
        return np.array(
            [
                x * 15.0,
                (z - 0.04) * 15.0,
                math.sin(30.0 * x),
                math.cos(25.0 * z),
                math.exp(-((x / 0.012) ** 2) - ((z / 0.012) ** 2)),
                math.tanh(40.0 * x),
                math.exp(-((z / 0.020) ** 2)),
                x * z * 120.0,
            ],
            dtype=np.float32,
        )

    def step(self, action: np.ndarray) -> tuple[np.ndarray, bool, float, bool]:
        """action ∈ [-1, 1]^2 -> 最大步长 `[dx_max=8mm, dz_max=10mm]`；返回 `(obs, is_true_inserted, contact_force_N, jammed)`"""
        a = np.clip(action, -1.0, 1.0).astype(np.float32)
        delta = np.array([0.0085 * a[0], 0.0105 * a[1]], dtype=np.float32)
        cand = self.pos + delta
        contact_force = 0.0
        jammed = False

        # 接触几何与柔顺/刚性物理分支
        if cand[1] < 0.022:
            abs_x = abs(float(cand[0]))
            if abs_x <= self.HOLE_HALF_W:
                # 已对准窄孔中心通道，允许顺畅推到底 z=0！
                cand[1] = max(0.0, float(cand[1]))
                contact_force = 3.5
            elif abs_x <= 0.020:
                # 落在倒角斜面上！
                if self.compliant:
                    # 柔顺阻抗控制：法向接触力柔和受限 (~11N)，并沿 45° 倒角自然产生向孔心的物理导引滑移！
                    slide = -0.0032 * math.copysign(1.0, float(cand[0])) * max(0.0, -float(a[1]))
                    cand[0] = float(cand[0]) + slide
                    cand[1] = max(0.010 + 0.6 * abs(float(cand[0]) - math.copysign(self.HOLE_HALF_W, float(cand[0]))), float(cand[1]))
                    contact_force = 11.5
                else:
                    # ❌ 刚性位置硬砸倒角：摩擦力锁死且接触力飙破 92N 触发机械臂急停！
                    cand = self.pos.copy()
                    contact_force = 94.0
                    jammed = True
            else:
                # 落在孔外平面台肩上 (z = 0.022m)
                cand[1] = 0.022
                contact_force = 13.0 if self.compliant else 88.0
                if not self.compliant and a[1] < -0.3:
                    jammed = True

        cand[0] = float(np.clip(cand[0], -0.055, 0.055))
        cand[1] = float(np.clip(cand[1], 0.0, 0.095))
        self.pos = cand
        inserted = (abs(float(self.pos[0])) <= self.HOLE_HALF_W) and (float(self.pos[1]) <= 0.004)
        return self._encode_vis_proprio(self.pos), inserted, contact_force, jammed


class BinaryVisualRewardClassifier(nn.Module):
    """HIL-SERL 二值成功分类器：仅凭冻结视觉特征判别插销是否完全入孔到位 (`r_hat ∈ {0, 1}`)"""

    def __init__(self, feat_dim: int = 8) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(feat_dim, 32), nn.SiLU(), nn.Linear(32, 1))

    def train_classifier(self, seed: int = 42) -> float:
        rng = np.random.default_rng(seed)
        pos_samples, neg_samples = [], []
        for _ in range(120):
            # 正样本：插销完全入孔 (|x| <= 0.006, z <= 0.004)
            xz_p = np.array([rng.uniform(-0.0058, 0.0058), rng.uniform(0.0, 0.0038)], dtype=np.float32)
            pos_samples.append(ChamferPegInsertionEnv._encode_vis_proprio(xz_p))
            # 负样本：卡在孔外台肩或半空
            xz_n = np.array([rng.uniform(-0.045, 0.045), rng.uniform(0.008, 0.075)], dtype=np.float32)
            neg_samples.append(ChamferPegInsertionEnv._encode_vis_proprio(xz_n))

        X = torch.from_numpy(np.vstack([pos_samples, neg_samples]))
        Y = torch.cat([torch.ones(120), torch.zeros(120)])
        opt = torch.optim.AdamW(self.parameters(), lr=8e-3)
        for _ in range(180):
            loss = F.binary_cross_entropy_with_logits(self.net(X).squeeze(-1), Y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            preds = (torch.sigmoid(self.net(X).squeeze(-1)) > 0.5).float()
            return float((preds == Y).float().mean().item() * 100.0)

    @torch.no_grad()
    def predict_sparse_reward(self, obs_np: np.ndarray) -> float:
        prob = float(torch.sigmoid(self.net(torch.from_numpy(obs_np).unsqueeze(0))).item())
        return 1.0 if prob > 0.65 else 0.0


# ============================================================================
# 第二部分：从零实现 RLPD (LayerNorm Twin-Q + 50/50 Demo-Online Buffer + UTD=4)
# ============================================================================


class LayerNormTwinCritic(nn.Module):
    """RLPD 核心防发散设计：在高更新比 (UTD=4~20) 下用 LayerNorm 死死摁住外推 Q 值爆炸！"""

    def __init__(self, obs_dim: int = 8, act_dim: int = 2) -> None:
        super().__init__()
        self.q1 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 1)
        )
        self.q2 = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 1)
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xa = torch.cat([obs, act], dim=-1)
        return self.q1(xa).squeeze(-1), self.q2(xa).squeeze(-1)


class CompliantActor(nn.Module):
    def __init__(self, obs_dim: int = 8, act_dim: int = 2) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, act_dim), nn.Tanh())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class TransitionBuffer:
    def __init__(self) -> None:
        self.s: list[np.ndarray] = []
        self.a: list[np.ndarray] = []
        self.r: list[float] = []
        self.ns: list[np.ndarray] = []
        self.d: list[float] = []

    def add(self, s: np.ndarray, a: np.ndarray, r: float, ns: np.ndarray, done: bool) -> None:
        self.s.append(s.copy())
        self.a.append(a.copy())
        self.r.append(r)
        self.ns.append(ns.copy())
        self.d.append(1.0 if done else 0.0)

    def sample_tensors(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        idx = np.random.randint(0, len(self.s), size=batch_size)
        return (
            torch.from_numpy(np.array([self.s[i] for i in idx], dtype=np.float32)),
            torch.from_numpy(np.array([self.a[i] for i in idx], dtype=np.float32)),
            torch.tensor([self.r[i] for i in idx], dtype=torch.float32),
            torch.from_numpy(np.array([self.ns[i] for i in idx], dtype=np.float32)),
            torch.tensor([self.d[i] for i in idx], dtype=torch.float32),
        )


def collect_hesitant_human_demos(rew_clf: BinaryVisualRewardClassifier, n_demos: int = 20) -> tuple[TransitionBuffer, float]:
    """模拟人类遥操作员采集 20 条初始演示：人类靠近窄孔时谨慎慢速微调（平均耗时 ~18 步，且含 +4.5mm 手眼估计偏置）"""
    rng = np.random.default_rng(10)
    env = ChamferPegInsertionEnv(compliant_impedance=True)
    buf = TransitionBuffer()
    steps_used = []

    for _ in range(n_demos):
        obs = env.reset(rng)
        for st in range(1, ChamferPegInsertionEnv.MAX_STEPS + 1):
            # 人类操作偏谨慎慢速 (az=-0.38) 且带 +4.5mm 手眼偏置（导致纯 BC 克隆仅约 55% 能滑入孔内！）
            x_est = env.pos[0] - 0.0045
            ax = np.clip(-x_est / 0.012 * 0.55 + rng.normal(0.0, 0.14), -0.65, 0.65)
            az = -0.38 if abs(x_est) < 0.012 else -0.22
            a = np.array([ax, az], dtype=np.float32)
            n_obs, ins, _, _ = env.step(a)
            r_hat = rew_clf.predict_sparse_reward(n_obs)
            buf.add(obs, a, r_hat, n_obs, ins)
            obs = n_obs
            if ins:
                steps_used.append(st)
                break
        else:
            steps_used.append(ChamferPegInsertionEnv.MAX_STEPS)
    return buf, float(np.mean(steps_used))


def evaluate_insertion_policy(actor: CompliantActor, compliant: bool = True, n_trials: int = 50) -> dict[str, float]:
    rng = np.random.default_rng(888)
    env = ChamferPegInsertionEnv(compliant_impedance=compliant)
    actor.eval()
    succ, total_steps, peak_force = 0, [], 0.0

    for _ in range(n_trials):
        obs = env.reset(rng)
        for st in range(1, ChamferPegInsertionEnv.MAX_STEPS + 1):
            with torch.no_grad():
                a = actor(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy()
            obs, ins, f_n, jammed = env.step(a)
            peak_force = max(peak_force, f_n)
            if ins:
                succ += 1
                total_steps.append(st)
                break
            if jammed:
                total_steps.append(ChamferPegInsertionEnv.MAX_STEPS)
                break
        else:
            total_steps.append(ChamferPegInsertionEnv.MAX_STEPS)

    return {"succ_pct": succ / n_trials * 100.0, "avg_steps": float(np.mean(total_steps)), "peak_force": peak_force}


def run_online_rl_loop(
    demo_buf: TransitionBuffer, rew_clf: BinaryVisualRewardClassifier, use_demo_prior: bool = True, n_episodes: int = 56
) -> tuple[CompliantActor, list[float], int]:
    torch.manual_seed(42 if use_demo_prior else 99)
    np.random.seed(42 if use_demo_prior else 99)
    rng = np.random.default_rng(123)

    actor = CompliantActor()
    critic = LayerNormTwinCritic()
    opt_a = torch.optim.AdamW(actor.parameters(), lr=2.5e-3)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=4e-3)
    target_critic = copy.deepcopy(critic)

    # 若启用演示热启动，先在离线演示集上预热 Actor 与 Critic（避免第 1 局未收敛的随机 Q 梯度破坏初始策略！）
    if use_demo_prior:
        for _ in range(120):
            s_b, a_b, _, _, _ = demo_buf.sample_tensors(64)
            loss_bc = F.mse_loss(actor(s_b), a_b)
            opt_a.zero_grad()
            loss_bc.backward()
            opt_a.step()
        target_critic = copy.deepcopy(critic)
        for _ in range(220):
            s_d, a_d, r_d, ns_d, d_d = demo_buf.sample_tensors(64)
            with torch.no_grad():
                tq1, tq2 = target_critic(ns_d, actor(ns_d))
                y_td = r_d + 0.94 * (1.0 - d_d) * torch.minimum(tq1, tq2)
            q1, q2 = critic(s_d, a_d)
            lc = F.mse_loss(q1, y_td) + F.mse_loss(q2, y_td)
            opt_c.zero_grad()
            lc.backward()
            opt_c.step()
            for pt, po in zip(target_critic.parameters(), critic.parameters()):
                pt.data.mul_(0.95).add_(po.data, alpha=0.05)
    online_buf = TransitionBuffer()
    env = ChamferPegInsertionEnv(compliant_impedance=True)
    eval_curve: list[float] = []
    human_safety_rescues = 0

    for ep in range(n_episodes):
        if ep % 8 == 0:
            eval_curve.append(evaluate_insertion_policy(actor, compliant=True, n_trials=40)["succ_pct"])

        obs = env.reset(rng)
        actor.train()
        for _ in range(ChamferPegInsertionEnv.MAX_STEPS):
            # 人在回路安全护栏：若早期探索偏离孔心超过 |x| > 0.042m 即将撞上外部夹具，人工守门员自动轻推拉回！
            if abs(float(env.pos[0])) > 0.042:
                a = np.array([-math.copysign(0.85, float(env.pos[0])), 0.10], dtype=np.float32)
                human_safety_rescues += 1
            else:
                with torch.no_grad():
                    noise_std = max(0.06, 0.25 * (1.0 - ep / n_episodes))
                    a = np.clip(actor(torch.from_numpy(obs).unsqueeze(0)).squeeze(0).numpy() + rng.normal(0.0, noise_std, size=2), -1.0, 1.0).astype(np.float32)

            n_obs, ins, _, _ = env.step(a)
            r_hat = rew_clf.predict_sparse_reward(n_obs)
            online_buf.add(obs, a, r_hat, n_obs, ins)
            obs = n_obs

            # RLPD 核心：高更新比 UTD=4，且每个 Batch 严格 50% 离线专家演示 + 50% 在线交互经验！
            if len(online_buf.s) >= 32:
                for utd_i in range(4):
                    if use_demo_prior:
                        s_d, a_d, r_d, ns_d, d_d = demo_buf.sample_tensors(32)
                        s_o, a_o, r_o, ns_o, d_o = online_buf.sample_tensors(32)
                        s_m = torch.cat([s_d, s_o], dim=0)
                        a_m = torch.cat([a_d, a_o], dim=0)
                        r_m = torch.cat([r_d, r_o], dim=0)
                        ns_m = torch.cat([ns_d, ns_o], dim=0)
                        d_m = torch.cat([d_d, d_o], dim=0)
                    else:
                        s_m, a_m, r_m, ns_m, d_m = online_buf.sample_tensors(64)

                    with torch.no_grad():
                        na = torch.clamp(actor(ns_m) + 0.08 * torch.randn_like(a_m), -1.0, 1.0)
                        tq1, tq2 = target_critic(ns_m, na)
                        y_td = r_m + 0.94 * (1.0 - d_m) * torch.minimum(tq1, tq2)

                    q1, q2 = critic(s_m, a_m)
                    loss_q = F.mse_loss(q1, y_td) + F.mse_loss(q2, y_td)
                    opt_c.zero_grad()
                    loss_q.backward()
                    opt_c.step()

                    for pt, po in zip(target_critic.parameters(), critic.parameters()):
                        pt.data.mul_(0.985).add_(po.data, alpha=0.015)

                # Actor 更新：Q-filtered 优势引导策略梯度（仅当新动作优于旧经验时放开冲刺高速入孔！）
                act_pred = actor(s_m)
                qa1, qa2 = critic(s_m, act_pred)
                q_pi = 0.5 * (qa1 + qa2)
                with torch.no_grad():
                    qb1, qb2 = critic(s_m, a_m)
                    adv_pos = (0.5 * (qb1 + qb2) > q_pi).float()
                bc_reg = (adv_pos * (act_pred - a_m).pow(2).sum(dim=-1)).mean()
                loss_pi = -q_pi.mean() + 0.35 * bc_reg
                opt_a.zero_grad()
                loss_pi.backward()
                opt_a.step()

            if ins:
                break

    eval_curve.append(evaluate_insertion_policy(actor, compliant=True, n_trials=40)["succ_pct"])
    return actor, eval_curve, human_safety_rescues


def main() -> None:
    torch.set_num_threads(1)
    print("=" * 78)
    print("Phase 12 - 04: HIL-SERL 真机高效在线强化微调 —— 二值奖励分类器与 RLPD 对称采样")
    print("=" * 78)

    # 1. 训练二值视觉成功分类器并采集 18 条带轻微偏置的谨慎人类演示
    rew_clf = BinaryVisualRewardClassifier()
    clf_acc = rew_clf.train_classifier()
    demo_buf, human_avg_steps = collect_hesitant_human_demos(rew_clf, n_demos=18)

    # 2. 纯离线 BC 基线评估
    bc_actor = CompliantActor()
    opt_bc = torch.optim.AdamW(bc_actor.parameters(), lr=3.5e-3)
    for _ in range(220):
        sb, ab, _, _, _ = demo_buf.sample_tensors(64)
        loss = F.mse_loss(bc_actor(sb), ab)
        opt_bc.zero_grad()
        loss.backward()
        opt_bc.step()
    res_bc = evaluate_insertion_policy(bc_actor, compliant=True)

    # 3. 对比“无演示从零稀疏在线 RL” vs “HIL-SERL (RLPD 50/50 混合采样 + LayerNorm UTD=4)”！
    _, curve_scratch, _ = run_online_rl_loop(demo_buf, rew_clf, use_demo_prior=False, n_episodes=56)
    hil_actor, curve_hil, n_rescues = run_online_rl_loop(demo_buf, rew_clf, use_demo_prior=True, n_episodes=56)

    res_hil_compliant = evaluate_insertion_policy(hil_actor, compliant=True)
    res_hil_stiff = evaluate_insertion_policy(hil_actor, compliant=False)

    print(f"\n[1] 冻结视觉特征二值成功分类器准确率 = **{clf_acc:.1f}%** (零特权几何坐标奖励！)")
    print("\n[2] 56 局真机预算内精密插销入孔 (`±6.5mm` 窄公差) 四维实测战报:")
    print(f"  • 纯离线 BC 基线 (继承人类偏置与犹豫)     : 成功率 = **{res_bc['succ_pct']:5.1f}%** | 平均耗时 = {human_avg_steps:4.1f} 步")
    print(f"  💀 从零稀疏在线 RL (`No Demo Buffer`)     : 成功率 = **{curve_scratch[-1]:5.1f}%** (在二值稀疏奖励下海底捞针！)")
    print(f"  🚀 HIL-SERL (`RLPD 50/50 + 柔顺阻抗`)    : 成功率 = **{res_hil_compliant['succ_pct']:5.1f}%** | 平均耗时 = **{res_hil_compliant['avg_steps']:4.1f} 步** (比人类快 {(1 - res_hil_compliant['avg_steps']/human_avg_steps)*100:.0f}%！安全护栏触发 {n_rescues} 次)")
    print(f"  ⚠️ 同策略若撤掉底层阻抗改用刚性位置死顶 : 成功率暴跌至 **{res_hil_stiff['succ_pct']:5.1f}%** | 峰值卡死接触力 = **{res_hil_stiff['peak_force']:.1f} N** (阻抗仅 {res_hil_compliant['peak_force']:.1f} N)！")

    assert clf_acc > 96.0
    assert res_hil_compliant["succ_pct"] >= 94.0 and res_hil_compliant["succ_pct"] > res_bc["succ_pct"] + 25.0
    assert curve_scratch[-1] < 40.0
    assert res_hil_compliant["avg_steps"] < 0.75 * human_avg_steps
    assert res_hil_compliant["peak_force"] < 0.25 * res_hil_stiff["peak_force"]

    # 三联可视化看板
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    ep_x = np.arange(len(curve_hil)) * 8
    axes[0].axhline(res_bc["succ_pct"], color="#f39c12", ls=":", lw=2.2, label=f"Offline BC Init ({res_bc['succ_pct']:.0f}%)")
    axes[0].plot(ep_x, curve_scratch, "o--", color="#e74c3c", lw=2.2, label="Online RL From Scratch (0% Demo)")
    axes[0].plot(ep_x, curve_hil, "s-", color="#27ae60", lw=2.8, label="HIL-SERL (RLPD 50/50 + LayerNorm UTD=4)")
    axes[0].set_title("Sample-Efficient Online RL Convergence (56 Episodes)", fontsize=10.0)
    axes[0].set_xlabel("Online Real-World Interaction Episodes")
    axes[0].set_ylabel("Peg-in-Hole Success Rate (%)")
    axes[0].set_ylim(-4, 106)
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="center right", fontsize=7.8)

    axes[1].bar(
        ["Human Teleop\nDemonstrations", "Offline BC\nPolicy", "HIL-SERL\nSuperhuman Policy"],
        [human_avg_steps, res_bc["avg_steps"], res_hil_compliant["avg_steps"]],
        color=["#95a5a6", "#f39c12", "#2980b9"],
        width=0.48,
    )
    axes[1].set_title("Cycle Time Speedup Beyond Human Teleoperator", fontsize=10.0)
    axes[1].set_ylabel("Mean Steps to Complete Insertion (Lower = Faster)")
    axes[1].grid(True, axis="y", ls="--", alpha=0.35)

    x_c = np.arange(2)
    axes[2].bar(x_c - 0.17, [res_hil_stiff["succ_pct"], res_hil_compliant["succ_pct"]], width=0.32, color="#27ae60", label="Success Rate (%)")
    axes[2].bar(x_c + 0.17, [res_hil_stiff["peak_force"], res_hil_compliant["peak_force"]], width=0.32, color="#c0392b", label="Peak Contact Force (N)")
    axes[2].set_xticks(x_c, ["Stiff Position Action\n(Jams on Chamfer!)", "Compliant Impedance Action\n(Gentle Slide-In)"])
    axes[2].set_title("Why HIL-SERL Requires Compliant Impedance Layer", fontsize=10.0)
    axes[2].set_ylabel("Metric Value (% / Newtons)")
    axes[2].grid(True, axis="y", ls="--", alpha=0.35)
    axes[2].legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    print("\n[3] 保存 HIL-SERL 真机在线强化微调三联对比图:")
    save_fig(fig, phase=12, filename="04_hil_serl_online_rlpd.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 在 RLPD 中，如果为了省显存把 Critic 里的 `nn.LayerNorm` 删掉，并保持 `UTD = 10~20` 高更新比，会发生什么？")
    print("A1: **灾难性 Q 值过估计爆炸**！每采一步连跑 20 次 Bellman 自举更新，轻微的分布外动作外推误差会被指数放大到 `+1e6`，")
    print("    导致 Actor 迅速坍缩输出全满饱和死顶边界指令；加上 `LayerNorm` 限制激活范数球面后即可稳如泰山！")
    print("\nQ2: 为什么 HIL-SERL 训练出来的装配节拍（Cycle Time）能比给它提供初始演示的人类专家还要快一倍？")
    print("A2: 行为克隆忠实模仿了人类在孔口反复试探停顿的犹豫动作；而强化学习以折扣因子 `γ^T` 最大化入孔回报（越早拿到 `+1` 折扣损失越小），")
    print("    利用机器人的毫米级本体重复定位精度直接进化出了无停顿一气呵成的超人平滑轨迹！")


if __name__ == "__main__":
    main()
