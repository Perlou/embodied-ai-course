"""
05 - 科学严谨的策略评测工程套件：L0–L4 五维泛化协议、Wilson 95% 置信区间、动作平滑度与结构化失败归因
====================================================================================================

概念引入（告别挑最好一条视频发朋友圈的 Cherry-Picking！工业立项验收怎么给具身模型体检？）：
    很多模型在固定机位、无干扰的桌面 (`L0`) 跑出 `90%` 成功率，一换桌布或加两个干扰玩具就雪崩到 `20%`！
    本脚本构建标准化 **`GeneralizationBenchmarkHarness`**，横跨五大递进泛化层级（每级 `N = 50` 局，共 `250` 局随机种子闭环测试）：
      • **L0 (In-Distribution)**      : 训练分布内常规光照与目标摆放
      • **L1 (Spatial & Distractors)** : 边缘角落极限坐标 + 桌面散落 4 个鲜艳干扰物
      • **L2 (Visual Domain Shift)**  : 桌布色温偏移 + 侧向阴影 + 主相机外参轻微晃动 `2cm`
      • **L3 (Novel Object Geometry)** : 换成未见过的细高杯/宽扁盒几何尺寸
      • **L4 (Dynamic Mid-Reach Shift)**: 夹爪伸到一半时**人类突然把目标杯子横挪 `10cm`**（检验高频闭环重追能力！）
    同时自动归档五大结构化死因码 (`ERR_GROUNDING / ERR_APPROACH_COLLISION / ERR_GRASP_SLIP / ERR_PLACE_MISS / ERR_TIMEOUT`)，
    直接从失败归因分布推导出下一轮研发迭代处方！
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：统计置信区间与结构化失败归因分类学定义
# ============================================================================

FAILURE_TAXONOMY = [
    "ERR_GROUNDING",           # 视觉注意力被干扰物或桌布带偏找错目标
    "ERR_APPROACH_COLLISION",  # 接近途中擦碰干扰物或桌面
    "ERR_GRASP_SLIP",          # 新尺寸几何握持偏心打滑掉落
    "ERR_PLACE_MISS",          # 放置位置超出目标垫公差
    "ERR_TIMEOUT",             # 动态扰动后开环执行无法及时重追超时
]


def wilson_ci_95(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 二项分布 95% 置信区间（在极端成功率 0% 或 98% 及中等样本 N=50 下均严格无偏不越界）"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return max(0.0, (center - half) * 100.0), min(100.0, (center + half) * 100.0)


@dataclass
class EpisodeOutcome:
    success: bool
    failure_code: str | None
    rms_jerk: float
    steps_taken: int


# ============================================================================
# 第二部分：构建 L0–L4 五维可控扰动闭环抓取放置评测环境与两代对比被测策略
# ============================================================================


class FiveAxisTabletopEvalArena:
    """支持精确注入 L0..L4 五类分布偏移因子的三维桌面抓取放置测试台"""

    LEVEL_NAMES = [
        "L0: In-Dist",
        "L1: Distractors",
        "L2: Visual Shift",
        "L3: Novel Shape",
        "L4: Dynamic Move",
    ]

    @staticmethod
    def run_episode(level_idx: int, policy_kind: str, rng: np.random.Generator) -> EpisodeOutcome:
        """
        对比两类典型工程架构：
          1) `fragile_openloop` : 单全局相机（无腕部相机、无颜色增强）+ 长开环分块 (`T_a = 16` 步不重规划)
          2) `robust_dual_vla`  : 预训练语义特征 + 腕部手眼相对局部闭环 + 高频流式滚动重规划 (`T_a = 4` 步)
        """
        is_robust = policy_kind == "robust_dual_vla"

        # 场景真值初始化
        if level_idx == 1:
            # L1: 角落极限位置 + 贴近干扰物
            ang = float(rng.uniform(0, 2 * math.pi))
            obj_xy = np.array([0.36 * math.cos(ang), 0.36 * math.sin(ang)])
            distractor_xy = obj_xy + np.array([0.075, -0.055])
        else:
            obj_xy = rng.uniform(-0.22, 0.22, size=2)
            distractor_xy = np.array([0.85, 0.85])  # 远离无干扰

        place_goal_xy = np.array([0.28, -0.25])
        grasp_tol = 0.022 if level_idx == 3 else 0.032  # L3 新细高异形杯抓取容差更苛刻！

        # 模拟视觉感知定位偏差（受 L1 干扰物注意力牵引与 L2 光照/相机 2cm 外参抖动影响）
        perc_bias = np.zeros(2)
        if level_idx == 1 and (not is_robust) and rng.random() < 0.44:
            # 脆弱单视角编码器被鲜艳干扰物吸走注意力！
            perc_bias = (distractor_xy - obj_xy) * float(rng.uniform(0.65, 1.0))
        elif level_idx == 2:
            # L2 相机外参抖动 2cm + 阴影偏移：无腕部相机的全局策略产生固定绝对误差，而腕部相机抵消外参漂移！
            perc_bias = rng.normal(0.0, 0.006 if is_robust else 0.028, size=2)
        else:
            perc_bias = rng.normal(0.0, 0.005 if is_robust else 0.011, size=2)

        ee = np.array([0.0, 0.0])
        replan_period = 4 if is_robust else 26  # 脆弱基线采用 26 步长开环动作块，半途物体移动时彻底抓空！
        planned_target = obj_xy + perc_bias

        vels = []
        grasped = False
        max_steps = 44

        for t in range(max_steps):
            # L4 动态扰动：第 8 步夹爪伸到半途时，测试员突然把杯子横推 12 cm！
            if level_idx == 4 and t == 8 and (not grasped):
                obj_xy = obj_xy + np.array([0.10, 0.075])

            if t % replan_period == 0:
                if not grasped:
                    # 腕部相机在接近物体 (<14cm) 时自动消除全局外参标定偏置！
                    local_refine = 0.20 if (is_robust and np.linalg.norm(ee - obj_xy) < 0.14) else 1.0
                    planned_target = obj_xy + local_refine * perc_bias
                else:
                    planned_target = place_goal_xy + rng.normal(0.0, 0.006 if is_robust else 0.018, size=2)

            # 生成轨迹控制速度（脆弱长分块切换边界存在明显未融合阶跃抖动！）
            err_vec = planned_target - ee
            dist = float(np.linalg.norm(err_vec))
            step_gain = 0.23 if is_robust else 0.24
            noise_scale = 0.002 if is_robust else (0.048 if (t % 8 == 0) else 0.012)
            v_cmd = np.clip(step_gain * err_vec / max(0.05, dist) * min(1.0, dist / 0.06), -0.35, 0.35) + rng.normal(0.0, noise_scale, size=2)
            ee = ee + 0.12 * v_cmd
            vels.append(v_cmd.copy())

            # 检测接近途中是否误撞干扰物
            if (not grasped) and np.linalg.norm(ee - distractor_xy) < 0.036:
                if np.linalg.norm(perc_bias) > 0.04:
                    return EpisodeOutcome(False, "ERR_GROUNDING", _calc_rms_jerk(vels), t + 1)
                return EpisodeOutcome(False, "ERR_APPROACH_COLLISION", _calc_rms_jerk(vels), t + 1)

            # 尝试闭合夹爪抓取判定
            if (not grasped) and np.linalg.norm(ee - planned_target) < 0.018:
                real_grasp_err = float(np.linalg.norm(ee - obj_xy))
                if real_grasp_err > 0.048:
                    return EpisodeOutcome(False, "ERR_GROUNDING" if level_idx in (1, 2) else "ERR_TIMEOUT", _calc_rms_jerk(vels), t + 1)
                if real_grasp_err > grasp_tol:
                    return EpisodeOutcome(False, "ERR_GRASP_SLIP", _calc_rms_jerk(vels), t + 1)
                # L3 异形几何下若无力位自适应仍有概率打滑
                if level_idx == 3 and (not is_robust) and rng.random() < 0.38:
                    return EpisodeOutcome(False, "ERR_GRASP_SLIP", _calc_rms_jerk(vels), t + 1)
                grasped = True
                planned_target = place_goal_xy

            # 到达放置目标区判定
            if grasped and np.linalg.norm(ee - place_goal_xy) < 0.030:
                place_noise = float(rng.normal(0.0, 0.008 if is_robust else 0.022))
                if abs(place_noise) > 0.034:
                    return EpisodeOutcome(False, "ERR_PLACE_MISS", _calc_rms_jerk(vels), t + 1)
                return EpisodeOutcome(True, None, _calc_rms_jerk(vels), t + 1)

        return EpisodeOutcome(False, "ERR_TIMEOUT", _calc_rms_jerk(vels), max_steps)


def _calc_rms_jerk(vels: list[np.ndarray], dt: float = 0.12) -> float:
    if len(vels) < 3:
        return 0.0
    v = np.array(vels)
    acc = np.diff(v, axis=0) / dt
    jerk = np.diff(acc, axis=0) / dt
    return float(np.sqrt(np.mean(np.sum(jerk**2, axis=-1))))


def prescribe_next_iteration(fail_counts: Counter[str]) -> str:
    """根据头号失败归因码自动开具研发迭代工程处方！"""
    if not fail_counts:
        return "All passed! Ready for fleet shadow deployment."
    top_code, _ = fail_counts.most_common(1)[0]
    prescriptions = {
        "ERR_GROUNDING": "处方 -> 增加色彩/桌布 Domain Randomization + 混入开放世界语义定位协同训练数据 (π0.5 Co-training)",
        "ERR_APPROACH_COLLISION": "处方 -> 接入 Phase 11 集成世界模型前瞻碰撞否决过滤层 (WM Rollout Veto)",
        "ERR_GRASP_SLIP": "处方 -> 增配腕部近距手眼相机 + 高摩擦硅胶指垫与 HIL-SERL 接触微调",
        "ERR_PLACE_MISS": "处方 -> 执行 2 轮 HG-DAgger 在放置终点附近补采精细对准纠偏样本",
        "ERR_TIMEOUT": "处方 -> 缩短开环执行步长 T_a (16 -> 4) 并启用 Phase 10 异步流式推理服务 (RTC)",
    }
    return f"头号死因 `{top_code}` => {prescriptions[top_code]}"


def main() -> None:
    print("=" * 84)
    print("Phase 12 - 05: 五维泛化评测套件 (L0–L4)、Wilson 95% 置信区间与结构化失败归因")
    print("=" * 84)

    n_per_level = 50
    policies = [("Fragile Single-Cam OpenLoop", "fragile_openloop"), ("Robust Dual-Cam Flow VLA", "robust_dual_vla")]
    summary: dict[str, dict[str, object]] = {}

    for label, p_key in policies:
        rng = np.random.default_rng(2026)
        lvl_succ: list[float] = []
        lvl_ci: list[tuple[float, float]] = []
        jerks: list[float] = []
        fail_counter: Counter[str] = Counter()

        for lvl in range(5):
            k_succ = 0
            for _ in range(n_per_level):
                out = FiveAxisTabletopEvalArena.run_episode(lvl, p_key, rng)
                jerks.append(out.rms_jerk)
                if out.success:
                    k_succ += 1
                elif out.failure_code is not None:
                    fail_counter[out.failure_code] += 1
            lvl_succ.append(k_succ / n_per_level * 100.0)
            lvl_ci.append(wilson_ci_95(k_succ, n_per_level))

        summary[p_key] = {
            "label": label,
            "succ": lvl_succ,
            "ci": lvl_ci,
            "mean_jerk": float(np.mean(jerks)),
            "fails": fail_counter,
        }

    # 打印专业级五维评测报表
    print("\n[1] L0–L4 五维泛化梯度实测矩阵 (每层 N=50 局, 括号内为 95% Wilson 置信区间):")
    header = f"  {'评测维度':<20} | {'脆弱单视角长开环基线':^26} | {'鲁棒双视角流式 VLA':^26}"
    print(header)
    print("  " + "-" * 78)
    for i, lvl_name in enumerate(FiveAxisTabletopEvalArena.LEVEL_NAMES):
        s_f = summary["fragile_openloop"]["succ"][i]      # type: ignore[index]
        cf_l, cf_h = summary["fragile_openloop"]["ci"][i]  # type: ignore[index]
        s_r = summary["robust_dual_vla"]["succ"][i]       # type: ignore[index]
        cr_l, cr_h = summary["robust_dual_vla"]["ci"][i]  # type: ignore[index]
        print(f"  {lvl_name:<20} | {s_f:5.1f}% [{cf_l:4.1f}%, {cf_h:5.1f}%]   | **{s_r:5.1f}%** [{cr_l:4.1f}%, {cr_h:5.1f}%]")

    jf = float(summary["fragile_openloop"]["mean_jerk"])  # type: ignore[arg-type]
    jr = float(summary["robust_dual_vla"]["mean_jerk"])   # type: ignore[arg-type]
    fails_f: Counter[str] = summary["fragile_openloop"]["fails"]  # type: ignore[assignment]
    print(f"\n[2] 轨迹平滑度 (RMS Jerk) : 脆弱开环 = {jf:.2f} m/s³  vs  鲁棒流式 VLA = **{jr:.2f} m/s³**")
    print(f"[3] 脆弱基线 250 局失败归因拆解 : {dict(fails_f)}")
    print(f"  💡 自动诊断研发处方 : {prescribe_next_iteration(fails_f)}")

    # 核心断言：两模型在 L0 分布内差距不大（揭示只测 L0 的欺骗性！），但在 L1–L4 上鲁棒架构全面碾压！
    s_frag = summary["fragile_openloop"]["succ"]  # type: ignore[assignment]
    s_rob = summary["robust_dual_vla"]["succ"]    # type: ignore[assignment]
    assert s_frag[0] >= 72.0, f"Fragile baseline should look deceptively good on L0: {s_frag[0]}"
    assert np.mean(s_frag[1:]) < 42.0 and np.mean(s_rob[1:]) >= 80.0
    assert s_rob[4] > s_frag[4] + 45.0, "Dynamic L4 perturbation must expose open-loop latency!"
    assert jr < jf

    # 三联可视化评测报告
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.0))

    x_idx = np.arange(5)
    for offset, key, col in [(-0.18, "fragile_openloop", "#e74c3c"), (0.18, "robust_dual_vla", "#27ae60")]:
        sc = summary[key]["succ"]  # type: ignore[assignment]
        cis = summary[key]["ci"]   # type: ignore[assignment]
        y_lo = [sc[i] - cis[i][0] for i in range(5)]
        y_hi = [cis[i][1] - sc[i] for i in range(5)]
        axes[0].bar(x_idx + offset, sc, width=0.34, yerr=[y_lo, y_hi], capsize=4, color=col, alpha=0.9, label=str(summary[key]["label"]))

    axes[0].set_xticks(x_idx, ["L0\nIn-Dist", "L1\nDistract", "L2\nVisShift", "L3\nNovelObj", "L4\nDynMove"], fontsize=8.4)
    axes[0].set_ylim(0, 108)
    axes[0].set_title("L0-L4 Generalization Ladder (95% Wilson CIs)", fontsize=10.0)
    axes[0].set_ylabel("Closed-Loop Success Rate (%)")
    axes[0].grid(True, axis="y", ls="--", alpha=0.35)
    axes[0].legend(loc="lower left", fontsize=7.8)

    # 中图：脆弱基线的结构化死因分布柱状分解（指导精准迭代而非盲目调参！）
    codes_short = ["GROUNDING", "COLLISION", "GRASP_SLIP", "PLACE_MISS", "TIMEOUT"]
    cnts_f = [fails_f[c] for c in FAILURE_TAXONOMY]
    cnts_r = [summary["robust_dual_vla"]["fails"][c] for c in FAILURE_TAXONOMY]  # type: ignore[index]
    xc = np.arange(len(FAILURE_TAXONOMY))
    axes[1].barh(xc + 0.17, cnts_f, height=0.32, color="#e67e22", label="Fragile Policy Failures")
    axes[1].barh(xc - 0.17, cnts_r, height=0.32, color="#2980b9", label="Robust VLA Failures")
    axes[1].set_yticks(xc, codes_short, fontsize=8.3)
    axes[1].set_title("Structured Failure Attribution (250 Trials)", fontsize=10.0)
    axes[1].set_xlabel("Failure Episode Count")
    axes[1].grid(True, axis="x", ls="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=8.0)

    # 右图：为什么小样本 (N=10) 汇报毫无统计意义？绘制 80% 观测成功率下 Wilson CI 宽度随测试局数 N 的收敛曲线！
    ns = np.array([5, 10, 20, 30, 50, 100, 200])
    lo_curve, hi_curve = zip(*(wilson_ci_95(int(round(0.8 * n)), int(n)) for n in ns))
    axes[2].plot(ns, [80.0] * len(ns), "k--", lw=1.6, label="Observed Point Estimate (80%)")
    axes[2].fill_between(ns, lo_curve, hi_curve, color="#8e44ad", alpha=0.24, label="95% Wilson Confidence Band")
    axes[2].axvline(50, color="#27ae60", ls=":", lw=2.0, label="Recommended N >= 50 Trials")
    axes[2].set_title("Why Cherry-Picked N=10 Demos Are Meaningless", fontsize=10.0)
    axes[2].set_xlabel("Evaluation Sample Size N (Episodes)")
    axes[2].set_ylabel("True Success Rate 95% Interval (%)")
    axes[2].set_ylim(25, 102)
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    print("\n[4] 保存五维泛化评测看板与失败归因分析图:")
    save_fig(fig, phase=12, filename="05_five_axis_benchmark_harness.png")

    print("\n" + "=" * 84)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 84)
    print("Q1: 为什么很多论文视频里看起来完美无瑕的模型，一上 `L4 (Dynamic Mid-Reach Shift)` 动态挪杯子测试就只有 15% 成功率？")
    print("A1: 因为它们为了掩盖策略抖动把开环执行视野设成了 `T_a = 25~50` 步（整整 1 秒不看新图像！），或者推理延迟高达 300ms；")
    print("    一旦物体在半途移动，机器人只能盲目抓向 1 秒前的残影空气！")
    print("\nQ2: 当失败归因统计显示 70% 的失败都是 `ERR_GROUNDING`（抓向旁边的彩色干扰玩具）时，去调底层 PID 增益或换高摩擦夹爪有用吗？")
    print("A2: 零作用！结构化归因的价值就在于精准定位瓶颈——`ERR_GROUNDING` 说明视觉语言语义锚定失灵，")
    print("    唯一正确的处方是扩充带多干扰物的语言条件数据并开启视觉色彩增强！")


if __name__ == "__main__":
    main()
