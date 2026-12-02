"""
02 - 双足人形平衡核心：线性倒立摆 (LIPM)、零力矩点 (ZMP) 判据与捕获点 (Capture Point) 迈步抗推搡仿真
========================================================================================================

概念引入（为什么人类被人从背后猛推一把时，会本能往前跨出一大步？跨多远才不会摔？）：
    把重达 50kg、质心高 `h_0 = 0.85 m` 的人形机器人简化为恒高线性倒立摆 (`ẍ_c = ω_0^2 (x_c - p_zmp)`，`ω_0 = sqrt(g/h_0)`)，
    Pratt 等人发现了双足机器人控制史上最漂亮的物理量 —— **瞬时捕获点 (Capture Point, ξ = x_c + ẋ_c / ω_0)**：
      • **小推力（踝策略 Ankle Strategy）**：若受推后 `ξ` 仍落在脚掌支撑区间 `[-0.09, +0.13] m` 内，
        脚掌根本不用挪窝！只要脚踝发力把压力中心 ZMP 移到 `ξ` 外侧，就能把质心稳稳刹停回脚心！
      • **猛烈大推力（迈步恢复 Stepping Recovery）**：一旦前冲速度过大导致 `ξ > +0.13 m`（冲出脚尖边界），
        由于地面只能推不能吸（ZMP 绝对出不了脚掌多边形！），**原地死撑 100% 翻倒**！
        唯一生路是在倾覆前迅速把摆动脚跨步踩到捕获点 `p_step = ξ + margin` 处，一步刹停全身动量！
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：线性倒立摆 (3D-LIPM 矢状面) ZMP 受限动力学与捕获点迈步恢复仿真器
# ============================================================================


def simulate_lipm_push_recovery(
    v_push: float,
    enable_stepping: bool,
    h0: float = 0.85,
    g: float = 9.81,
    foot_heel: float = -0.08,
    foot_toe: float = 0.13,
    swing_duration: float = 0.22,
) -> dict[str, np.ndarray | bool | float]:
    """
    仿真双足站立人形在 t=0.20s 遭遇前向瞬时推搡速度脉冲 `Δẋ_c = v_push` 后的平衡演化：
      - 支撑脚掌长度 21 cm（后跟 -8 cm 到脚尖 +13 cm），ZMP 严格受限于当前支撑脚凸包 `[x_foot + heel, x_foot + toe]`！
      - 控制器采用捕获点反馈：`p_zmp_cmd = x_foot + k_cp * (ξ - x_foot)`（通过把 CoP 压向 ξ 前方将 ξ 推回脚心）
      - 若 `ξ` 超出脚尖且 `enable_stepping=True`：经过 `swing_duration=0.22s` 抬腿耗时，预测落脚时刻捕获点
        `ξ_land = p_toe + (ξ_now - p_toe) * exp(ω_0 * T_swing)`，一步精准踩在 `ξ_land + 2cm` 重建支撑面！
    """
    omega0 = math.sqrt(g / h0)
    dt = 0.002
    n_steps = 1200  # 2.4 s

    xc = 0.0
    xd = 0.0
    stance_x = 0.0
    stepping_in_progress = False
    step_timer = 0.0
    planned_step_x = 0.0
    step_taken = False

    t_l, xc_l, xi_l, zmp_l, zmp_min_l, zmp_max_l = [], [], [], [], [], []
    fallen = False

    for k in range(n_steps):
        t = k * dt
        if abs(t - 0.20) < 0.5 * dt:
            xd += v_push

        xi = xc + xd / omega0
        cur_min = stance_x + foot_heel
        cur_max = stance_x + foot_toe

        # 触发迈步判定：捕获点冲出脚尖安全裕度！
        if enable_stepping and (not step_taken) and (not stepping_in_progress) and (xi > cur_max - 0.005):
            stepping_in_progress = True
            step_timer = swing_duration
            # 关键公式：单脚支撑摆腿期间 ZMP 顶死在旧脚尖 `cur_max`，捕获点按指数律继续外逃 `exp(ω0 * T_swing)`！
            xi_at_touchdown = cur_max + (xi - cur_max) * math.exp(omega0 * swing_duration)
            planned_step_x = xi_at_touchdown + 0.015  # 踩在预测捕获点前方 1.5 cm 留制动余量

        if stepping_in_progress:
            step_timer -= dt
            if step_timer <= 0.0:
                stance_x = planned_step_x
                stepping_in_progress = False
                step_taken = True
                cur_min = stance_x + foot_heel
                cur_max = stance_x + foot_toe

        # 踝关节 CoP/ZMP 捕获点阻尼反馈律（物理上严格截断在脚掌多边形内！）
        zmp_des = stance_x + 2.2 * (xi - stance_x)
        p_zmp = max(cur_min, min(cur_max, zmp_des))

        xdd = (omega0**2) * (xc - p_zmp)
        xd += dt * xdd
        xc += dt * xd

        if abs(xc - stance_x) > 0.65:
            fallen = True

        t_l.append(t)
        xc_l.append(xc)
        xi_l.append(xi)
        zmp_l.append(p_zmp)
        zmp_min_l.append(cur_min)
        zmp_max_l.append(cur_max)

    return {
        "t": np.array(t_l),
        "xc": np.array(xc_l),
        "xi": np.array(xi_l),
        "zmp": np.array(zmp_l),
        "zmp_min": np.array(zmp_min_l),
        "zmp_max": np.array(zmp_max_l),
        "fallen": fallen,
        "final_stance_x": stance_x,
    }


def main() -> None:
    print("=" * 78)
    print("Phase 8 - 02: 双足人形平衡核心 —— LIPM、ZMP 支撑凸包判据与捕获点跨步恢复")
    print("=" * 78)

    # 场景 A：温和推力 (v_push = 0.32 m/s，ξ = 0.094 m < 脚尖 0.13 m) -> 纯靠脚踝力矩原地化劲稳住！
    res_ankle = simulate_lipm_push_recovery(v_push=0.32, enable_stepping=False)
    # 场景 B：猛烈推力 (v_push = 0.62 m/s，ξ = 0.182 m > 脚尖 0.13 m) + 死守原地不迈步 -> ZMP 卡死在脚尖，指数发散摔倒！
    res_fall = simulate_lipm_push_recovery(v_push=0.62, enable_stepping=False)
    # 场景 C：同一猛烈推力 (v_push = 0.62 m/s) + 开启捕获点预测迈步 -> 精准跨出 ~29cm 一步刹停！
    res_step = simulate_lipm_push_recovery(v_push=0.62, enable_stepping=True)

    assert not res_ankle["fallen"] and abs(float(res_ankle["xc"][-1])) < 0.01
    assert res_fall["fallen"], "Without stepping, ξ > toe_limit must diverge and fall!"
    assert not res_step["fallen"] and abs(float(res_step["xc"][-1]) - res_step["final_stance_x"]) < 0.015

    print("\n[1] 人形机器人抗推搡三级判据实测 (质心高 h0 = 0.85m, 脚尖前界 = +13.0 cm):")
    print(f"  ✓ 小扰动 (`Δv = 0.32 m/s`, 初始 ξ = +9.4 cm < 13 cm)  : 脚掌不挪窝！纯靠踝关节 ZMP 调节原地回正 (末态误差 {abs(res_ankle['xc'][-1])*100:.2f} cm)")
    print(f"  ⚠️ 大扰动 (`Δv = 0.62 m/s`, 初始 ξ = +18.2 cm > 13 cm) : 禁止迈步时 ZMP 顶死在 +13cm 脚尖，质心指数发散倾覆摔倒！")
    print(f"  ✓ 大扰动 + 捕获点迈步恢复 (`Stepping Strategy`)      : 提前预测 0.22s 摆腿外逃，向前跨步至 **+{res_step['final_stance_x']*100:.1f} cm** 稳稳刹停！")

    # 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    axes[0].fill_between(res_ankle["t"], res_ankle["zmp_min"], res_ankle["zmp_max"], color="#bdc3c7", alpha=0.35, label="Foot Support Polygon [-8, +13] cm")
    axes[0].plot(res_ankle["t"], res_ankle["xc"], "-", color="#27ae60", lw=2.5, label="CoM x_c (Recovered)")
    axes[0].plot(res_ankle["t"], res_ankle["xi"], "--", color="#e67e22", lw=1.9, label="Capture Point xi (Stays Inside!)")
    axes[0].plot(res_ankle["t"], res_ankle["zmp"], ":", color="#2980b9", lw=2.0, label="Clamped ZMP / CoP")
    axes[0].set_title("Small Push (0.32 m/s): Ankle Strategy Succeeds", fontsize=10.0)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("Sagittal Position X (m)")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=7.8)

    valid_m = np.abs(res_fall["xc"]) < 0.70
    axes[1].fill_between(res_fall["t"][valid_m], res_fall["zmp_min"][valid_m], res_fall["zmp_max"][valid_m], color="#bdc3c7", alpha=0.35, label="Fixed Foot Polygon")
    axes[1].plot(res_fall["t"][valid_m], res_fall["xc"][valid_m], "-", color="#c0392b", lw=2.5, label="CoM x_c (Exponential Fall!)")
    axes[1].plot(res_fall["t"][valid_m], res_fall["xi"][valid_m], "--", color="#e67e22", lw=1.9, label="Capture Point xi > Toe Limit!")
    axes[1].plot(res_fall["t"][valid_m], res_fall["zmp"][valid_m], ":", color="#2980b9", lw=2.0, label="ZMP Saturated at Toe (+13cm)")
    axes[1].set_title("Large Push (0.62 m/s) No Step: Inevitable Fall", fontsize=10.0)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Sagittal Position X (m)")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="upper left", fontsize=7.8)

    axes[2].fill_between(res_step["t"], res_step["zmp_min"], res_step["zmp_max"], color="#2ecc71", alpha=0.22, label="Relocated Support Polygon (Stepped!)")
    axes[2].plot(res_step["t"], res_step["xc"], "-", color="#27ae60", lw=2.6, label="CoM x_c (Caught & Stabilized)")
    axes[2].plot(res_step["t"], res_step["xi"], "--", color="#e67e22", lw=1.9, label="Capture Point xi")
    axes[2].plot(res_step["t"], res_step["zmp"], ":", color="#2980b9", lw=2.0, label="Active ZMP Control")
    axes[2].set_title("Large Push (0.62 m/s) + Capture-Point Step", fontsize=10.0)
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Sagittal Position X (m)")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="lower right", fontsize=7.8)

    fig.tight_layout()
    print("\n[2] 保存双足人形 LIPM / ZMP / 捕获点抗推搡三联图:")
    save_fig(fig, phase=8, filename="02_humanoid_lipm_zmp_capture_point.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么计划落脚点不能只踩在推搡瞬间的捕获点 `ξ(t_0)`，而必须乘上指数放大因子 `exp(ω_0 * T_swing)`？")
    print("A1: 因为抬腿向前跨出的 `T_swing = 0.22s` 期间，质心还在加速往前倒！捕获点遵循发散方程 `ξ̇ = ω_0(ξ - p_toe)`，")
    print("    若只踩在 `t_0` 时刻的旧捕获点，等脚落地时真实捕获点早已跑到了脚尖前面，跨一步照样向前栽倒！")
    print("\nQ2: 当宇树 G1 等现代人形用纯 RL 训练抗推搡时，没有写一行 LIPM 公式，为什么真机受推后迈出的步长竟与捕获点公式惊人吻合？")
    print("A2: 因为捕获点不是人为发明的启发式规则，而是牛顿力学单向接触约束下的**固有物理相空间分界线**！任何成功不摔倒的")
    print("    最优策略都必然收敛到同一条物理捕获流形上！")


if __name__ == "__main__":
    main()
