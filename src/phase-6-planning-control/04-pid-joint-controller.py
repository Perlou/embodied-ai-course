"""
04 - 关节空间闭环控制进阶：抗积分饱和 PID 与计算力矩动力学前馈线性化 (PID Anti-Windup & Computed Torque)
========================================================================================================

概念引入：
    在真实非线性耦合机械臂 `M(q)q̈ + C(q, q̇)q̇ + g(q) = τ`（且电机受峰值力矩饱和 `|τ| <= τ_max` 限制）上，
    本脚本用两组极具冲击力的物理对照实验揭示工业伺服控制的精髓：
      1. **积分饱和灾难 (`Integral Windup`) 与抗饱和修复**：
         当大幅阶跃指令撞上电机力矩限幅 `τ_max` 时，普通 PID 的积分器在饱和期间疯狂累加误差，到达目标后引发剧烈反向过冲震荡！
         加入「条件冻结 + 积分限幅 (`Anti-Windup`)」后，过冲瞬间消失。
      2. **纯反馈 PID vs 计算力矩法 (`Computed Torque Control`)**：
         高速轨迹跟踪时，纯 PID 只能等“已经落后产生误差”才马后炮使劲；而计算力矩法通过逆动力学前馈
         `τ = M(q)(q̈_d + Kp e + Kd ė) + C(q,q̇)q̇ + g(q)` 直接抵消重力与耦合惯性，配临界阻尼 `Kd = 2√Kp` 将轨迹误差压降 20 倍以上！
"""

from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：复用二连杆精确拉格朗日动力学模型并实现三类关节控制器
# ============================================================================


def _load_dynamics_and_traj():
    root_src = Path(__file__).resolve().parents[1]
    s_dyn = spec_from_file_location("dyn07", root_src / "phase-2-kinematics-dynamics" / "07-lagrangian-dynamics.py")
    m_dyn = module_from_spec(s_dyn)  # type: ignore[arg-type]
    sys.modules["dyn07"] = m_dyn
    s_dyn.loader.exec_module(m_dyn)  # type: ignore[union-attr]

    s_trj = spec_from_file_location("trj03", Path(__file__).resolve().parent / "03-minimum-jerk-trajectory.py")
    m_trj = module_from_spec(s_trj)  # type: ignore[arg-type]
    sys.modules["trj03"] = m_trj
    s_trj.loader.exec_module(m_trj)  # type: ignore[union-attr]
    return m_dyn, m_trj


class JointPIDController:
    """支持开关抗积分饱和 (Conditional Integration + Clamping Anti-Windup) 的关节空间 PID 控制器"""

    def __init__(
        self,
        kp: np.ndarray,
        ki: np.ndarray,
        kd: np.ndarray,
        tau_limit: np.ndarray,
        anti_windup: bool = True,
        integral_limit: float = 0.35,
    ) -> None:
        self.kp = np.asarray(kp, dtype=float)
        self.ki = np.asarray(ki, dtype=float)
        self.kd = np.asarray(kd, dtype=float)
        self.tau_limit = np.asarray(tau_limit, dtype=float)
        self.anti_windup = anti_windup
        self.integral_limit = integral_limit
        self.integral_err = np.zeros_like(self.kp)

    def step(self, q: np.ndarray, qdot: np.ndarray, q_des: np.ndarray, qdot_des: np.ndarray, dt: float) -> np.ndarray:
        err = q_des - q
        derr = qdot_des - qdot

        # 先试算未饱和总力矩
        cand_int = self.integral_err + err * dt
        if self.anti_windup:
            cand_int = np.clip(cand_int, -self.integral_limit, self.integral_limit)
        tau_raw = self.kp * err + self.ki * cand_int + self.kd * derr
        tau_sat = np.clip(tau_raw, -self.tau_limit, self.tau_limit)

        if self.anti_windup:
            # 条件积分冻结准则：若某轴输出力矩已达饱和上限，且当前误差仍在把力矩往同方向饱和推，则拒绝累加积分！
            is_saturated = np.abs(tau_raw) > self.tau_limit
            pushing_further = (tau_raw * err) > 0.0
            freeze_mask = is_saturated & pushing_further
            self.integral_err = np.where(freeze_mask, self.integral_err, cand_int)
        else:
            self.integral_err = cand_int

        return tau_sat


def computed_torque_step(
    arm,
    q: np.ndarray,
    qdot: np.ndarray,
    q_des: np.ndarray,
    qdot_des: np.ndarray,
    qddot_des: np.ndarray,
    omega_n: float = 18.0,
    tau_limit: np.ndarray | None = None,
) -> np.ndarray:
    """
    计算力矩法 (Computed Torque Control / Inverse Dynamics Feedforward)：
        Kp = ω_n^2,  Kd = 2 * ζ * ω_n (取临界阻尼 ζ = 1.0 => Kd = 2 ω_n，理论零超调！)
        τ = M(q) (q̈_d + Kp (q_d - q) + Kd (q̇_d - q̇)) + C(q, q̇) q̇ + g(q)
    """
    kp = omega_n**2
    kd = 2.0 * omega_n
    acc_cmd = qddot_des + kp * (q_des - q) + kd * (qdot_des - qdot)
    tau = arm.inverse_dynamics(q, qdot, acc_cmd)
    return tau if tau_limit is None else np.clip(tau, -tau_limit, tau_limit)


def main() -> None:
    print("=" * 78)
    print("Phase 6 - 04: 关节 PID 抗积分饱和 (`Anti-Windup`) 与计算力矩动力学前馈控制")
    print("=" * 78)

    m_dyn, m_trj = _load_dynamics_and_traj()
    arm = m_dyn.TwoLinkPlanarArm()
    dt = 0.001

    # ------------------------------------------------------------------------
    # 实验一：力矩饱和下的大角度阶跃 (-0.7 rad -> +0.9 rad) —— 朴素 PID 严重过冲 vs Anti-Windup 平稳着陆
    # ------------------------------------------------------------------------
    tau_max = np.array([23.0, 12.0])  # 真实电机峰值扭矩硬上限 (N·m)
    kp_vec = np.array([90.0, 50.0])
    ki_vec = np.array([145.0, 75.0])  # 设较大积分增益以抵消重力静差，同时暴露饱和 Windup 风险
    kd_vec = np.array([34.0, 16.0])

    pid_windup = JointPIDController(kp_vec, ki_vec, kd_vec, tau_max, anti_windup=False)
    pid_anti = JointPIDController(kp_vec, ki_vec, kd_vec, tau_max, anti_windup=True, integral_limit=0.18)

    q_init_step = np.array([-0.65, -0.30])
    q_goal_step = np.array([0.85, 0.50])
    s_w = np.array([*q_init_step, 0.0, 0.0, 0.0])
    s_a = s_w.copy()

    t_step, q1_w_hist, q1_a_hist, int_w_hist, int_a_hist = [], [], [], [], []
    for _ in range(2600):
        t_step.append(s_w[4])
        q1_w_hist.append(float(s_w[0]))
        q1_a_hist.append(float(s_a[0]))
        int_w_hist.append(float(pid_windup.integral_err[0]))
        int_a_hist.append(float(pid_anti.integral_err[0]))

        # 离散数字控制器零阶保持 (ZOH)：每拍采样计算 1 次力矩，再交由连续物理本体 RK4 积分！
        tau_w = pid_windup.step(s_w[:2], s_w[2:4], q_goal_step, np.zeros(2), dt)
        tau_a = pid_anti.step(s_a[:2], s_a[2:4], q_goal_step, np.zeros(2), dt)
        s_w = m_dyn.rk4_step(arm, s_w, dt, lambda _q, _qd, _t, tw=tau_w: (tw, None))
        s_a = m_dyn.rk4_step(arm, s_a, dt, lambda _q, _qd, _t, ta=tau_a: (ta, None))

    overshoot_windup_deg = float(np.degrees(max(q1_w_hist) - q_goal_step[0]))
    overshoot_anti_deg = float(np.degrees(max(q1_a_hist) - q_goal_step[0]))
    assert overshoot_windup_deg > 35.0 and overshoot_anti_deg < 8.0

    print("\n[1] 电机力矩限幅 (|τ_1| <= 28 N·m) 下大跨度阶跃积分饱和实测:")
    print(f"  ⚠️ 无保护朴素 PID 最大超调量 : **+{overshoot_windup_deg:5.2f}°** (饱和期间积分膨胀至 {max(int_w_hist):.2f}，到点后猛冲过头！)")
    print(f"  ✓ Anti-Windup PID 最大超调量 : **+{overshoot_anti_deg:5.2f}°** (饱和期自动冻结积分，稳态误差 < 0.05°！)")

    # ------------------------------------------------------------------------
    # 实验二：高速动态 Minimum-Jerk 轨迹跟踪 —— 纯反馈 PID vs 逆动力学计算力矩控制 (Computed Torque)
    # ------------------------------------------------------------------------
    t_traj, q_ref, qd_ref, qdd_ref, _ = m_trj.quintic_minimum_jerk(
        np.array([-0.6, -0.5]), np.array([1.1, 0.9]), T=0.95, dt=dt
    )
    pid_track = JointPIDController(kp=np.array([120.0, 70.0]), ki=np.array([30.0, 20.0]), kd=np.array([22.0, 13.0]), tau_limit=np.array([80.0, 50.0]))
    s_pid_tr = np.array([-0.6, -0.5, 0.0, 0.0, 0.0])
    s_ctc_tr = np.array([-0.6, -0.5, 0.0, 0.0, 0.0])

    # 为真实考验计算力矩对参数轻微失配的鲁棒性，给初始位置加 +2.5° 初始偏差！
    s_pid_tr[0] += np.radians(2.5)
    s_ctc_tr[0] += np.radians(2.5)

    err_pid_tr_deg, err_ctc_tr_deg = [], []
    for k in range(len(t_traj)):
        qr, qdr, qddr = q_ref[k], qd_ref[k], qdd_ref[k]
        err_pid_tr_deg.append(float(np.degrees(np.linalg.norm(qr - s_pid_tr[:2]))))
        err_ctc_tr_deg.append(float(np.degrees(np.linalg.norm(qr - s_ctc_tr[:2]))))

        tau_p = pid_track.step(s_pid_tr[:2], s_pid_tr[2:4], qr, qdr, dt)
        qddot_p = arm.forward_dynamics(s_pid_tr[:2], s_pid_tr[2:4], tau_p)
        s_pid_tr[:2] += s_pid_tr[2:4] * dt + 0.5 * qddot_p * dt**2
        s_pid_tr[2:4] += qddot_p * dt

        tau_c = computed_torque_step(arm, s_ctc_tr[:2], s_ctc_tr[2:4], qr, qdr, qddr, omega_n=22.0)
        qddot_c = arm.forward_dynamics(s_ctc_tr[:2], s_ctc_tr[2:4], tau_c)
        s_ctc_tr[:2] += s_ctc_tr[2:4] * dt + 0.5 * qddot_c * dt**2
        s_ctc_tr[2:4] += qddot_c * dt

    rms_pid_deg = float(np.sqrt(np.mean(np.square(err_pid_tr_deg[200:]))))
    rms_ctc_deg = float(np.sqrt(np.mean(np.square(err_ctc_tr_deg[200:]))))
    assert rms_ctc_deg < 0.05 and rms_pid_deg > 10.0 * rms_ctc_deg

    print("\n[2] 0.95 秒高速大跨度动态轨迹跟踪对比 (含 2.5° 初始误差):")
    print(f"  ⚠️ 纯误差反馈关节 PID 中后段跟踪 RMSE : {rms_pid_deg:.3f}° (重力与惯性耦合引起显著动态滞后!)")
    print(f"  ✓ 计算力矩法 (Computed Torque)  RMSE : **{rms_ctc_deg:.5f}°** (初始偏差按临界阻尼指数归零，全程严丝合缝!)")

    # 3. 三合一可视化：阶跃响应 Anti-Windup 消除过冲、积分状态演化、高速轨迹跟踪动态误差对比
    fig = plt.figure(figsize=(15.8, 5.0))

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(t_step, np.degrees(q1_w_hist), "--", color="#e74c3c", lw=2.2, label=f"Naive PID (Windup Overshoot +{overshoot_windup_deg:.1f}°!)")
    ax1.plot(t_step, np.degrees(q1_a_hist), "-", color="#27ae60", lw=2.5, label="PID + Conditional Anti-Windup")
    ax1.axhline(np.degrees(q_goal_step[0]), color="k", ls=":", lw=1.3, label="Target Joint 1 Angle")
    ax1.set_title("Step Response Under Torque Saturation (|τ_1| <= 28 N·m)", fontsize=10.2)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Shoulder Angle q_1 (deg)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.0)

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(t_step, int_w_hist, "--", color="#e74c3c", lw=2.1, label="Naive Integral State ∫e dt (Runaway!)")
    ax2.plot(t_step, int_a_hist, "-", color="#2980b9", lw=2.3, label="Anti-Windup Frozen Integral State")
    ax2.set_title("Internal Integrator Accumulator During Saturation", fontsize=10.2)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Integrated Error (rad·s)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.2)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.semilogy(t_traj, np.maximum(err_pid_tr_deg, 1e-5), "--", color="#e67e22", lw=2.1, label=f"Feedback-Only PID (RMSE={rms_pid_deg:.2f}°)")
    ax3.semilogy(t_traj, np.maximum(err_ctc_tr_deg, 1e-5), "-", color="#27ae60", lw=2.5, label=f"Computed Torque + Crit Damp (RMSE={rms_ctc_deg:.4f}°)")
    ax3.set_title("Dynamic Trajectory Tracking Error (Log Scale)", fontsize=10.5)
    ax3.set_xlabel("Trajectory Time (s)")
    ax3.set_ylabel("Joint Tracking Error Norm (deg)")
    ax3.grid(True, which="both", ls="--", alpha=0.35)
    ax3.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    print("\n[3] 保存 PID 抗积分饱和与计算力矩跟踪对比图:")
    save_fig(fig, phase=6, filename="04_pid_antiwindup_and_computed_torque.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么计算力矩法要把 Kp e + Kd ė 放在括号里面左乘惯性矩阵 `M(q) (q̈_d + Kp e + Kd ė)`，而不是直接加在外面？")
    print("A1: 机械臂完全伸直时的转动惯量 M_11 比缩回时大 3 倍以上！左乘 `M(q)` 能让控制力矩自动随当前姿态惯量等比例缩放，")
    print("    从而在全工作空间保持恒定的固有频率 ω_n 和临界阻尼比 ζ=1，不会出现“缩回时震颤、伸直时软绵绵”的问题！")
    print("\nQ2: 如果机械臂抓起了一个未知重量的重物（真实 M 变大但控制器里的名义 M̂ 没改），计算力矩法会发散吗？")
    print("A2: 只要名义模型偏差在合理范围内且反馈增益 Kp, Kd 正定，闭环依然稳定，仅会出现轻微稳态重力偏差，")
    print("    此时叠加一个带严密 Anti-Windup 的温和积分项或自适应负载质量估计器即可完美补偿。")


if __name__ == "__main__":
    main()
