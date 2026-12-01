"""
03 - 时间参数化与最小加加速度轨迹生成器 (Time Parameterization & Quintic Minimum-Jerk)
========================================================================================

概念引入：
    采样规划器 (`RRT-Connect / RRT*`) 输出的只是一串没有时间概念的几何折线路点 `[q^(0), q^(1), ..., q^(M)]`。
    若直接分段匀速线性插值发给 500Hz 电机伺服，每个拐点处的速度瞬时跳变会产生**无穷大加速度冲击脉冲**，打坏谐波减速器！

    本脚本从零实现两条工业级时间参数化管线：
      1. 点到点 **`Minimum-Jerk` 五次多项式 (`10s^3 - 15s^4 + 6s^5`)** + 基于电机物理上限 `(v_max, a_max)` 的最短安全时长 `T_min` 解析计算；
      2. 多路点 $C^2$ 连续五次样条过点时间参数化器：将稀疏 RRT 折线转化为位置、速度、加速度全部光滑连续的 500Hz 伺服指令流！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.interpolate import CubicSpline

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：五次多项式最小加加速度 (Minimum-Jerk) 与最短安全时长闭式求解
# ============================================================================


def compute_safe_min_duration(q0: np.ndarray, qf: np.ndarray, v_max: np.ndarray, a_max: np.ndarray) -> float:
    """
    由 10-15-6 五次多项式的解析导数极值反解不超速、不超加速度的最小允许运动时长 T_min (s)：
        |q̇|_peak = (15 / 8) * |Δq| / T <= v_max
        |q̈|_peak = (10 / sqrt(3)) * |Δq| / T^2 <= a_max
    """
    dq = np.abs(np.asarray(qf, dtype=float) - np.asarray(q0, dtype=float))
    t_vel = np.max((15.0 / 8.0) * dq / np.asarray(v_max, dtype=float))
    t_acc = np.max(np.sqrt((10.0 / np.sqrt(3.0)) * dq / np.asarray(a_max, dtype=float)))
    return float(max(t_vel, t_acc, 1e-3))


def quintic_minimum_jerk(
    q0: np.ndarray,
    qf: np.ndarray,
    T: float,
    dt: float = 0.002,
    v0: np.ndarray | None = None,
    vf: np.ndarray | None = None,
    a0: np.ndarray | None = None,
    af: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """生成任意边界条件下的五次多项式轨迹，返回 (t, q, dq, ddq, jerk)"""
    q0 = np.asarray(q0, dtype=float)
    qf = np.asarray(qf, dtype=float)
    v0 = np.zeros_like(q0) if v0 is None else np.asarray(v0, dtype=float)
    vf = np.zeros_like(q0) if vf is None else np.asarray(vf, dtype=float)
    a0 = np.zeros_like(q0) if a0 is None else np.asarray(a0, dtype=float)
    af = np.zeros_like(q0) if af is None else np.asarray(af, dtype=float)

    c0, c1, c2 = q0, v0, 0.5 * a0
    T2, T3, T4, T5 = T**2, T**3, T**4, T**5
    dq_rem = qf - (c0 + c1 * T + c2 * T2)
    dv_rem = vf - (c1 + 2.0 * c2 * T)
    da_rem = af - 2.0 * c2

    c3 = (10.0 * dq_rem - 4.0 * dv_rem * T + 0.5 * da_rem * T2) / T3
    c4 = (-15.0 * dq_rem + 7.0 * dv_rem * T - 1.0 * da_rem * T2) / T4
    c5 = (6.0 * dq_rem - 3.0 * dv_rem * T + 0.5 * da_rem * T2) / T5

    n_steps = int(round(T / dt)) + 1
    t = np.linspace(0.0, T, n_steps)[:, None]
    q = c0 + c1 * t + c2 * t**2 + c3 * t**3 + c4 * t**4 + c5 * t**5
    qd = c1 + 2 * c2 * t + 3 * c3 * t**2 + 4 * c4 * t**3 + 5 * c5 * t**4
    qdd = 2 * c2 + 6 * c3 * t + 12 * c4 * t**2 + 20 * c5 * t**3
    jerk = 6 * c3 + 24 * c4 * t + 60 * c5 * t**2
    return t[:, 0], q, qd, qdd, jerk


def parameterize_waypoints_smooth(
    waypoints: np.ndarray, v_max: float = 1.8, dt: float = 0.002
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    将多路点几何折线转化为起止速度/加速度均为 0 的 C^2 光滑轨迹，并同步生成反面教材「分段匀速折线」供对比！
    技巧：先按弦长分配归一化相位 u ∈ [0, 1]，再用 `s(t) = 10(t/T)^3 - 15(t/T)^4 + 6(t/T)^5` 做全局起停缓动，
    配合 clamped 三次样条保证中间路点曲率与加速度严格连续且两端 q̇=0, q̈=0！
    """
    seg_lens = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    cum_s = np.insert(np.cumsum(seg_lens), 0, 0.0)
    total_len = float(cum_s[-1])
    u_knots = cum_s / total_len

    # 设定充裕平滑总时长
    T_total = max(2.2 * total_len / v_max, 1.2)
    n_steps = int(round(T_total / dt)) + 1
    t_vec = np.linspace(0.0, T_total, n_steps)

    # 1. C^2 光滑样条 + Minimum-Jerk 相位缓动映射 u(t)
    cs = CubicSpline(u_knots, waypoints, bc_type="clamped")
    tau = t_vec / T_total
    u_smooth = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
    q_smooth = cs(u_smooth)
    qd_smooth = np.gradient(q_smooth, dt, axis=0)
    qdd_smooth = np.gradient(qd_smooth, dt, axis=0)

    # 2. ❌ 反例：分段线性插值折线直接按匀速时间下发（拐角处速度阶跃、加速度冲击爆炸！）
    u_lin = tau
    q_linear = np.column_stack([np.interp(u_lin, u_knots, waypoints[:, d]) for d in range(waypoints.shape[1])])
    qdd_linear = np.gradient(np.gradient(q_linear, dt, axis=0), dt, axis=0)

    return t_vec, q_smooth, qd_smooth, qdd_smooth, q_linear, qdd_linear


def main() -> None:
    print("=" * 78)
    print("Phase 6 - 03: 时间参数化与五次多项式最小加加速度 (`Minimum-Jerk`) 平滑器")
    print("=" * 78)

    # 1. 验证点到点 Minimum-Jerk 最短安全时长解析极值精度（对比公式上界与离散采样峰值！）
    q_start = np.array([-0.6, 0.4, -1.2])
    q_end = np.array([1.2, -1.1, 0.8])
    v_limit = np.array([2.0, 2.0, 2.0])      # 最大转速 2.0 rad/s
    a_limit = np.array([5.5, 5.5, 5.5])      # 最大角加速度 5.5 rad/s^2

    T_min = compute_safe_min_duration(q_start, q_end, v_limit, a_limit)
    t_ptp, q_ptp, qd_ptp, qdd_ptp, jerk_ptp = quintic_minimum_jerk(q_start, q_end, T=T_min, dt=0.001)

    peak_v = float(np.max(np.abs(qd_ptp)))
    peak_a = float(np.max(np.abs(qdd_ptp)))
    # 验证起止位置/速度/加速度六项边界条件 100% 精确命中，且峰值紧贴物理限幅上界而不越限！
    assert np.allclose(q_ptp[0], q_start) and np.allclose(q_ptp[-1], q_end)
    assert np.allclose(qd_ptp[0], 0.0) and np.allclose(qd_ptp[-1], 0.0)
    assert np.allclose(qdd_ptp[0], 0.0) and np.allclose(qdd_ptp[-1], 0.0)
    assert peak_v <= 2.0 + 1e-4 and peak_a <= 5.5 + 1e-4
    assert abs(peak_v - 2.0) < 1e-2 or abs(peak_a - 5.5) < 1e-2, "One physical bound must be tightly active!"

    print(f"\n[1] 点到点 Minimum-Jerk 最短安全时长 `T_min` 闭式解析校验:")
    print(f"  ✓ 自动解算最短安全耗时 T_min = **{T_min:.3f} s**")
    print(f"  ✓ 实测峰值角速度 = {peak_v:.4f} rad/s (限幅 2.00) | 实测峰值角加速度 = **{peak_a:.4f} rad/s^2** (紧贴限幅 5.50 且零越界!)")
    print("  ✓ 起止时刻速度 q̇(0)=q̇(T)=0、加速度 q̈(0)=q̈(T)=0 严格成立，零启停顿挫！")

    # 2. 多路点 RRT 避障折线平滑参数化 vs 朴素分段线性下发的电机加速度冲击对比
    rrt_waypoints = np.array(
        [
            [-0.65, 0.55],
            [-0.10, 0.95],
            [0.85, 0.72],
            [1.65, -0.15],
            [2.25, -0.75],
        ]
    )
    t_wp, q_sm, qd_sm, qdd_sm, q_lin, qdd_lin = parameterize_waypoints_smooth(rrt_waypoints, v_max=1.8, dt=0.002)

    peak_acc_lin = float(np.max(np.abs(qdd_lin)))
    peak_acc_sm = float(np.max(np.abs(qdd_sm)))
    assert peak_acc_lin > 25.0 * peak_acc_sm, f"Expected linear折线 huge acceleration spike: {peak_acc_lin} vs {peak_acc_sm}"

    print("\n[2] 5 路点避障折线时间参数化对比 (500Hz 伺服采样):")
    print(f"  ⚠️ 分段匀速折线直接下发 : 拐角处峰值加速度脉冲高达 **{peak_acc_lin:7.1f} rad/s^2** (激发剧烈机械共振！)")
    print(f"  ✓ C^2 样条 + Min-Jerk  : 全程最大角加速度平稳压至 **{peak_acc_sm:7.2f} rad/s^2** (冲击降低 {peak_acc_lin/peak_acc_sm:.0f} 倍！)")

    # 3. 三合一可视化：左图单段 Minimum-Jerk 归一化位置/速度/加速度/加加速度四阶导数族，中图二维路点平滑轨迹，右图加速度冲击对比
    fig = plt.figure(figsize=(15.8, 5.0))

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(t_ptp, q_ptp[:, 0], "-", color="#2c3e50", lw=2.3, label="Position q(t) [rad]")
    ax1.plot(t_ptp, qd_ptp[:, 0], "--", color="#2980b9", lw=2.1, label="Velocity q_dot(t) [rad/s]")
    ax1.plot(t_ptp, qdd_ptp[:, 0] * 0.3, "-.", color="#27ae60", lw=2.1, label="0.3x Accel q_ddot(t)")
    ax1.plot(t_ptp, jerk_ptp[:, 0] * 0.05, ":", color="#8e44ad", lw=1.7, label="0.05x Jerk q_dddot(t)")
    ax1.axhline(0.0, color="gray", lw=0.8)
    ax1.set_title(f"Point-to-Point Quintic Minimum-Jerk (T_min={T_min:.2f}s)", fontsize=10.5)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Kinematic Profiles")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=7.8)

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(q_lin[:, 0], q_lin[:, 1], "--", color="#e74c3c", lw=1.9, label="Piecewise-Linear RRT Path (Sharp Corners!)")
    ax2.plot(q_sm[:, 0], q_sm[:, 1], "-", color="#27ae60", lw=2.6, label="C^2 Smooth Spline Trajectory")
    ax2.scatter(rrt_waypoints[:, 0], rrt_waypoints[:, 1], color="#2c3e50", s=55, zorder=5, label="RRT Waypoints")
    ax2.set_title("Joint-Space Multi-Waypoint Smoothing", fontsize=10.5)
    ax2.set_xlabel("Joint q_1 (rad)")
    ax2.set_ylabel("Joint q_2 (rad)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.0)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(t_wp, qdd_lin[:, 0], "--", color="#e74c3c", lw=1.5, alpha=0.85, label="Linear Path Accel Spikes (rad/s^2)")
    ax3.plot(t_wp, qdd_sm[:, 0], "-", color="#27ae60", lw=2.5, label="Smooth Minimum-Jerk Accel (rad/s^2)")
    ax3.set_ylim(-28.0, 28.0)
    ax3.set_title("Servo Commanded Acceleration: Spikes vs Smooth C^2", fontsize=10.5)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Joint Acceleration q_ddot[0] (rad/s^2)")
    ax3.grid(True, ls="--", alpha=0.35)
    ax3.legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    print("\n[3] 保存 Minimum-Jerk 四阶导数曲线与多路点冲击消除对比图:")
    save_fig(fig, phase=6, filename="03_minimum_jerk_vs_linear_path.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 将 RRT 折线用三次样条 (`CubicSpline`) 圆滑拐角后，有没有可能原本无碰撞的折线在圆角内侧擦碰到障碍物？")
    print("A1: 完全有可能！样条曲线为了光滑过点会在拐角处向内切弯或向外微凸。工程标准闭环是：")
    print("    样条平滑生成轨迹后必须跑一遍快速离散碰撞复检；若某一段擦碰障碍，立即在该线段中点插入原折线锚点局部收紧曲率！")
    print("\nQ2: 为什么人类伸手抓东西自发演化出了 Minimum-Jerk 曲线，这对训练模仿学习 (Phase 9) 有什么启示？")
    print("A2: 光滑低加加速度轨迹最小化肌肉肌腱机械损耗与视觉抖动；在用仿真脚本为模仿学习合成数据时，")
    print("    用 Minimum-Jerk 替代匀速直线插值能让训练出的 Diffusion / Flow 策略在真机上动作自然柔顺、不伤电机！")


if __name__ == "__main__":
    main()
