"""
07 - 拉格朗日刚体动力学、斜对称无源性与零力示教重力补偿 (Lagrangian Dynamics & Gravity Compensation)
====================================================================================================

概念引入：
    运动学只回答“怎么动”，而动力学回答“电机究竟要出多少牛·米的力矩 τ 才能产生这样的加速度 q̈”：
        M(q) q̈ + C(q, q̇) q̇ + g(q) = τ + J(q)^T F_ext

    每个机器人控制与强化学习工程师必须刻进骨子里的三大物理定律：
        1. 惯性矩阵对称正定性：M(q) = M(q)^T ≻ 0（动能 K = 1/2 q̇^T M(q) q̇ 永远非负，且惯量随肘部伸展剧烈变化！）
        2. 科氏矩阵无源斜对称性：N(q, q̇) = Ṁ(q) - 2 C(q, q̇) 满足 x^T N x = 0（科氏力与离心力是虚拟惯性力，绝不凭空造能！）
        3. 重力补偿与零力拖动示教 (Kinesthetic Teaching)：
           只要底层实时向电机下发前馈力矩 τ = g(q) - B q̇，庞大的金属机械臂就仿佛瞬间置身太空失重环境——
           停在半空纹丝不下坠，人手轻轻一拨便柔顺跟随，松手即稳稳悬停！这正是协作臂人工示教与阻抗控制的核心基石。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从零推导并实现竖直平面二连杆机械臂完整拉格朗日动力学
# ============================================================================


class TwoLinkPlanarArm:
    """
    竖直平面 (X-Z) 二连杆旋转关节机械臂物理模型：
        q = [q_1, q_2]^T，q_1=0 沿水平 +X 轴，逆时针向上为正，重力沿竖直向下 -Z (g_acc = 9.81 m/s^2)。
    """

    def __init__(
        self,
        m1: float = 3.5,
        m2: float = 2.2,
        l1: float = 0.42,
        l2: float = 0.36,
        lc1: float = 0.21,
        lc2: float = 0.18,
        I1: float = 0.055,
        I2: float = 0.028,
        gravity: float = 9.81,
    ) -> None:
        self.m1, self.m2 = m1, m2
        self.l1, self.l2 = l1, l2
        self.lc1, self.lc2 = lc1, lc2
        self.I1, self.I2 = I1, I2
        self.g = gravity

    def mass_matrix(self, q: np.ndarray) -> np.ndarray:
        """对称正定广义惯性矩阵 M(q) ∈ R^{2×2}"""
        c2 = np.cos(q[1])
        h_cpl = self.m2 * self.l1 * self.lc2 * c2
        m11 = self.I1 + self.I2 + self.m1 * self.lc1**2 + self.m2 * (self.l1**2 + self.lc2**2) + 2.0 * h_cpl
        m12 = self.I2 + self.m2 * self.lc2**2 + h_cpl
        m22 = self.I2 + self.m2 * self.lc2**2
        return np.array([[m11, m12], [m12, m22]], dtype=float)

    def coriolis_matrix(self, q: np.ndarray, qdot: np.ndarray) -> np.ndarray:
        """按第一类 Christoffel 符号严格构造的科氏/离心力矩阵 C(q, q̇)（保证 Ṁ - 2C 严格斜对称！）"""
        h = -self.m2 * self.l1 * self.lc2 * np.sin(q[1])
        return np.array(
            [
                [h * qdot[1], h * (qdot[0] + qdot[1])],
                [-h * qdot[0], 0.0],
            ],
            dtype=float,
        )

    def gravity_vector(self, q: np.ndarray) -> np.ndarray:
        """势能 V(q) 对关节角的偏导数 g(q) = ∂V/∂q ∈ R^2"""
        c1 = np.cos(q[0])
        c12 = np.cos(q[0] + q[1])
        g1 = (self.m1 * self.lc1 + self.m2 * self.l1) * self.g * c1 + self.m2 * self.lc2 * self.g * c12
        g2 = self.m2 * self.lc2 * self.g * c12
        return np.array([g1, g2], dtype=float)

    def tip_position_and_jacobian(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """返回末端在竖直平面内的坐标 [x, z] 与线速度雅可比 J_v(q) ∈ R^{2×2}"""
        s1, c1 = np.sin(q[0]), np.cos(q[0])
        s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
        pos = np.array([self.l1 * c1 + self.l2 * c12, self.l1 * s1 + self.l2 * s12])
        Jv = np.array(
            [
                [-self.l1 * s1 - self.l2 * s12, -self.l2 * s12],
                [self.l1 * c1 + self.l2 * c12, self.l2 * c12],
            ]
        )
        return pos, Jv

    def total_energy(self, q: np.ndarray, qdot: np.ndarray) -> tuple[float, float, float]:
        """计算系统动能 T、重力势能 V 与总机械能 E = T + V (单位: J)"""
        M = self.mass_matrix(q)
        kinetic = 0.5 * float(qdot @ M @ qdot)
        z_c1 = self.lc1 * np.sin(q[0])
        z_c2 = self.l1 * np.sin(q[0]) + self.lc2 * np.sin(q[0] + q[1])
        potential = self.m1 * self.g * z_c1 + self.m2 * self.g * z_c2
        return kinetic, potential, kinetic + potential

    def forward_dynamics(self, q: np.ndarray, qdot: np.ndarray, tau: np.ndarray, f_ext_xz: np.ndarray | None = None) -> np.ndarray:
        """正向动力学（仿真器内核）：给定力矩 τ 与末端外力 F_ext，求解关节角加速度 q̈ = M(q)^-1 (...)"""
        rhs = tau - self.coriolis_matrix(q, qdot) @ qdot - self.gravity_vector(q)
        if f_ext_xz is not None:
            _, Jv = self.tip_position_and_jacobian(q)
            rhs = rhs + Jv.T @ f_ext_xz
        return np.linalg.solve(self.mass_matrix(q), rhs)

    def inverse_dynamics(self, q: np.ndarray, qdot: np.ndarray, qddot: np.ndarray) -> np.ndarray:
        """逆向动力学（前馈控制内核）：给定运动状态 (q, q̇, q̈)，计算所需电机力矩 τ"""
        return self.mass_matrix(q) @ qddot + self.coriolis_matrix(q, qdot) @ qdot + self.gravity_vector(q)


def rk4_step(arm: TwoLinkPlanarArm, state: np.ndarray, dt: float, ctrl_fn) -> np.ndarray:
    """经典四阶龙格-库塔积分器 (RK4)，用于高精度能量守恒与连续时间控制验证"""

    def deriv(s: np.ndarray, t_sub: float) -> np.ndarray:
        q, qdot = s[:2], s[2:]
        tau, f_ext = ctrl_fn(q, qdot, t_sub)
        qddot = arm.forward_dynamics(q, qdot, tau, f_ext)
        return np.concatenate([qdot, qddot])

    t0 = float(state[4])
    y0 = state[:4]
    k1 = deriv(y0, t0)
    k2 = deriv(y0 + 0.5 * dt * k1, t0 + 0.5 * dt)
    k3 = deriv(y0 + 0.5 * dt * k2, t0 + 0.5 * dt)
    k4 = deriv(y0 + dt * k3, t0 + dt)
    y_next = y0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return np.append(y_next, t0 + dt)


# ============================================================================
# 主流程：三大动力学结构性质校验 → 重力下垂对比 → 零力拖动示教仿真与可视化
# ============================================================================


def main() -> None:
    print("=" * 78)
    print("Phase 2 - 07: 拉格朗日刚体动力学、无源斜对称性与零力拖动重力补偿")
    print("=" * 78)

    arm = TwoLinkPlanarArm()
    rng = np.random.default_rng(77)

    # 1. 严格检验 M(q) 对称正定性与 Ṁ(q) - 2C(q, q̇) 斜对称性
    max_skew_err = 0.0
    eps = 1e-7
    for _ in range(40):
        q_r = rng.uniform(-np.pi, np.pi, size=2)
        qd_r = rng.uniform(-3.0, 3.0, size=2)
        M = arm.mass_matrix(q_r)
        eigvals = np.linalg.eigvalsh(M)
        assert np.allclose(M, M.T, atol=1e-14) and eigvals[0] > 0.0

        # 方向导数计算 Ṁ(q) = d/dt M(q(t))
        M_dot = (arm.mass_matrix(q_r + eps * qd_r) - arm.mass_matrix(q_r - eps * qd_r)) / (2.0 * eps)
        N_mat = M_dot - 2.0 * arm.coriolis_matrix(q_r, qd_r)
        max_skew_err = max(max_skew_err, float(np.max(np.abs(N_mat + N_mat.T))))

    assert max_skew_err < 1e-8
    print("\n[1] 刚体动力学结构恒等式校验 (40 组随机状态):")
    print(f"  ✓ M(q) 对称正定性 100% 通过；斜对称残差 ||(Ṁ - 2C) + (Ṁ - 2C)^T||_max = {max_skew_err:.3e}")

    # 2. 实验一：无阻尼混沌双摆自由摆动机械能守恒校验 (τ = 0, RK4 dt = 1ms, T = 4.0s)
    dt = 0.001
    steps_swing = 4000
    state = np.array([0.35, 0.85, 0.0, 0.0, 0.0])  # 从高处静止释放
    kin_hist, pot_hist, tot_hist, t_swing = [], [], [], []
    for _ in range(steps_swing):
        K, V, E = arm.total_energy(state[:2], state[2:4])
        kin_hist.append(K)
        pot_hist.append(V)
        tot_hist.append(E)
        t_swing.append(state[4])
        state = rk4_step(arm, state, dt, lambda q, qd, t: (np.zeros(2), None))

    energy_drift = float(np.max(np.abs(np.array(tot_hist) - tot_hist[0])))
    assert energy_drift < 5e-6, f"Energy conservation drift too large: {energy_drift}"
    print(f"\n[2] 无外力混沌双摆自由摆动仿真 (4.0s, 4000 RK4 步):")
    print(f"  ✓ 初始总机械能 E(0) = {tot_hist[0]:.6f} J, 全程最大能量数值漂移 |ΔE|_max = {energy_drift:.3e} J")

    # 3. 实验二：纯关节 PD 控制（存在严重重力静差下垂！）vs PD + 重力前馈补偿 g(q)
    q_target = np.array([0.45, -0.65])
    Kp = np.diag([45.0, 28.0])
    Kd = np.diag([12.0, 7.0])

    s_pd = np.array([-0.4, 0.2, 0.0, 0.0, 0.0])
    s_pd_g = s_pd.copy()
    err_pd_deg, err_pdg_deg, t_ctrl = [], [], []
    for _ in range(3500):
        t_ctrl.append(s_pd[4])
        err_pd_deg.append(float(np.degrees(np.linalg.norm(q_target - s_pd[:2]))))
        err_pdg_deg.append(float(np.degrees(np.linalg.norm(q_target - s_pd_g[:2]))))

        s_pd = rk4_step(arm, s_pd, dt, lambda q, qd, t: (Kp @ (q_target - q) - Kd @ qd, None))
        s_pd_g = rk4_step(arm, s_pd_g, dt, lambda q, qd, t: (Kp @ (q_target - q) - Kd @ qd + arm.gravity_vector(q), None))

    assert err_pd_deg[-1] > 5.0 and err_pdg_deg[-1] < 1e-2
    print(f"\n[3] 关节空间定点跟踪对比 (Kp=[45, 28] N·m/rad):")
    print(f"  ⚠️ 纯 PD 控制稳态重力下垂误差     : {err_pd_deg[-1]:.2f} deg (不加积分或无限拉高 Kp 永远消不掉！)")
    print(f"  ✓ PD + 重力补偿 g(q) 稳态跟踪误差 : {err_pdg_deg[-1]:.5f} deg (低刚度下实现零稳态误差！)")

    # 4. 实验三：零力拖动示教 (Zero-Force Kinesthetic Teaching: τ = g(q) - B_visc q̇)
    #    - 0.0~0.8s：无外力悬停在任意初始姿态，零下坠
    #    - 0.8~2.0s：人手在末端施加温和向上牵引力 F_human = [-4.0, +9.0] N，手臂柔顺随手抬升
    #    - 2.0~3.5s：人手松开 (F_human = 0)，手臂在虚拟粘滞阻尼下平稳停留在新姿态！
    s_teach = np.array([-0.25, 0.55, 0.0, 0.0, 0.0])
    B_visc = np.diag([2.8, 1.6])

    def teach_ctrl(q: np.ndarray, qd: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray | None]:
        tau_cmd = arm.gravity_vector(q) - B_visc @ qd
        if 0.8 <= t <= 2.0:
            f_human = np.array([-4.5, 9.5])
        else:
            f_human = None
        return tau_cmd, f_human

    t_teach, tip_traj, q_teach_hist = [], [], []
    for _ in range(3500):
        t_teach.append(s_teach[4])
        tip_xz, _ = arm.tip_position_and_jacobian(s_teach[:2])
        tip_traj.append(tip_xz)
        q_teach_hist.append(s_teach[:2].copy())
        s_teach = rk4_step(arm, s_teach, dt, teach_ctrl)

    tip_arr = np.array(tip_traj)
    # 断言前 0.8s 悬停期间零下坠，且 2.0s 松手后平稳停在新高度
    assert np.linalg.norm(tip_arr[790] - tip_arr[0]) < 1e-12
    assert tip_arr[-1, 1] - tip_arr[0, 1] > 0.25
    assert np.linalg.norm(s_teach[2:4]) < 1e-2
    print("\n[4] 零力拖动示教仿真 (τ = g(q) - B q̇):")
    print(f"  ✓ 初始悬停零下坠；人手轻推 1.2s 末端抬升 {(tip_arr[-1, 1] - tip_arr[0, 1])*100:.1f} cm；松手后稳稳驻留新位姿！")

    # 5. 三合一可视化图表
    fig = plt.figure(figsize=(16.0, 5.1))

    # 子图 1：自由摆动动能、势能转换与总机械能守恒线
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(t_swing, kin_hist, color="#e67e22", lw=1.8, label="Kinetic Energy K(q, q_dot)")
    ax1.plot(t_swing, pot_hist, color="#2980b9", lw=1.8, label="Potential Energy V(q)")
    ax1.plot(t_swing, tot_hist, color="#27ae60", lw=2.5, ls="--", label="Total Energy E = K + V (Conserved)")
    ax1.set_title("Unforced Double Pendulum Energy Conservation", fontsize=10.8)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Mechanical Energy (J)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="center right", fontsize=8.2)

    # 子图 2：纯 PD 重力下垂 vs PD + g(q) 零静差对比
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(t_ctrl, err_pd_deg, "--", color="#e74c3c", lw=2.2, label="Pure PD (Steady-State Gravity Droop!)")
    ax2.plot(t_ctrl, err_pdg_deg, "-", color="#27ae60", lw=2.4, label="PD + Gravity Feedforward g(q)")
    ax2.axhline(0.0, color="k", lw=1.0, ls=":")
    ax2.set_title("Joint Tracking Error: Pure PD vs Gravity Compensation", fontsize=10.8)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Joint Angle Error Norm (deg)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.2)

    # 子图 3：零力拖动示教在 X-Z 竖直平面内的多帧连杆快照与末端运动轨迹
    ax3 = fig.add_subplot(1, 3, 3)
    snapshot_indices = [0, 1100, 1550, 2000, 3499]
    alphas = [0.45, 0.55, 0.70, 0.85, 1.0]
    for idx_s, al in zip(snapshot_indices, alphas):
        q1_s, q2_s = q_teach_hist[idx_s]
        p_elbow = np.array([arm.l1 * np.cos(q1_s), arm.l1 * np.sin(q1_s)])
        p_tip, _ = arm.tip_position_and_jacobian(q_teach_hist[idx_s])
        lbl = "Initial Hover (t=0s)" if idx_s == 0 else ("Final Parked Pose (t=3.5s)" if idx_s == 3499 else None)
        col = "#7f8c8d" if idx_s == 0 else ("#2c3e50" if idx_s == 3499 else "#3498db")
        ax3.plot([0.0, p_elbow[0], p_tip[0]], [0.0, p_elbow[1], p_tip[1]], "-o", color=col, lw=2.6, ms=5, alpha=al, label=lbl)

    ax3.plot(tip_arr[:, 0], tip_arr[:, 1], color="#e74c3c", lw=2.2, ls="-.", label="Hand-Guided Tip Path")
    p_push_mid = tip_arr[1200]
    ax3.annotate(
        "Human Gentle Pull\nF_ext = [-4.5, +9.5] N",
        xy=(p_push_mid[0], p_push_mid[1]),
        xytext=(p_push_mid[0] - 0.36, p_push_mid[1] + 0.14),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.6),
        fontsize=8.5,
        color="#c0392b",
    )
    ax3.set_aspect("equal")
    ax3.set_xlim(-0.25, 0.88)
    ax3.set_ylim(-0.20, 0.82)
    ax3.set_title("Zero-Force Kinesthetic Teaching (τ = g(q) - B q_dot)", fontsize=10.8)
    ax3.set_xlabel("Horizontal X (m)")
    ax3.set_ylabel("Vertical Z (m)")
    ax3.grid(True, ls="--", alpha=0.35)
    ax3.legend(loc="lower left", fontsize=8.0)

    fig.tight_layout()
    print("\n[5] 保存拉格朗日动力学与重力补偿示教分析图:")
    save_fig(fig, phase=2, filename="07_lagrangian_dynamics_gravity_comp.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 既然 PID 中的积分项 I 也能消除稳态重力误差，为什么机器人控制优先用重力模型前馈 g(q) 而非大积分增益 Ki？")
    print("A1: 1) 重力力矩 g(q) 随机械臂姿态剧烈非线性变化（伸平时力矩最大，竖直朝上时为 0），纯积分器必须等产生偏差后")
    print("       慢慢累积才能追上，运动中总是滞后；2) 一旦机械臂碰到桌面障碍物被挡住，积分器会疯狂累积 (Windup)，")
    print("       撤开障碍瞬间极易猛冲伤人！而解析 g(q) 零延迟瞬时补偿且绝无积分超调。")
    print("\nQ2: 为什么 Ṁ(q) - 2C(q, q̇) 的斜对称性是证明机器人关节 PD + 重力补偿全局渐近稳定 (Lyapunov 稳定) 的关键？")
    print("A2: 取李雅普诺夫能量函数 V = 1/2 q̇^T M(q) q̇ + 1/2 e^T Kp e，求时间导数时会出现交叉项 1/2 q̇^T (Ṁ - 2C) q̇。")
    print("    正因为 Ṁ - 2C 斜对称，该二次型恒等于 0，从而 V̇ = -q̇^T Kd q̇ <= 0 严格耗散，从数学上保证闭环系统绝不自激振荡发散！")


if __name__ == "__main__":
    main()
