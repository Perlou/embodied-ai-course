"""
01 - 四足机器人单腿解析逆运动学、Trot/Walk 步态相位时钟与五次贝塞尔零冲击摆动足轨迹 (Quadruped Kinematics & Gait)
====================================================================================================================

概念引入（四足机器狗是怎么迈步还不砸碎地板的？）：
    无论是传统 MIT Cheetah 凸优化控制器，还是现代残差强化学习 (Residual RL)，都建立在三大运动学支柱之上：
      1. **单腿 3-DoF 解析正/逆运动学 (Abad + Hip Pitch + Knee Pitch)**：给定机身系下期望足端三维坐标 `(x, y, z)`，
         无需任何数值迭代，0.002ms 内用三角几何闭式解出唯一“肘/膝向后折”关节角 `(q_abad, q_hip, q_knee)`；
      2. **多足步态相位调度器 (`φ_i(t) = (t/T + Δφ_i) mod 1`)**：
         • `Trot`（对角小跑，`Δφ = [0, 0.5, 0.5, 0]`，占空比 `0.5`）：左前+右后、右前+左后交替触地，高速敏捷；
         • `Walk`（静态慢走，`Δφ = [0, 0.5, 0.25, 0.75]`，占空比 `0.75`）：任意时刻至少 3 足着地构成稳定支撑三角形；
      3. **五次贝塞尔 (Quintic Bézier) 零冲击摆动足轨迹**：强制摆动足在离地 (`s=0`) 与触地 (`s=1`) 瞬间速度为零，
         彻底消除普通正弦/折线抬腿砸地时的百牛顿冲击尖峰！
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
# 第一部分：宇树 Go2 量级单腿 3-DoF 解析正/逆运动学闭式解
# ============================================================================


class QuadrupedLegKinematics:
    """
    右前/左前单腿运动学（机身系 FLU：+X 向前，+Y 向左，+Z 向上）：
      - 髋侧摆偏移 `l_abad`（左腿 +0.085 m，右腿 -0.085 m）
      - 大腿长 `l_thigh = 0.213 m`，小腿长 `l_calf = 0.213 m`
    """

    def __init__(self, l_abad: float = 0.085, l_thigh: float = 0.213, l_calf: float = 0.213) -> None:
        self.l_abad = l_abad
        self.l_thigh = l_thigh
        self.l_calf = l_calf

    def forward_kinematics(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """返回 (髋俯仰中心 p_hip, 膝关节中心 p_knee, 足端 p_foot)"""
        q1, q2, q3 = float(q[0]), float(q[1]), float(q[2])
        c1, s1 = math.cos(q1), math.sin(q1)

        p_hip = np.array([0.0, self.l_abad * c1, self.l_abad * s1])
        # 在腿平面内：q2=0 竖直向下 (-Z)，正方向向后摆或向前摆约定：x = -L sin(q), z_plane = -L cos(q)
        x_knee = -self.l_thigh * math.sin(q2)
        zp_knee = -self.l_thigh * math.cos(q2)
        p_knee = p_hip + np.array([x_knee, -zp_knee * s1, zp_knee * c1])

        q23 = q2 + q3
        x_foot = x_knee - self.l_calf * math.sin(q23)
        zp_foot = zp_knee - self.l_calf * math.cos(q23)
        p_foot = p_hip + np.array([x_foot, -zp_foot * s1, zp_foot * c1])
        return p_hip, p_knee, p_foot

    def inverse_kinematics(self, p_foot: np.ndarray) -> np.ndarray:
        """闭式解析逆运动学（默认采用经典膝关节向后折构型 `q_knee < 0`）"""
        x, y, z = float(p_foot[0]), float(p_foot[1]), float(p_foot[2])
        yz_sq = y * y + z * z
        d_leg = math.sqrt(max(yz_sq - self.l_abad * self.l_abad, 1e-9))

        # 1) 正交解耦闭式求解髋侧摆角 q1：
        #    由 FK: y = l_abad*cos(q1) + d_leg*sin(q1), z = l_abad*sin(q1) - d_leg*cos(q1)
        #    直接反解 [cos(q1), sin(q1)]，零象限符号歧义！
        q1 = math.atan2(y * d_leg + z * self.l_abad, y * self.l_abad - z * d_leg)

        # 2) 在腿平面 (x, -d_leg) 内用余弦定理求膝关节角 q3 <= 0
        r_sq = x * x + d_leg * d_leg
        cos_q3 = (r_sq - self.l_thigh**2 - self.l_calf**2) / (2.0 * self.l_thigh * self.l_calf)
        cos_q3 = max(-1.0, min(1.0, cos_q3))
        q3 = -math.acos(cos_q3)  # 膝向后弯（小腿向前伸，类狗膝/肘构型）

        # 3) 求解大腿俯仰角 q2
        alpha = math.atan2(-x, d_leg)
        beta = math.atan2(self.l_calf * math.sin(q3), self.l_thigh + self.l_calf * math.cos(q3))
        q2 = alpha - beta
        return np.array([q1, q2, q3], dtype=np.float64)


# ============================================================================
# 第二部分：Trot / Walk 步态相位时钟与五次贝塞尔零冲击摆动足轨迹生成器
# ============================================================================


def gait_contact_schedule(t: np.ndarray, period: float, duty_factor: float, phase_offsets: list[float]) -> np.ndarray:
    """输出 (4, len(t)) 布尔触地矩阵：True = 支撑相 (Stance)，False = 摆动相 (Swing)"""
    contacts = np.zeros((4, len(t)), dtype=bool)
    for leg_i, offset in enumerate(phase_offsets):
        phi = np.mod(t / period + offset, 1.0)
        contacts[leg_i] = phi < duty_factor
    return contacts


def quintic_bezier_swing_foot(
    s: np.ndarray, x_start: float, x_end: float, z_ground: float, step_height: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    摆动归一化相位 s ∈ [0, 1] 下的零冲击触地足端轨迹：
      - 水平 X 采用五次多项式 `10 s^3 - 15 s^4 + 6 s^5`（起停速度、加速度严格为 0）
      - 竖直 Z 采用对称六阶钟形曲线 `z_ground + h * 64 * s^3 * (1 - s)^3`：
        在 s=0 与 s=1 处高度=z_ground、一阶导 dz/ds=0、二阶导 d²z/ds²=0，在 s=0.5 处精确达到最高点 `z_ground + step_height`！
    """
    poly5 = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
    x = x_start + (x_end - x_start) * poly5

    bell = 64.0 * (s**3) * ((1.0 - s) ** 3)
    dbell_ds = 64.0 * (3.0 * s**2 * (1.0 - s) ** 3 - 3.0 * s**3 * (1.0 - s) ** 2)
    z = z_ground + step_height * bell
    return x, z, step_height * dbell_ds


def main() -> None:
    print("=" * 78)
    print("Phase 8 - 01: 四足单腿解析逆运动学、Trot/Walk 步态时钟与零冲击摆动足轨迹")
    print("=" * 78)

    leg = QuadrupedLegKinematics(l_abad=0.085, l_thigh=0.213, l_calf=0.213)

    # 1. 在整个摆动与支撑工作空间随机抽样 200 个三维目标点校验 FK(IK(p)) == p 闭式精度！
    rng = np.random.default_rng(2026)
    max_fk_ik_err = 0.0
    for _ in range(200):
        p_des = np.array([rng.uniform(-0.14, 0.14), rng.uniform(0.06, 0.13), rng.uniform(-0.36, -0.22)])
        q_sol = leg.inverse_kinematics(p_des)
        _, _, p_rec = leg.forward_kinematics(q_sol)
        max_fk_ik_err = max(max_fk_ik_err, float(np.linalg.norm(p_rec - p_des)))
    assert max_fk_ik_err < 1e-12, f"Analytical IK error too large: {max_fk_ik_err}"

    # 2. 验证摆动足轨迹零冲击性质与步态支撑足数量约束
    s = np.linspace(0.0, 1.0, 201)
    x_sw, z_sw, dz_ds = quintic_bezier_swing_foot(s, x_start=-0.09, x_end=0.09, z_ground=-0.30, step_height=0.07)
    assert abs(z_sw[100] - (-0.23)) < 1e-12  # 中点精准抬高 7 cm
    assert abs(dz_ds[0]) < 1e-12 and abs(dz_ds[-1]) < 1e-12  # 离地与触地瞬间竖直冲击速度严格为 0！

    t_axis = np.linspace(0.0, 1.0, 400, endpoint=False)
    trot_sched = gait_contact_schedule(t_axis, period=0.5, duty_factor=0.5, phase_offsets=[0.0, 0.5, 0.5, 0.0])
    walk_sched = gait_contact_schedule(t_axis, period=0.8, duty_factor=0.75, phase_offsets=[0.0, 0.5, 0.25, 0.75])
    assert np.all(trot_sched.sum(axis=0) == 2), "Trot gait must always keep diagonal 2 feet in stance!"
    assert np.all(walk_sched.sum(axis=0) == 3), "Static Walk (duty=0.75) must always keep 3 feet in stance!"

    print("\n[1] 四足运动学与步态时钟数值校验:")
    print(f"  ✓ 200 组随机三维足端位姿解析 IK 往返最大误差 : {max_fk_ik_err:.2e} m (机器浮点极限精度！)")
    print(f"  ✓ 零冲击摆动足轨迹 : 最高抬腿净空 = +{(z_sw.max() - (-0.30))*100:.1f} cm | 触地瞬间竖直速度 = {abs(dz_ds[-1]):.1e} m/s")
    print("  ✓ 步态触地约束校验 : Trot 全程恒定 2 足对角支撑 | Walk 全程恒定 3 足静态三角形支撑")

    # 3. 三合一可视化：左图单腿跨步棒图序列，中图零冲击 vs 普通半正弦触地速度，右图 Trot vs Walk 相位图
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    # 左图：单腿摆动跨步侧视机械连杆包络 (X-Z 平面)
    axes[0].plot(x_sw, z_sw, "-", color="#27ae60", lw=2.6, label="Swing Foot Tip Path (h=7cm)")
    axes[0].plot([-0.09, 0.09], [-0.30, -0.30], "--", color="#7f8c8d", lw=2.0, label="Stance Ground Sweep")
    for idx in [0, 50, 100, 150, 200]:
        p_target = np.array([x_sw[idx], 0.085, z_sw[idx]])
        q_i = leg.inverse_kinematics(p_target)
        p_h, p_k, p_f = leg.forward_kinematics(q_i)
        chain = np.stack([p_h, p_k, p_f], axis=0)
        alpha_v = 0.35 + 0.65 * (idx / 200.0)
        axes[0].plot(chain[:, 0], chain[:, 2], "o-", color="#2980b9", lw=2.2, ms=5.0, alpha=alpha_v)
    axes[0].set_title("Quadruped 3-DoF Leg IK Stride Sequence (X-Z)", fontsize=10.2)
    axes[0].set_xlabel("Body X Forward (m)")
    axes[0].set_ylabel("Body Z Vertical (m)")
    axes[0].set_aspect("equal")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8.0)

    # 中图：对比朴素半正弦抬腿 `h*sin(pi*s)` 在 s=1 砸地非零冲击速度 vs 零冲击钟形曲线
    naive_dz = 0.07 * math.pi * np.cos(math.pi * s) / 0.25  # 假设摆动时长 0.25s
    smooth_dz = dz_ds / 0.25
    axes[1].plot(s, naive_dz, "--", color="#e74c3c", lw=2.1, label=f"Naive Sine Swing (Impact v_z={naive_dz[-1]:.2f} m/s!)")
    axes[1].plot(s, smooth_dz, "-", color="#27ae60", lw=2.5, label="Zero-Impact Bell Curve (Touchdown v_z=0.0 m/s)")
    axes[1].axhline(0.0, color="black", lw=0.9, alpha=0.5)
    axes[1].set_title("Swing Foot Vertical Velocity & Touchdown Impact", fontsize=10.2)
    axes[1].set_xlabel("Normalized Swing Phase s in [0, 1]")
    axes[1].set_ylabel("Vertical Foot Velocity v_z (m/s)")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="lower left", fontsize=8.0)

    # 右图：Trot 与 Walk 步态四条腿触地甘特时序图
    leg_names = ["FL", "FR", "RL", "RR"]
    for i in range(4):
        # 上半区画 Trot，下半区画 Walk
        y_trot = 7.0 - i * 0.8
        y_walk = 2.8 - i * 0.8
        axes[2].fill_between(t_axis, y_trot - 0.28, y_trot + 0.28, where=trot_sched[i], color="#2980b9", alpha=0.85, label="Trot Stance (2-Foot)" if i == 0 else None)
        axes[2].fill_between(t_axis, y_walk - 0.28, y_walk + 0.28, where=walk_sched[i], color="#8e44ad", alpha=0.85, label="Walk Stance (3-Foot)" if i == 0 else None)
    ytick_pos = [7.0 - i * 0.8 for i in range(4)] + [2.8 - i * 0.8 for i in range(4)]
    ytick_lbl = [f"Trot-{n}" for n in leg_names] + [f"Walk-{n}" for n in leg_names]
    axes[2].set_yticks(ytick_pos, ytick_lbl, fontsize=8.2)
    axes[2].axhline(4.2, color="#7f8c8d", ls=":", lw=1.2)
    axes[2].set_title("Quadruped Contact Schedule: Trot vs Static Walk", fontsize=10.2)
    axes[2].set_xlabel("Time (s)")
    axes[2].grid(True, axis="x", ls="--", alpha=0.35)
    axes[2].legend(loc="upper right", fontsize=8.2)

    fig.tight_layout()
    print("\n[2] 保存四足单腿逆运动学与步态相位图:")
    save_fig(fig, phase=8, filename="01_quadruped_kinematics_gait.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么四足机器狗的小腿通常向后折 (`q_knee < 0`，所谓肘膝相对构型)？")
    print("A1: 膝关节维持一定弯曲角 (`~ -1.2 rad`) 能彻底避开腿部完全伸直时的雅可比运动学奇异点 (`det(J) = 0`)，")
    print("    让小腿像弹簧一样吸收落地冲击力！")
    print("\nQ2: 在纯强化学习训练四足行走时，还需要手写上面的贝塞尔摆动轨迹吗？")
    print("A2: 有两种流派：1) **Policies Modulating Trajectory Generators (PMTG)**：保留底层的步态时钟与摆动参考轨迹，")
    print("    RL 只学习叠加关节/足端残差，收敛快且步态极其规整美观；2) **纯端到端 RL**：仅在奖励函数里加入相位时钟")
    print("    抬脚高度奖励，策略也能自发学出低冲击平滑摆腿！")


if __name__ == "__main__":
    main()
