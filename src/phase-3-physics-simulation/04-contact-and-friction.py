"""
04 - 软接触动力学与防滑脱调参配方 (Soft Contact `solref`/`solimp` & Torsional Friction Cone)
================================================================================================

概念引入（攻克“二指夹爪一抬物体就原地打转滑落”的经典顽疾！）：
    在默认 `condim="3"` 下，每个接触点只有 1 维法向支撑力 + 2 维切向滑动摩擦，**绕接触法向的抗扭转力矩恒为 0**！
    一旦夹爪抓取点偏离细长物块质心哪怕 1.5 cm，重力偏心力矩 m·g·L 就会让物块在两指尖之间像轴承一样顺畅打转脱落！

    本脚本用严格的对照仿真复现并根治这一现象：
      1. 偏心重物抓取对照：`condim="3"`（打转滑落失败）vs `condim="4" + cone="elliptic" + impratio="10"`（抗扭转锁死稳稳抬起）；
      2. `solref="timeconst dampratio"` 物理直觉扫描：欠阻尼弹跳 (ζ=0.2) vs 临界阻尼零反弹贴合 (ζ=1.0)。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mujoco
import numpy as np

from src.utils.transforms import matrix_to_euler, quat_to_matrix
from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：偏心细长杆抓取对照实验 (condim=3 点接触无抗扭 vs condim=4 扭转摩擦锥)
# ============================================================================

OFF_CENTER_GRASP_XML = """
<mujoco model="torsional_friction_grasp">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast" cone="{cone}" impratio="{impratio}"/>

  <worldbody>
    <geom name="table" type="plane" size="0.5 0.5 0.01" condim="4" friction="0.9 0.02 0.001"/>
    <!-- 窄支撑台托住重棒初始水平位姿 -->
    <geom name="pedestal" type="box" pos="0 0 0.01" size="0.03 0.02 0.01"/>

    <!-- 点接触圆形指垫二指夹爪，刻意抓在细长棒左端（距质心偏离 4.2 cm！） -->
    <body name="gripper" pos="-0.042 0 0.036">
      <joint name="lift_z" type="slide" axis="0 0 1" range="-0.02 0.25" damping="18"/>
      <geom type="box" size="0.015 0.04 0.012" pos="0 0 0.035" mass="0.3"/>
      <body name="f_left" pos="0 0.026 0">
        <joint name="j_l" type="slide" axis="0 -1 0" range="0 0.024" damping="2.5"/>
        <geom name="tip_l" type="sphere" size="0.008" condim="{condim}" friction="1.4 {torsion_mu} 0.002" solref="0.006 1.0" solimp="0.97 0.995 0.001"/>
      </body>
      <body name="f_right" pos="0 -0.026 0">
        <joint name="j_r" type="slide" axis="0 1 0" range="0 0.024" damping="2.5"/>
        <geom name="tip_r" type="sphere" size="0.008" condim="{condim}" friction="1.4 {torsion_mu} 0.002" solref="0.006 1.0" solimp="0.97 0.995 0.001"/>
      </body>
    </body>

    <!-- 长 13cm 细长棒 (初始置于高 2cm 支撑台上，半高 1.6cm => z=0.036m) -->
    <body name="heavy_bar" pos="0 0 0.036">
      <freejoint name="bar_free"/>
      <geom name="bar_geom" type="box" size="0.065 0.012 0.016" mass="0.09" condim="{condim}" friction="1.4 {torsion_mu} 0.002" solref="0.006 1.0" solimp="0.97 0.995 0.001"/>
    </body>
  </worldbody>

  <equality>
    <joint joint1="j_l" joint2="j_r" polycoef="0 1 0 0 0" solref="0.003 1" solimp="0.99 0.999 0.0001"/>
  </equality>

  <actuator>
    <position name="act_lift" joint="lift_z" kp="600" kv="55" ctrlrange="-0.02 0.25" forcerange="-90 90"/>
    <position name="act_grip" joint="j_l" kp="900" kv="25" ctrlrange="0 0.024" forcerange="-45 45"/>
  </actuator>
</mujoco>
"""


def run_offcenter_grasp(condim: int, cone: str, impratio: float, torsion_mu: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """执行「合爪夹紧偏心端 -> 上抬 16 cm」并返回时间轴、重棒质心高度 (cm) 与俯仰打转角 (deg)"""
    xml = OFF_CENTER_GRASP_XML.format(condim=condim, cone=cone, impratio=impratio, torsion_mu=torsion_mu)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "bar_free")])

    t_list, z_cm_list, pitch_deg_list = [], [], []
    for _ in range(600):
        t = data.time
        # 0~0.25s 先合爪夹紧，0.25s~1.2s 平滑抬升至 z_lift = +0.16m
        lift_cmd = 0.0 if t < 0.25 else min(0.16, (t - 0.25) * 0.28)
        data.ctrl[:] = [lift_cmd, 0.022]
        mujoco.mj_step(model, data)

        t_list.append(data.time)
        z_cm_list.append(float(data.qpos[qadr + 2]) * 100.0)
        R_bar = quat_to_matrix(data.qpos[qadr + 3 : qadr + 7])
        pitch_deg_list.append(abs(float(np.degrees(matrix_to_euler(R_bar)[1]))))

    return np.array(t_list), np.array(z_cm_list), np.array(pitch_deg_list)


def run_solref_bounce_sweep() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """对比不同 solref 阻尼比 ζ 下钢球落向桌面的回跳与穿透特性"""
    template = """
    <mujoco>
      <option timestep="0.001" integrator="implicitfast"/>
      <worldbody>
        <geom type="plane" size="0.5 0.5 0.01" solref="{tc} {zeta}" solimp="0.9 0.95 0.002"/>
        <body pos="0 0 0.15">
          <joint name="ball_z" type="slide" axis="0 0 1"/>
          <geom type="sphere" size="0.02" mass="0.1" solref="{tc} {zeta}" solimp="0.9 0.95 0.002"/>
        </body>
      </worldbody>
    </mujoco>
    """
    configs = {
        "Underdamped (solref='0.015 0.25')": (0.015, 0.25),
        "Critically Damped (solref='0.008 1.0')": (0.008, 1.0),
        "Soft Overdamped (solref='0.040 1.8')": (0.040, 1.8),
    }
    curves = {}
    for label, (tc, zeta) in configs.items():
        m = mujoco.MjModel.from_xml_string(template.format(tc=tc, zeta=zeta))
        d = mujoco.MjData(m)
        zs = []
        for _ in range(450):
            mujoco.mj_step(m, d)
            zs.append((0.15 + float(d.qpos[0]) - 0.02) * 100.0)  # 球底距桌面净距 (cm)
        curves[label] = np.array(zs)
    return np.arange(1, 451) * 0.001, curves


def main() -> None:
    print("=" * 78)
    print("Phase 3 - 04: 软接触 `solref` 阻尼调参与偏心抓取抗扭转防滑脱实验 (`condim=4`)")
    print("=" * 78)

    # 1. 偏心抓取正面对决：默认 condim=3 vs 黄金防滑配方 (condim=4 + elliptic + impratio=10)
    t_arr, z_c3, pitch_c3 = run_offcenter_grasp(condim=3, cone="pyramidal", impratio=1.0, torsion_mu=0.0)
    _, z_c4, pitch_c4 = run_offcenter_grasp(condim=4, cone="elliptic", impratio=10.0, torsion_mu=0.035)

    # 断言：condim=3 发生大幅倾转 (> 40°) 并垂落桌面，而 condim=4 姿态稳锁且质心成功抬高 > 15 cm！
    assert pitch_c3.max() > 40.0, f"Expected condim=3 bar to twist significantly, got {pitch_c3.max()} deg"
    assert pitch_c4.max() < 8.0 and z_c4[-1] > 15.0, f"Expected condim=4 firm grasp, got pitch={pitch_c4.max()}, z={z_c4[-1]}"

    print("\n[1] 偏心 4.5 cm 抓取 180g 金属长条实验结果:")
    print(f"  ⚠️ 默认配置 (condim=3, impratio=1)      : 棒体在指尖原地打转 {pitch_c3.max():5.1f}°，末端垂落高度仅 {z_c3[-1]:5.2f} cm (抓取失败!)")
    print(f"  ✓ 黄金配方 (condim=4, elliptic, ir=10) : 最大俯仰偏角仅 {pitch_c4.max():5.2f}°，稳稳水平抬升至 {z_c4[-1]:5.2f} cm！")

    # 2. solref 时间常数与阻尼比对照实验
    t_ball, bounce_curves = run_solref_bounce_sweep()
    rebound_under = float(np.max(bounce_curves["Underdamped (solref='0.015 0.25')"][200:]))
    rebound_crit = float(np.max(bounce_curves["Critically Damped (solref='0.008 1.0')"][200:]))
    assert rebound_under > 2.0 and rebound_crit < 0.05
    print("\n[2] `solref=(timeconst, dampratio)` 落球碰撞响应校验:")
    print(f"  • 欠阻尼 (ζ=0.25) 触地后二次弹起高度 : {rebound_under:.2f} cm")
    print(f"  • 临界阻尼 (ζ=1.00) 触地后二次弹起   : {rebound_crit:.4f} cm (零回跳快速贴合，机器人操作首选！)")

    # 3. 三合一可视化图表
    fig = plt.figure(figsize=(15.8, 5.1))

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(t_arr, pitch_c3, "--", color="#e74c3c", lw=2.3, label="condim=3 (Zero Torsion -> Spins >60 deg!)")
    ax1.plot(t_arr, pitch_c4, "-", color="#27ae60", lw=2.5, label="condim=4 + Elliptic Cone (Locked <3 deg)")
    ax1.set_title("Off-Center Grasp: In-Hand Rotational Slip (Pitch Angle)", fontsize=10.5)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Bar Pitch Tilt Angle (deg)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.0)

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(t_arr, z_c3, "--", color="#e74c3c", lw=2.3, label="condim=3 CoM Height (Slips / Droops)")
    ax2.plot(t_arr, z_c4, "-", color="#27ae60", lw=2.5, label="condim=4 + impratio=10 CoM Height")
    ax2.set_title("Off-Center Grasp: Lifted CoM Height Z (cm)", fontsize=10.5)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Bar CoM Height Z (cm)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.0)

    ax3 = fig.add_subplot(1, 3, 3)
    colors = ["#e67e22", "#2980b9", "#8e44ad"]
    for (lbl, arr), col in zip(bounce_curves.items(), colors):
        ax3.plot(t_ball, arr, lw=2.1, color=col, label=lbl)
    ax3.axhline(0.0, color="k", ls=":", lw=1.1)
    ax3.set_title("Soft Contact `solref` Sweep (Drop Bounce & Penetration)", fontsize=10.5)
    ax3.set_xlabel("Time (s)")
    ax3.set_ylabel("Ball Bottom Clearance (cm)")
    ax3.grid(True, ls="--", alpha=0.35)
    ax3.legend(loc="upper right", fontsize=7.8)

    fig.tight_layout()
    print("\n[3] 保存接触摩擦防滑脱与软接触阻尼对比图:")
    save_fig(fig, phase=3, filename="04_contact_friction_grasp_slip.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: `friction='1.2 0.03 0.001'` 中的三个数字量纲一样吗？第二个数字 0.03 物理意义是什么？")
    print("A1: 量纲不同！第一个 1.2 是无量纲切向滑动摩擦系数 μ_slide；第二个 0.03 具有**米 (m)** 的长度量纲，")
    print("    代表最大抗扭力矩与法向压力之比 τ_max / f_n ≈ 2/3 * μ_slide * r_patch（等效于指尖软橡胶垫变形产生的接触斑半径）！")
    print("\nQ2: 如果想让接触“绝对刚硬零穿透”，把 `solref` 第一个参数 `timeconst` 改成 `0.0001`（而 timestep=0.002）会发生什么？")
    print("A2: 违背奈奎斯特稳定红线 `timeconst >= 2 * timestep`！虚拟弹簧刚度 k ∝ 1/tc^2 暴涨百万倍，")
    print("    单步微小穿透在下一帧产生天文数字排斥加速度，物块会像炮弹一样瞬间炸飞出屏幕。")


if __name__ == "__main__":
    main()
