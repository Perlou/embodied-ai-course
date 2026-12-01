"""
02 - MJCF 机器人场景建模：对称夹爪耦合、碰撞位掩码与凹体凸包陷阱实证
========================================================================

概念引入：
    从零构建高质量机器人操作 MJCF 场景有三大核心工程规范：
      1. `<equality><joint .../>` 对称耦合：仅用 1 个执行器同步控制平行夹爪左右两指镜像开合；
      2. `contype` / `conaffinity` 位掩码：将高模视觉外观与轻量碰撞原语彻底隔离，过滤无效内耗碰撞；
      3. **凹体网格凸包大坑 (Convex Hull Trap)**：MuJoCo 对单个 `<mesh>` 碰撞体默认强转三维凸包！
         如果你把一个凹形的收纳盒/碗直接当单个 `<mesh>` 塞进场景，物块会诡异地悬空浮在盒口“隐形盖板”上！
         正确做法是将凹容器分解为多个凸几何体组合（如 1 底板 + 4 侧壁，或离线使用 CoACD 凸分解）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mujoco
import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：构造对照实验 XML —— 单个凹网格自动变凸包封口 vs 5 块凸原语分解开腔容器
# ============================================================================

CONCAVE_TRAP_XML = """
<mujoco model="concave_hull_vs_decomposed">
  <compiler angle="radian"/>
  <option timestep="0.002" integrator="implicitfast"/>

  <asset>
    <!-- 定义一个凹槽 U 型盒的顶点集：底部四角 + 顶部外围四角 + 顶部内腔下凹四角 -->
    <!-- 注意：MuJoCo 对单个 mesh 计算凸包后，内部凹陷点全部被外包络面吞没，盒口被彻底封死！ -->
    <mesh name="bowl_single_mesh" vertex="
      -0.07 -0.07 0.00   0.07 -0.07 0.00   0.07  0.07 0.00  -0.07  0.07 0.00
      -0.07 -0.07 0.09   0.07 -0.07 0.09   0.07  0.07 0.09  -0.07  0.07 0.09
      -0.05 -0.05 0.015  0.05 -0.05 0.015  0.05  0.05 0.015 -0.05  0.05 0.015
    "/>
  </asset>

  <worldbody>
    <geom name="ground" type="plane" size="0.6 0.6 0.01"/>

    <!-- 左侧反例 (x = -0.18)：直接用单个 <mesh> 做碰撞体 -> 凸包隐形盖板封死盒口！ -->
    <body name="bad_hull_bin" pos="-0.18 0 0">
      <geom name="bad_bin_geom" type="mesh" mesh="bowl_single_mesh" rgba="0.85 0.3 0.3 0.5"/>
    </body>
    <body name="cube_on_bad_bin" pos="-0.18 0 0.16">
      <freejoint name="jnt_cube_bad"/>
      <geom type="box" size="0.022 0.022 0.022" mass="0.08"/>
    </body>

    <!-- 右侧正例 (x = +0.18)：由 1 块底板 + 4 块凸薄壁拼装（等价于 CoACD 凸分解） -> 真实中空内腔！ -->
    <body name="good_decomposed_bin" pos="0.18 0 0">
      <geom name="floor_wall" type="box" pos="0 0 0.008" size="0.07 0.07 0.008"/>
      <geom name="wall_px" type="box" pos="0.062 0 0.048" size="0.008 0.07 0.042"/>
      <geom name="wall_nx" type="box" pos="-0.062 0 0.048" size="0.008 0.07 0.042"/>
      <geom name="wall_py" type="box" pos="0 0.062 0.048" size="0.054 0.008 0.042"/>
      <geom name="wall_ny" type="box" pos="0 -0.062 0.048" size="0.054 0.008 0.042"/>
      <!-- 附加一个纯视觉装饰圈 (contype=0 conaffinity=0)，验证不干扰物块下落！ -->
      <geom name="visual_lid_ring" type="cylinder" pos="0 0 0.11" size="0.06 0.004" contype="0" conaffinity="0" rgba="0.2 0.7 0.9 0.3"/>
    </body>
    <body name="cube_in_good_bin" pos="0.18 0 0.16">
      <freejoint name="jnt_cube_good"/>
      <geom type="box" size="0.022 0.022 0.022" mass="0.08"/>
    </body>
  </worldbody>
</mujoco>
"""


def main() -> None:
    print("=" * 76)
    print("Phase 3 - 02: MJCF 建模精髓 —— 夹爪等式耦合、位掩码过滤与凹体凸包大坑实证")
    print("=" * 76)

    # 1. 验证 tabletop_arm_pick.xml 中的平行夹爪对称耦合与视觉几何零碰撞干扰
    arm_xml = Path(__file__).resolve().parent / "tabletop_arm_pick.xml"
    m_arm = mujoco.MjModel.from_xml_path(str(arm_xml))
    d_arm = mujoco.MjData(m_arm)

    j_fl = int(m_arm.jnt_qposadr[mujoco.mj_name2id(m_arm, mujoco.mjtObj.mjOBJ_JOINT, "finger_l")])
    j_fr = int(m_arm.jnt_qposadr[mujoco.mj_name2id(m_arm, mujoco.mjtObj.mjOBJ_JOINT, "finger_r")])
    act_grip = mujoco.mj_name2id(m_arm, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gripper")

    grip_trace_l, grip_trace_r, grip_cmd_trace = [], [], []
    for step in range(250):
        # 正弦开合夹爪控制信号 (0 -> 34mm -> 5mm)
        cmd = 0.018 + 0.015 * np.sin(2.0 * np.pi * step / 200.0)
        d_arm.ctrl[act_grip] = cmd
        mujoco.mj_step(m_arm, d_arm)
        grip_cmd_trace.append(cmd * 1000.0)
        grip_trace_l.append(float(d_arm.qpos[j_fl]) * 1000.0)
        grip_trace_r.append(float(d_arm.qpos[j_fr]) * 1000.0)

    sym_err_mm = float(np.max(np.abs(np.array(grip_trace_l) - np.array(grip_trace_r))))
    assert sym_err_mm < 0.20, f"Gripper equality constraint drift too large: {sym_err_mm} mm"
    print("\n[1] 平行二指夹爪 `<equality>` 对称联动校验:")
    print(f"  ✓ 仅用 1 个执行器驱动左指，右指自动同步跟随，全程左右对称误差 < {sym_err_mm:.4f} mm")

    # 2. 运行凹体容器落块对照实验：单 Mesh 凸包封口 vs 凸分解容器 + 零碰撞视觉环穿透验证
    m_bin = mujoco.MjModel.from_xml_string(CONCAVE_TRAP_XML)
    d_bin = mujoco.MjData(m_bin)

    adr_bad = int(m_bin.jnt_qposadr[mujoco.mj_name2id(m_bin, mujoco.mjtObj.mjOBJ_JOINT, "jnt_cube_bad")])
    adr_good = int(m_bin.jnt_qposadr[mujoco.mj_name2id(m_bin, mujoco.mjtObj.mjOBJ_JOINT, "jnt_cube_good")])

    z_bad_hist, z_good_hist, t_hist = [], [], []
    for k in range(300):
        mujoco.mj_step(m_bin, d_bin)
        t_hist.append(d_bin.time)
        z_bad_hist.append(float(d_bin.qpos[adr_bad + 2]) * 100.0)
        z_good_hist.append(float(d_bin.qpos[adr_good + 2]) * 100.0)

    # 盒顶高度 9.0cm + 物块半高 2.2cm = 11.2cm（浮在盒口！）
    # 盒内底板顶面 1.6cm + 物块半高 2.2cm = 3.8cm（稳稳落入盒底，且无视 z=11cm 处的 contype=0 视觉环！）
    assert abs(z_bad_hist[-1] - 11.2) < 0.3, f"Unexpected bad bin cube height: {z_bad_hist[-1]} cm"
    assert abs(z_good_hist[-1] - 3.8) < 0.3, f"Unexpected good bin cube height: {z_good_hist[-1]} cm"

    print("\n[2] 凹体容器碰撞对照实验 (盒壁高 9.0 cm, 内底高 1.6 cm, 物块半高 2.2 cm):")
    print(f"  ⚠️ 反例 (单 <mesh> 未做凸分解): 物块最终停在 Z = {z_bad_hist[-1]:.2f} cm —— 悬空浮在 9cm 盒口隐形凸包盖板上！")
    print(f"  ✓ 正例 (5 块凸原语分解 + contype=0 装饰环): 物块穿过视觉环直落盒底 Z = {z_good_hist[-1]:.2f} cm！")

    # 3. 可视化：左图凹槽凸包封口 vs 凸分解下落高度曲线，右图夹爪单驱动器双指对称开合曲线
    fig = plt.figure(figsize=(14.2, 5.2))

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(t_hist, z_bad_hist, "--", color="#e74c3c", lw=2.5, label="Single Concave <mesh> (Blocked at Rim Z=11.2cm!)")
    ax1.plot(t_hist, z_good_hist, "-", color="#27ae60", lw=2.6, label="Convex-Decomposed Bin (Settles Inside Z=3.8cm)")
    ax1.axhline(9.0, color="#c0392b", ls=":", lw=1.3, label="Bin Rim Height (9.0 cm, Hull Lid)")
    ax1.axhline(1.6, color="#16a085", ls=":", lw=1.3, label="Bin Inner Floor Height (1.6 cm)")
    ax1.set_title("Convex Hull Trap vs Convex Decomposition (Drop Test)", fontsize=11)
    ax1.set_xlabel("Simulation Time (s)")
    ax1.set_ylabel("Cube Center Height Z (cm)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.3)

    ax2 = fig.add_subplot(1, 2, 2)
    t_grip = np.arange(1, 251) * m_arm.opt.timestep
    ax2.plot(t_grip, grip_cmd_trace, "k:", lw=1.6, label="Single Actuator Command (mm)")
    ax2.plot(t_grip, grip_trace_l, "-", color="#2980b9", lw=2.5, label="Left Finger Slide q_L (mm)")
    ax2.plot(t_grip, grip_trace_r, "--", color="#e67e22", lw=2.0, label="Right Finger Coupled q_R (mm)")
    ax2.set_title("Parallel Gripper Equality Coupling (1 Actuator -> 2 Symmetric Fingers)", fontsize=10.8)
    ax2.set_xlabel("Simulation Time (s)")
    ax2.set_ylabel("Finger Displacement (mm)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    print("\n[3] 保存 MJCF 凸分解对比与夹爪耦合图:")
    save_fig(fig, phase=3, filename="02_mjcf_convex_decomposition_and_arm.png")

    print("\n" + "=" * 76)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 76)
    print("Q1: 如果手里只有一个从扫描仪导出的复杂马克杯 `.obj` 网格（带杯腔与弯把手），该怎么导入 MuJoCo 才能抓杯把、往杯里倒小球？")
    print("A1: 1) 原版高清 `.obj` 挂在 `class='visual_only'` (`contype=0 conaffinity=0`) 下专门负责逼真渲染；")
    print("    2) 离线运行 `coacd -i mug.obj -o mug_parts.obj` 将其自动切分为 12~24 个凸子网格，在同一个 `<body>` 下")
    print("       批量添加碰撞 `<geom type='mesh' group='3'/>`，既保持毫秒级 GJK 凸碰撞速度，又完美还原杯腔与把手通孔！")
    print("\nQ2: 为什么相邻两个通过旋转关节相连的父子连杆默认不会在关节连接处发生自碰撞卡死？")
    print("A2: MuJoCo 引擎默认自动剔除「直接父子相连刚体 (Parent-Child Filter)」之间的碰撞对；若隔代连杆在紧凑折叠处发生")
    print("    非预期擦碰，可在 `<contact><exclude body1='...' body2='...'/></contact>` 中显式声明豁免对。")


if __name__ == "__main__":
    main()
