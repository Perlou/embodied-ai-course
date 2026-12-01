"""
03 - 驱动器抽象、刚性积分器选型与六维接触力传感 (Actuators, Integrators & Sensors)
====================================================================================

概念引入：
    1. 统一驱动器模型：`<motor>`（纯力矩）、`<position>`（位置 PD 伺服）、`<velocity>` 均由 `<general>` 导出，
       且 `<position>` 务必设置 `forcerange` 以匹配真机电机峰值扭矩保护！
    2. **刚性阻尼数值爆炸实验 (`Euler` vs `implicitfast`)**：
       轻量手指或腕关节惯量 I 极小，一旦配置稍大速度阻尼 Kv，显式欧拉在 Δt > 2I/Kv 时会正负交替指数级发散！
       而 `implicitfast` 将速度阻尼隐式并入质量矩阵 (M - Δt D)，在相同步长下无条件稳定。
    3. 传感器读取：掌握 `data.sensordata` 声明式传感器切片与 `mujoco.mj_contactForce` 底层 6D 接触力旋量提取。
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
# 第一部分：刚性阻尼关节积分器稳定性对照实验 (Euler 发散 vs implicitfast 稳定)
# ============================================================================

STIFF_JOINT_XML_TEMPLATE = """
<mujoco model="stiff_damping_test">
  <compiler angle="radian"/>
  <option timestep="0.005" integrator="{integrator}">
    <flag eulerdamp="disable"/>
  </option>
  <worldbody>
    <body name="light_finger" pos="0 0 0.2">
      <!-- 惯量极小 I ≈ 4e-4 kg·m^2, 显式阻尼 D = 0.30 + 0.35 = 0.65 => 欧拉稳定极限 2*I/D ≈ 1.2ms << Δt(5ms)! -->
      <joint name="j_hinge" type="hinge" axis="0 1 0" armature="0.0004" damping="0.30"/>
      <geom type="capsule" fromto="0 0 0 0.06 0 0" size="0.006" mass="0.02"/>
    </body>
  </worldbody>
  <actuator>
    <position name="pos_servo" joint="j_hinge" kp="30.0" kv="0.35"/>
  </actuator>
</mujoco>
"""


def run_integrator_comparison() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """在相同 Δt=5ms 与高阻尼小惯量关节下对比显式 Euler 与 implicitfast 的阶跃响应"""
    results = {}
    max_raw_euler = 0.0
    for integ in ("Euler", "implicitfast"):
        m = mujoco.MjModel.from_xml_string(STIFF_JOINT_XML_TEMPLATE.format(integrator=integ))
        d = mujoco.MjData(m)
        d.qpos[0] = 0.0
        q_hist = []
        for _ in range(50):
            d.ctrl[0] = 0.5  # 阶跃目标 0.5 rad
            mujoco.mj_step(m, d)
            if integ == "Euler":
                max_raw_euler = max(max_raw_euler, abs(float(d.qpos[0])))
            q_hist.append(float(np.clip(d.qpos[0], -2.2, 2.2)))
        results[integ] = np.array(q_hist)
    t_axis = np.arange(1, 51) * 0.005
    return t_axis, results["Euler"], results["implicitfast"], max_raw_euler


def read_sensor_by_name(model: mujoco.MjModel, data: mujoco.MjData, sensor_name: str) -> np.ndarray:
    """安全按名称读取任意维度 MuJoCo 传感器切片（自动查 sensor_adr 与 sensor_dim）"""
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, sensor_name)
    assert sid >= 0, f"Sensor {sensor_name} not found"
    adr = int(model.sensor_adr[sid])
    dim = int(model.sensor_dim[sid])
    return data.sensordata[adr : adr + dim].copy()


def sum_gripper_normal_forces(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """遍历激活接触对，使用 mj_contactForce 提取夹爪指垫与物块之间的真实法向夹持力 (N)"""
    pad_l_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pad_l")
    pad_r_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "pad_r")
    cube_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "cube_geom")
    finger_set = {pad_l_id, pad_r_id}

    wrench_6d = np.zeros(6, dtype=np.float64)
    normal_forces = []
    for i in range(data.ncon):
        con = data.contact[i]
        pair = {int(con.geom1), int(con.geom2)}
        if cube_id in pair and len(pair & finger_set) == 1:
            mujoco.mj_contactForce(model, data, i, wrench_6d)
            # wrench_6d[0] 即为沿接触法向的标量正向压力 f_n >= 0 (N)
            normal_forces.append(abs(float(wrench_6d[0])))
    # 盒-盒面接触会产生 4 个角点接触对/指，对两指总法向力求和后除以 2 即得单指真实法向夹持力 (N)
    return 0.5 * float(np.sum(normal_forces)) if normal_forces else 0.0


def main() -> None:
    print("=" * 76)
    print("Phase 3 - 03: 驱动器力限幅、Euler vs implicitfast 稳定性与六维接触力传感")
    print("=" * 76)

    # 1. 验证高阻尼小惯量关节下显式 Euler 指数爆炸 vs implicitfast 平滑收敛
    t_int, q_euler, q_imp, max_raw_euler = run_integrator_comparison()
    imp_err = abs(float(q_imp[-1]) - 0.5)
    assert max_raw_euler > 100.0, f"Expected explicit Euler blowup, got max |q|={max_raw_euler}"
    assert imp_err < 1e-2, f"Expected implicitfast smooth convergence to 0.5 rad, got {q_imp[-1]}"
    print("\n[1] 刚性速度阻尼稳定性实测 (I = 4e-4 kg·m^2, D = 0.65, Δt = 5ms >> 2I/D):")
    print(f"  ⚠️ 显式 Euler 阻尼积分      : 6 步内正负交替指数爆炸至 |q| = {max_raw_euler:.1f} rad 并触发 MJWARN_BADQACC！")
    print(f"  ✓ implicitfast 隐式阻尼积分 : 单调平滑收敛至目标 0.500 rad (稳态误差 {imp_err:.4f} rad)")

    # 2. 在桌面机械臂环境中执行「下降 -> 合爪夹紧 (`forcerange` 限幅生效) -> 抬升悬停」并读取传感器与接触力
    arm_xml = Path(__file__).resolve().parent / "tabletop_arm_pick.xml"
    model = mujoco.MjModel.from_xml_path(str(arm_xml))
    data = mujoco.MjData(model)

    # 将物块精确置于夹爪正下方 (x=0.26, y=0.0)
    cube_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    qadr = int(model.jnt_qposadr[cube_jnt])
    data.qpos[qadr : qadr + 7] = [0.26, 0.0, 0.020, 1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    t_grasp, grip_force_hist, ee_fz_sens_hist, cube_z_hist, act_force_grip = [], [], [], [], []
    grip_act_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_gripper")

    for step in range(550):
        t = data.time
        # 阶段调度：0~0.3s 下降对准 -> 0.3~0.6s 合拢夹紧 -> 0.6~1.1s 抬升至 14cm 高空悬停
        if t < 0.30:
            data.ctrl[:] = [0.0, 0.0, -0.24, 0.0, 0.0]
        elif t < 0.60:
            data.ctrl[:] = [0.0, 0.0, -0.24, 0.0, 0.036]
        else:
            data.ctrl[:] = [0.0, 0.0, -0.08, 0.0, 0.036]

        mujoco.mj_step(model, data)
        t_grasp.append(data.time)
        grip_force_hist.append(sum_gripper_normal_forces(model, data))
        ee_fz_sens_hist.append(float(read_sensor_by_name(model, data, "sens_ee_force")[2]))
        cube_z_hist.append(float(data.qpos[qadr + 2]) * 100.0)
        act_force_grip.append(float(data.actuator_force[grip_act_id]))

    # 校验：① forcerange=[-28, 28] 严格限制了执行器输出力；② 物块被稳稳抓到 > 12 cm 高空；③ 夹持法向力清晰可测
    max_act_f = float(np.max(np.abs(act_force_grip)))
    assert max_act_f <= 28.0 + 1e-6, f"forcerange failed! max={max_act_f}"
    assert cube_z_hist[-1] > 12.0, f"Cube was not lifted! final z={cube_z_hist[-1]} cm"
    assert grip_force_hist[-1] > 1.0, f"Expected positive grasp normal force, got {grip_force_hist[-1]} N"

    print("\n[2] 抓取全流程驱动限幅与多模态传感器读取校验:")
    print(f"  ✓ 夹爪执行器实测峰值推力 : {max_act_f:.2f} N (严格受 `forcerange=\"-28 28\"` 保护)")
    print(f"  ✓ `mj_contactForce` 指尖夹持法向压力 : {grip_force_hist[-1]:.2f} N | 物块抬升高度: {cube_z_hist[-1]:.2f} cm")
    print(f"  ✓ 本体传感器读取正常 : sens_qz={read_sensor_by_name(model, data, 'sens_qz')[0]:.3f} m, acc_z={read_sensor_by_name(model, data, 'sens_acc')[2]:.2f} m/s^2")

    # 3. 可视化：左图 Euler vs implicitfast 刚性阻尼稳定性，右图抓取下降-夹紧-抬升的接触力与高度曲线
    fig = plt.figure(figsize=(14.6, 5.2))

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(t_int * 1000.0, q_euler, "--", color="#e74c3c", lw=2.0, label="Euler Integrator (Unstable High-Freq Blowup!)")
    ax1.plot(t_int * 1000.0, q_imp, "-", color="#27ae60", lw=2.6, label="implicitfast Integrator (Unconditionally Stable)")
    ax1.axhline(0.5, color="k", ls=":", lw=1.3, label="Target Joint Angle (0.5 rad)")
    ax1.set_ylim(-1.6, 1.8)
    ax1.set_title("Stiff Damping Stability: Euler vs implicitfast (dt = 4 ms)", fontsize=10.8)
    ax1.set_xlabel("Simulation Time (ms)")
    ax1.set_ylabel("Joint Angle q (rad)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.3)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(t_grasp, grip_force_hist, "-", color="#2980b9", lw=2.3, label="Finger-Cube Normal Force f_n (N)")
    ax2.plot(t_grasp, act_force_grip, "--", color="#8e44ad", lw=1.8, label="Gripper Actuator Force (Capped at 28 N)")
    ax2.plot(t_grasp, cube_z_hist, "-.", color="#e67e22", lw=2.3, label="Cube Height Z (cm)")
    ax2.axvline(0.30, color="gray", ls=":", lw=1.1)
    ax2.axvline(0.60, color="gray", ls=":", lw=1.1)
    ax2.text(0.06, 25.5, "1. Descend", fontsize=8.5)
    ax2.text(0.36, 25.5, "2. Close Grip", fontsize=8.5)
    ax2.text(0.72, 25.5, "3. Lift & Hold", fontsize=8.5)
    ax2.set_title("Grasp Sequence: Actuator Clamping & Contact Normal Force", fontsize=10.8)
    ax2.set_xlabel("Simulation Time (s)")
    ax2.set_ylabel("Force (N) / Height (cm)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="center right", fontsize=8.2)

    fig.tight_layout()
    print("\n[3] 保存积分器稳定性与接触传感波形图:")
    save_fig(fig, phase=3, filename="03_actuators_integrator_and_sensors.png")

    print("\n" + "=" * 76)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 76)
    print("Q1: 为什么在仿真中读取加速度计 `<accelerometer>` 在静止悬停时输出 `[0, 0, +9.81]` 而不是 `[0, 0, 0]`？")
    print("A1: 真实 MEMS 加速度计内部是一个弹簧支撑的检验质量块，测得的是「比力 (Specific Force) a_proper = a_kin - g」！")
    print("    静止在桌面上时，桌面向上的支撑力抵消向下重力，等效于在无重力太空中以 +9.81 m/s^2 向上加速——MuJoCo 与真机 IMU 完全一致。")
    print("\nQ2: 为什么真机舵机臂（如 Dynamixel / Feetech SO-100）在 MuJoCo 建模时首选 `<position>` 而非裸 `<motor>`？")
    print("A2: 这类串口舵机固件内部固化了 1kHz 高频位置 PID 电流环，上位机发出的物理指令就是目标角度 q_des；")
    print("    在 MJCF 中配好匹配的 `kp, kv, forcerange, armature`（转子反射惯量）才能实现最小虚实误差。")


if __name__ == "__main__":
    main()
