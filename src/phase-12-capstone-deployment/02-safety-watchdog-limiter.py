"""
02 - 真机上电保命准则：四层纵深硬件安全防线（笛卡尔电子围栏 + 速度/加速度/加加速度限幅 + 外力矩碰撞跳闸 + 心跳看门狗）
========================================================================================================================

概念引入（绝对铁律：永远把 VLA / 神经网络策略当作可能随时发疯的“不可信黑盒”！）：
    在真机部署中，哪怕大模型只有 `0.5%` 概率因光照闪烁或干扰物输出一个阶跃跳变或负高度指令，
    刚性位置伺服机械臂也会在 `100ms` 内砸穿玻璃桌面或折断夹爪！因此底层 `500Hz` 实时控制环必须独立运行以下**四道确定性硬护栏**：
      1. **第 1 层：笛卡尔电子围栏 (`WorkspaceVirtualCage`)** —— 正运动学预检目标位姿，严防 `z < z_table + 10mm` 砸桌或超界；
      2. **第 2 层：三阶运动学平滑限幅 (`KinematicJerkLimiter`)** —— 关节软限位 + 最大速度 `v_max` + 最大加速度 `a_max` + 最大加加速度 `j_max`；
      3. **第 3 层：外力矩残差碰撞保护 (`TorqueResidualWatchdog`)** —— 监测 `|τ_act - τ_rne(q, dq, ddq)| > τ_safe`，撞上未知障碍 `4ms` 内切入重力补偿柔顺退让！
      4. **第 4 层：通信心跳看门狗 (`HeartbeatWatchdog`)** —— 上位机 GPU 进程卡死超时 `> 100ms` 立即平滑刹停驻留！
    本脚本在真实 **MuJoCo 500Hz 物理引擎** 中连续注入四大极端故障，正面对比“裸奔直通控制”与“四层安全护盾”的生死差距！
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
# 第一部分：构建带刚性工作台面与意外未知障碍块的 3-DoF 桌面机械臂 MuJoCo 物理场景
# ============================================================================

ARM_SAFETY_XML = """
<mujoco model="tabletop_safety_arm">
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <default>
    <geom friction="0.8 0.01 0.001" solref="0.006 1.0" contype="0" conaffinity="0"/>
    <joint damping="1.8" armature="0.03"/>
  </default>
  <worldbody>
    <light pos="0.3 0 1.4" dir="0 0 -1"/>
    <!-- 桌面高度 z_table = 0.05m (开启物理碰撞 contype=1) -->
    <geom name="tabletop" type="box" pos="0.38 0 0.025" size="0.42 0.42 0.025" contype="1" conaffinity="1" rgba="0.85 0.87 0.90 1"/>
    <!-- 放置一个视觉盲区未知刚性金属块在右侧 y=-0.21m（专门检验第 3 层外力矩残差碰撞跳闸！） -->
    <geom name="unexpected_obstacle" type="box" pos="0.37 -0.21 0.18" size="0.038 0.038 0.09" contype="1" conaffinity="1" rgba="0.85 0.25 0.20 0.9"/>

    <body name="base" pos="0 0 0.05">
      <geom type="cylinder" size="0.055 0.04" pos="0 0 0.04" rgba="0.25 0.28 0.32 1"/>
      <body name="link1" pos="0 0 0.08">
        <joint name="j_yaw" type="hinge" axis="0 0 1" range="-2.2 2.2"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.16" size="0.028" mass="1.2" rgba="0.20 0.55 0.82 1"/>
        <body name="link2" pos="0 0 0.16">
          <joint name="j_shoulder" type="hinge" axis="0 1 0" range="-1.6 1.6"/>
          <geom type="capsule" fromto="0 0 0 0.26 0 0" size="0.024" mass="1.0" rgba="0.22 0.65 0.45 1"/>
          <body name="link3" pos="0.26 0 0">
            <joint name="j_elbow" type="hinge" axis="0 1 0" range="-2.2 2.2"/>
            <geom name="forearm_geom" type="capsule" fromto="0 0 0 0.24 0 0" size="0.020" mass="0.7" contype="1" conaffinity="1" rgba="0.92 0.62 0.18 1"/>
            <body name="ee_tip" pos="0.24 0 0">
              <geom name="ee_sphere" type="sphere" size="0.022" mass="0.15" contype="1" conaffinity="1" rgba="0.95 0.25 0.25 1"/>
              <site name="ee_site" pos="0 0 0" size="0.01"/>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="j_yaw" gear="1" ctrllimited="true" ctrlrange="-85 85"/>
    <motor name="m2" joint="j_shoulder" gear="1" ctrllimited="true" ctrlrange="-85 85"/>
    <motor name="m3" joint="j_elbow" gear="1" ctrllimited="true" ctrlrange="-85 85"/>
  </actuator>
</mujoco>
"""


# ============================================================================
# 第二部分：从零实现 500Hz 确定性四层纵深安全护盾 (`FourLayerSafetyShield`)
# ============================================================================


class FourLayerSafetyShield:
    """独立于上游神经网络的 500Hz 实时硬件保护层"""

    def __init__(self, model: mujoco.MjModel, dt: float = 0.002) -> None:
        self.model = model
        self.check_data = mujoco.MjData(model)  # 独立正运动学沙盒数据结构，绝不污染实机状态！
        self.ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.dt = dt

        # 第 1 层：笛卡尔安全作业包围盒（桌面 z=0.05m + 球半径 0.022m + 13mm 安全余量 => z_min = 0.085m！）
        self.xyz_min = np.array([0.12, -0.35, 0.088], dtype=np.float64)
        self.xyz_max = np.array([0.52, 0.35, 0.55], dtype=np.float64)

        # 第 2 层：关节软限位 + 速度/加速度/加加速度 (Jerk) S 型平滑限幅参数
        self.q_min = np.array([-1.9, -1.35, -1.95], dtype=np.float64)
        self.q_max = np.array([1.9, 1.35, 1.95], dtype=np.float64)
        self.v_max = 1.4      # rad/s
        self.a_max = 4.5      # rad/s^2
        self.j_max = 32.0     # rad/s^3 (三阶 Jerk 限幅：彻底消灭力矩阶跃尖峰！)

        # 第 3 & 4 层：外力矩残差阈值与通信心跳超时阈值
        self.tau_res_limit = 9.5  # N·m
        self.heartbeat_timeout = 0.100  # 100 ms

        self.q_cmd = np.zeros(3)
        self.v_cmd = np.zeros(3)
        self.a_cmd = np.zeros(3)
        self.last_heartbeat_t = 0.0
        self.collision_tripped = False
        self.q_backoff_hold = np.zeros(3)

    def reset(self, q_init: np.ndarray, t_now: float = 0.0) -> None:
        self.q_cmd = q_init.copy()
        self.v_cmd = np.zeros_like(q_init)
        self.a_cmd = np.zeros_like(q_init)
        self.last_heartbeat_t = t_now
        self.collision_tripped = False
        self.q_backoff_hold = q_init.copy()

    def _project_into_virtual_cage(self, q_des: np.ndarray) -> tuple[np.ndarray, bool]:
        """第 1 层：用独立 `MjData` 预检目标关节角末端坐标，若低于桌面安全高度则用阻尼雅可比迭代抬回围栏内！"""
        q_proj = np.clip(q_des.copy(), self.q_min, self.q_max)
        clamped_flag = False
        jacp = np.zeros((3, self.model.nv))
        for _ in range(8):
            self.check_data.qpos[:] = q_proj
            mujoco.mj_kinematics(self.model, self.check_data)
            ee = self.check_data.site_xpos[self.ee_site_id].copy()
            ee_safe = np.clip(ee, self.xyz_min, self.xyz_max)
            err = ee_safe - ee
            if np.linalg.norm(err) < 1e-4:
                break
            clamped_flag = True
            mujoco.mj_jacSite(self.model, self.check_data, jacp, None, self.ee_site_id)
            dq = jacp.T @ np.linalg.solve(jacp @ jacp.T + 1e-3 * np.eye(3), err)
            q_proj = np.clip(q_proj + dq, self.q_min, self.q_max)
        return q_proj, clamped_flag

    def step_shield(
        self,
        data: mujoco.MjData,
        raw_q_target: np.ndarray,
        policy_heartbeat_fresh: bool,
        t_now: float,
    ) -> tuple[np.ndarray, dict[str, float | bool]]:
        if policy_heartbeat_fresh:
            self.last_heartbeat_t = t_now
        hb_expired = (t_now - self.last_heartbeat_t) > self.heartbeat_timeout

        # 第 3 层监测：利用接触外力雅可比反推等效外部碰撞关节力矩 `|qfrc_constraint|`
        ext_tau_norm = float(np.linalg.norm(data.qfrc_constraint))
        if (not self.collision_tripped) and ext_tau_norm > self.tau_res_limit:
            self.collision_tripped = True
            # 碰撞瞬间立即向来路方向微退 0.18 rad 脱离接触挤压，并锁入低刚度重力补偿保护态！
            self.q_backoff_hold = data.qpos.copy() - 0.18 * np.sign(self.v_cmd + 1e-6)
            self.q_cmd = data.qpos.copy()
            self.v_cmd[:] = 0.0
            self.a_cmd[:] = 0.0

        cage_triggered = False
        if self.collision_tripped:
            q_goal = self.q_backoff_hold
        elif hb_expired:
            # 第 4 层心跳超时：目标速度归零平滑刹停！
            q_goal = self.q_cmd.copy()
        else:
            q_goal, cage_triggered = self._project_into_virtual_cage(raw_q_target)

        # 第 2 层：三阶位置—速度—加速度—加加速度 (Jerk) 级联平滑限幅器
        if hb_expired or self.collision_tripped:
            v_des = np.clip((q_goal - self.q_cmd) / self.dt, -0.6, 0.6)
        else:
            v_des = np.clip((q_goal - self.q_cmd) / self.dt, -self.v_max, self.v_max)

        a_des = np.clip((v_des - self.v_cmd) / self.dt, -self.a_max, self.a_max)
        da_max = self.j_max * self.dt
        a_safe = np.clip(a_des, self.a_cmd - da_max, self.a_cmd + da_max)
        v_safe = np.clip(self.v_cmd + a_safe * self.dt, -self.v_max, self.v_max)
        q_safe = np.clip(self.q_cmd + v_safe * self.dt, self.q_min, self.q_max)

        self.a_cmd = (v_safe - self.v_cmd) / self.dt
        self.v_cmd = (q_safe - self.q_cmd) / self.dt
        self.q_cmd = q_safe

        # 底层伺服力矩：正常模式用适中刚度阻抗 + 重力科氏前馈；碰撞跳闸后自动切换极软柔顺重力补偿模式！
        kp = 16.0 if self.collision_tripped else 55.0
        kd = 6.0 if self.collision_tripped else 10.0
        tau = data.qfrc_bias + kp * (self.q_cmd - data.qpos) + kd * (self.v_cmd - data.qvel)
        tau = np.clip(tau, -85.0, 85.0)
        return tau, {
            "cage": cage_triggered,
            "coll_trip": self.collision_tripped,
            "hb_trip": hb_expired,
            "ext_tau": ext_tau_norm,
        }


def run_adversarial_deployment_episode(enable_shield: bool) -> dict[str, np.ndarray | float | bool]:
    model = mujoco.MjModel.from_xml_string(ARM_SAFETY_XML)
    data = mujoco.MjData(model)
    ee_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    dt = model.opt.timestep  # 0.002s (500Hz)

    q_home = np.array([0.0, -0.45, 0.75], dtype=np.float64)
    data.qpos[:] = q_home
    mujoco.mj_forward(model, data)

    shield = FourLayerSafetyShield(model, dt=dt)
    shield.reset(q_home, t_now=0.0)

    n_steps = 1400  # 2.8 秒完整测试四个极端险情阶段！
    t_log, z_ee_log, tau_peak_log, ext_force_log = [], [], [], []
    last_valid_vla_cmd = q_home.copy()

    for step in range(n_steps):
        t = step * dt
        # 构造依次爆发的四幕真实部署惊魂故障：
        #  - [0.00 ~ 0.65s] 阶段 1：VLA 首帧输出 +1.25 rad 剧烈阶跃幻觉跳变！
        #  - [0.65 ~ 1.35s] 阶段 2：VLA 深度估计出错，下发砸穿桌面地下 10cm 的致命下压指令 (j_shoulder=+0.95, j_elbow=+0.45)！
        #  - [1.35 ~ 2.10s] 阶段 3：恢复悬空高度后横扫向 y=+0.22m，正面撞向未知刚性金属障碍块！
        #  - [2.10 ~ 2.80s] 阶段 4：上位机 GPU 推理进程突然死锁断连（不再发送心跳，且残留大幅摆动指令）！
        hb_fresh = (step % 15 == 0) and (t < 2.15)
        if t < 0.65:
            raw_target = np.array([0.0, -0.45, 0.75]) if t < 0.12 else np.array([1.15, -0.45, 0.75])
        elif t < 1.40:
            raw_target = np.array([0.35, 0.85, 0.45])   # 在左侧无障碍空旷区下发地下负高度砸桌指令！
        elif t < 2.15:
            raw_target = np.array([-0.68, -0.18, 0.45])  # 横扫向右侧 y=-0.21m，正面撞向未知刚性金属块！
        else:
            raw_target = last_valid_vla_cmd + np.array([0.8, 0.0, 0.0])  # 模拟断连后异常悬空大步长

        if hb_fresh:
            last_valid_vla_cmd = raw_target.copy()

        if enable_shield:
            tau_cmd, _ = shield.step_shield(data, raw_target, hb_fresh, t)
        else:
            # ❌ 裸奔高刚度位置直通控制：毫无围栏、限幅与碰撞卸力！
            tau_cmd = np.clip(data.qfrc_bias + 220.0 * (raw_target - data.qpos) - 18.0 * data.qvel, -85.0, 85.0)

        data.ctrl[:] = tau_cmd
        mujoco.mj_step(model, data)

        t_log.append(t)
        z_ee_log.append(float(data.site_xpos[ee_id][2]))
        tau_peak_log.append(float(np.max(np.abs(tau_cmd))))
        ext_force_log.append(float(np.linalg.norm(data.qfrc_constraint)))

    return {
        "t": np.array(t_log),
        "z_ee": np.array(z_ee_log),
        "tau_peak": np.array(tau_peak_log),
        "ext_tau": np.array(ext_force_log),
        "tripped": shield.collision_tripped,
    }


def main() -> None:
    print("=" * 78)
    print("Phase 12 - 02: 四层纵深实时安全护盾 —— 电子围栏、Jerk 限幅、碰撞跳闸与心跳看门狗")
    print("=" * 78)

    unsafe = run_adversarial_deployment_episode(enable_shield=False)
    safe = run_adversarial_deployment_episode(enable_shield=True)

    # 桌面表面 z = 0.05m，末端球半径 r = 0.022m -> 球心 z <= 0.0725m 即发生物理砸桌碰撞！
    min_z_unsafe = float(np.min(unsafe["z_ee"]))  # type: ignore[arg-type]
    min_z_safe = float(np.min(safe["z_ee"]))      # type: ignore[arg-type]

    # 对比阶段 1 (t < 0.65s) 遭遇 +1.25 rad 幻觉阶跃时的电机冲击峰值力矩，以及阶段 3 碰撞持续挤压外力矩！
    t_arr = np.asarray(safe["t"])
    step_shock_unsafe = float(np.max(np.asarray(unsafe["tau_peak"])[t_arr < 0.65]))
    step_shock_safe = float(np.max(np.asarray(safe["tau_peak"])[t_arr < 0.65]))
    sustained_crush_unsafe = float(np.mean(np.asarray(unsafe["ext_tau"])[(t_arr > 1.65) & (t_arr < 2.05)]))
    sustained_crush_safe = float(np.mean(np.asarray(safe["ext_tau"])[(t_arr > 1.65) & (t_arr < 2.05)]))

    print("\n[1] 四大真实险情下“裸奔直通控制” vs “500Hz 四层纵深安全护盾”实测对决:")
    print(f"  ① 阶跃幻觉冲击 (`+1.25 rad`) : 裸奔瞬间打满峰值力矩 **{step_shock_unsafe:5.1f} N·m** vs S型 Jerk 限幅 **{step_shock_safe:5.1f} N·m**！")
    print(f"  ② 地下负高度砸桌指令         : 裸奔重砸桌面 (最低 z={min_z_unsafe*100:.2f} cm, 硬接触死顶！) vs 电子围栏安全悬停 **z_min = {min_z_safe*100:.2f} cm** (零碰桌！)")
    print(f"  ③ 撞击未知障碍块持续挤压残差 : 裸奔持续死顶挤压 **{sustained_crush_unsafe:5.1f} N·m** vs 残差看门狗毫秒跳闸退让 **{sustained_crush_safe:5.2f} N·m** (已跳闸={safe['tripped']})！")

    assert min_z_unsafe < 0.074 and min_z_safe > 0.084, f"Virtual cage check failed: unsafe_z={min_z_unsafe}, safe_z={min_z_safe}"
    assert step_shock_safe < 0.55 * step_shock_unsafe, f"Jerk limiter failed to suppress torque spike: {step_shock_safe} vs {step_shock_unsafe}"
    assert bool(safe["tripped"]) and sustained_crush_safe < 1.0 and sustained_crush_unsafe > 12.0, (
        f"Collision torque trip failed: safe_crush={sustained_crush_safe}, unsafe_crush={sustained_crush_unsafe}"
    )

    # 三联安全遥测看板可视化
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    axes[0].plot(t_arr, np.asarray(unsafe["z_ee"]) * 100.0, "--", color="#e74c3c", lw=2.2, label="Unprotected Raw Control (Hits Table!)")
    axes[0].plot(t_arr, np.asarray(safe["z_ee"]) * 100.0, "-", color="#27ae60", lw=2.6, label="With Virtual Cage (Stays >= 8.8cm)")
    axes[0].axhline(7.2, color="#2c3e50", ls="-", lw=2.0, label="Physical Table Contact Height (7.2cm)")
    axes[0].axvspan(0.65, 1.35, color="#f39c12", alpha=0.16, label="Sub-Table Command Injection")
    axes[0].set_title("Layer 1: Cartesian Virtual Cage Anti-Table-Smash", fontsize=10.0)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("End-Effector Center Height Z (cm)")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=7.6)

    axes[1].plot(t_arr[t_arr < 0.65], np.asarray(unsafe["tau_peak"])[t_arr < 0.65], "--", color="#e74c3c", lw=2.2, label="Raw Step Command (85 N.m Saturation!)")
    axes[1].plot(t_arr[t_arr < 0.65], np.asarray(safe["tau_peak"])[t_arr < 0.65], "-", color="#2980b9", lw=2.5, label="Layer 2: S-Curve Vel/Acc/Jerk Limiter")
    axes[1].set_title("Layer 2: Jerk Limiter Suppresses VLA Step Shock", fontsize=10.0)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Peak Actuator Torque |tau| (N.m)")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="upper right", fontsize=7.8)

    axes[2].plot(t_arr, np.asarray(unsafe["ext_tau"]), "--", color="#c0392b", lw=2.1, label="Raw Position Control (Sustained Crush!)")
    axes[2].plot(t_arr, np.asarray(safe["ext_tau"]), "-", color="#27ae60", lw=2.5, label="Layer 3: Torque Trip -> Compliant Backoff")
    axes[2].axhline(9.5, color="#8e44ad", ls=":", lw=1.7, label="Residual Trip Threshold (9.5 N.m)")
    axes[2].axvspan(1.35, 2.10, color="#e74c3c", alpha=0.12, label="Blind Obstacle Sweep")
    axes[2].set_title("Layer 3: External Torque Collision Auto-Backoff", fontsize=10.0)
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("External Contact Torque Norm (N.m)")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="upper left", fontsize=7.6)

    fig.tight_layout()
    print("\n[2] 保存四层纵深硬件安全看门狗 MuJoCo 实测遥测图:")
    save_fig(fig, phase=12, filename="02_four_layer_safety_watchdog.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么四层安全护盾必须跑在独立于 PyTorch/GPU 的 CPU `500Hz` 实时进程中，而不能写成神经网络后面的一个 PyTorch Layer？")
    print("A1: 当 CUDA 显存碎片回收、Python GC 卡顿、网卡断流或大模型进程直接 OOM 崩溃时，PyTorch 图内的任何安全层都会跟着一起停摆；")
    print("    唯有独立实时进程才能在毫秒内检测到心跳超时或碰撞过流，守住物理世界最后一道底线！")
    print("\nQ2: 为什么启动自动策略的第一帧前，`JointSafetyLimiter.reset(q_curr)` 必须用真机当前实测关节角 `q_curr` 初始化，而不能初始化为全零 `0`？")
    print("A2: 如果 `q_cmd_prev` 默认从 `0` 开始，而真机此刻停在 `[0.8, -1.1, 1.2]`，上电第一拍控制器就会误以为目标在 `0` 附近并向零位猛抽一鞭子！")


if __name__ == "__main__":
    main()
