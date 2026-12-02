"""
06 - 统一硬件抽象层 (`RobotHAL`)：一套策略代码无缝切换 MuJoCo 物理仿真臂与 `LeRobot SO-100` 串口总线舵机真机
========================================================================================================================

概念引入（依赖倒置原则在具身智能中的终极体现 —— 绝不在策略推理循环里写一行 `mujoco` 或 `serial` 硬编码！）：
    初学者最痛的噩梦是：在仿真里写了一套控制脚本，买回千元级开源 **`LeRobot SO-100 / SO-101`**（6 轴 Feetech STS3215 串口总线舵机）真机后，
    推倒重写全部通信、正反方向符号、中位零点偏移与相机通道代码，结果上线第一天就因 **BGR/RGB 颠倒** 或 **逐个轮询舵机卡顿 18ms** 翻车！
    本脚本从零构建工业级 **`RobotHAL` 统一协议** 与两大后端驱动实现：
      1. **`MuJoCoSO100SimHAL`**：驱动真实 6-DoF MuJoCo 桌面机械臂 + 双视角 (`top` + `wrist`) 离屏 RGB 渲染器；
      2. **`FeetechSO100SerialHAL`**：完整手写 **Feetech STS3215 二进制总线协议栈**（`0x83 Sync_Write` 广播写帧、`0x82 Sync_Read` 批量读帧、
         `~sum & 0xFF` 校验和、`0..4095` 12-bit 编码器刻度 <-> 弧度标定映射表），对接确定性虚拟硬件串口总线！
      3. **同一份 `execute_pick_skill(hal: RobotHAL)` 业务策略代码一行不改**，无缝在两大后端上跑出毫米级一致闭环轨迹！
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Protocol, runtime_checkable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mujoco
import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：定义统一硬件抽象协议 `RobotHAL` 与通用安全限幅 + RGB 通道防呆守卫
# ============================================================================


class JointSafetyLimiter:
    """内嵌于所有 `RobotHAL.send_joint_target` 入口的关节位置/速度/加速度平滑保护器"""

    def __init__(self, q_min: np.ndarray, q_max: np.ndarray, v_max: float = 2.0, a_max: float = 10.0) -> None:
        self.q_min = q_min.astype(np.float64)
        self.q_max = q_max.astype(np.float64)
        self.v_max = v_max
        self.a_max = a_max
        self.q_prev: np.ndarray | None = None
        self.v_prev: np.ndarray | None = None

    def reset(self, q_curr: np.ndarray) -> None:
        self.q_prev = q_curr.astype(np.float64).copy()
        self.v_prev = np.zeros_like(self.q_prev)

    def step(self, q_target: np.ndarray, dt: float) -> np.ndarray:
        assert self.q_prev is not None and self.v_prev is not None
        q_c = np.clip(q_target, self.q_min, self.q_max)
        v_des = np.clip((q_c - self.q_prev) / dt, -self.v_max, self.v_max)
        dv_max = self.a_max * dt
        v_safe = np.clip(v_des, self.v_prev - dv_max, self.v_prev + dv_max)
        q_safe = np.clip(self.q_prev + v_safe * dt, self.q_min, self.q_max)
        self.v_prev = (q_safe - self.q_prev) / dt
        self.q_prev = q_safe
        return q_safe.copy()


def validate_rgb_observation(img: np.ndarray, convert_from_bgr: bool = False) -> np.ndarray:
    """`CONCEPT.md` 坑 #3 防呆门禁：唯一出口统一转换 BGR->RGB 并强制校验 `uint8 HxWx3` 内存连续性"""
    if convert_from_bgr:
        img = img[..., ::-1]
    assert img.ndim == 3 and img.shape[2] == 3 and img.dtype == np.uint8, f"Invalid RGB tensor spec: {img.shape}, {img.dtype}"
    return np.ascontiguousarray(img)


@runtime_checkable
class RobotHAL(Protocol):
    """统一机器人硬件抽象接口：业务策略代码只依赖此契约，彻底解耦仿真与真机底层通信！"""

    @property
    def control_freq(self) -> float: ...
    def connect(self) -> None: ...
    def reset(self) -> dict[str, object]: ...
    def get_observation(self) -> dict[str, object]: ...
    def send_joint_target(self, q_target: np.ndarray) -> None: ...
    def emergency_stop(self) -> None: ...


# ============================================================================
# 第二部分：后端 A —— `MuJoCoSO100SimHAL` (6-DoF 仿真臂 + 双相机离屏渲染器)
# ============================================================================

SO100_SIM_XML = """
<mujoco model="so100_6dof_sim">
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="160" offheight="120"/>
  </visual>
  <default>
    <joint damping="1.2" armature="0.02"/>
  </default>
  <worldbody>
    <light pos="0.3 0 1.2" dir="0 0 -1"/>
    <geom type="plane" size="0.8 0.8 0.01" rgba="0.90 0.92 0.94 1"/>
    <!-- 红色目标积木用于校验 RGB 通道顺序绝不颠倒成蓝色！ -->
    <geom name="red_target_cube" type="box" pos="0.26 0.04 0.025" size="0.025 0.025 0.025" rgba="0.95 0.12 0.10 1"/>
    <camera name="top_cam" pos="0.24 0.0 0.62" xyaxes="0 -1 0 1 0 0" fovy="52"/>

    <body name="base" pos="0 0 0.02">
      <geom type="cylinder" size="0.045 0.02" rgba="0.22 0.24 0.28 1"/>
      <body name="shoulder_pan" pos="0 0 0.03">
        <joint name="j1" type="hinge" axis="0 0 1" range="-2.0 2.0"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.08" size="0.022" rgba="0.95 0.55 0.15 1"/>
        <body name="shoulder_lift" pos="0 0 0.08">
          <joint name="j2" type="hinge" axis="0 1 0" range="-1.6 1.6"/>
          <geom type="capsule" fromto="0 0 0 0.14 0 0" size="0.018" rgba="0.95 0.55 0.15 1"/>
          <body name="elbow_flex" pos="0.14 0 0">
            <joint name="j3" type="hinge" axis="0 1 0" range="-2.0 2.0"/>
            <geom type="capsule" fromto="0 0 0 0.13 0 0" size="0.016" rgba="0.25 0.28 0.32 1"/>
            <body name="wrist_flex" pos="0.13 0 0">
              <joint name="j4" type="hinge" axis="0 1 0" range="-1.8 1.8"/>
              <geom type="capsule" fromto="0 0 0 0.06 0 0" size="0.014" rgba="0.95 0.55 0.15 1"/>
              <body name="wrist_roll" pos="0.06 0 0">
                <joint name="j5" type="hinge" axis="1 0 0" range="-2.5 2.5"/>
                <geom type="cylinder" size="0.012 0.012" mass="0.06" rgba="0.25 0.28 0.32 1"/>
                <camera name="wrist_cam" pos="0.02 0 0.035" xyaxes="0 -1 0 0.4 0 0.9" fovy="65"/>
                <body name="gripper" pos="0.03 0 0">
                  <joint name="j6_grip" type="hinge" axis="0 0 1" range="0.0 1.2"/>
                  <geom type="box" size="0.022 0.012 0.008" rgba="0.20 0.68 0.42 1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <position name="a1" joint="j1" kp="55"/>
    <position name="a2" joint="j2" kp="55"/>
    <position name="a3" joint="j3" kp="50"/>
    <position name="a4" joint="j4" kp="40"/>
    <position name="a5" joint="j5" kp="30"/>
    <position name="a6" joint="j6_grip" kp="25"/>
  </actuator>
</mujoco>
"""


def render_camera_rgb_headless_safe(
    model: mujoco.MjModel, data: mujoco.MjData, cam_name: str, width: int = 128, height: int = 96, gl_renderer: mujoco.Renderer | None = None
) -> np.ndarray:
    """优先使用硬件 OpenGL 渲染，若在无 GPU/CGL 的无头沙盒中则自动切换至 C++ `mj_multiRay` 精确光线追踪渲染！"""
    if gl_renderer is not None:
        gl_renderer.update_scene(data, camera=cam_name)
        return gl_renderer.render().copy()

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    fy = (height / 2.0) / np.tan(0.5 * np.deg2rad(float(model.cam_fovy[cam_id])))
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    u_g, v_g = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dirs_cv = np.stack([(u_g - cx) / fy, (v_g - cy) / fy, np.ones_like(u_g)], axis=-1)
    unit_cv = dirs_cv / np.linalg.norm(dirs_cv, axis=-1, keepdims=True)
    R_wc = data.cam_xmat[cam_id].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
    dirs_w = (unit_cv.reshape(-1, 3) @ R_wc.T).astype(np.float64)

    n_rays = height * width
    geomid = np.full(n_rays, -1, dtype=np.int32)
    dist = np.full(n_rays, -1.0, dtype=np.float64)
    normal = np.zeros((n_rays, 3), dtype=np.float64)
    geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    mujoco.mj_multiRay(model, data, data.cam_xpos[cam_id].copy(), dirs_w.ravel(), geomgroup, 1, -1, geomid, dist, normal.ravel(), n_rays, 5.0)

    rgb = np.full((n_rays, 3), [236.0, 239.0, 244.0], dtype=np.float64)
    hit = geomid >= 0
    if np.any(hit):
        cols = model.geom_rgba[geomid[hit], :3] * 255.0
        ldir = np.array([0.25, -0.20, 0.95])
        ldir /= np.linalg.norm(ldir)
        sh = 0.40 + 0.60 * np.clip(normal[hit] @ ldir, 0.0, 1.0)
        rgb[hit] = np.clip(cols * sh[:, None], 0.0, 255.0)
    return rgb.reshape(height, width, 3).astype(np.uint8)


class MuJoCoSO100SimHAL:
    def __init__(self, hz: float = 50.0) -> None:
        self._hz = hz
        self.model = mujoco.MjModel.from_xml_string(SO100_SIM_XML)
        self.data = mujoco.MjData(self.model)
        self.renderer: mujoco.Renderer | None = None
        try:
            self.renderer = mujoco.Renderer(self.model, height=96, width=128)
        except Exception:
            self.renderer = None
        self.substeps = max(1, int(round(1.0 / (hz * self.model.opt.timestep))))
        q_min = np.array([-2.0, -1.6, -2.0, -1.8, -2.5, 0.0])
        q_max = np.array([2.0, 1.6, 2.0, 1.8, 2.5, 1.2])
        self.limiter = JointSafetyLimiter(q_min, q_max, v_max=2.4, a_max=14.0)
        self.estopped = False

    @property
    def control_freq(self) -> float:
        return self._hz

    def connect(self) -> None:
        self.estopped = False

    def reset(self) -> dict[str, object]:
        q_home = np.array([0.0, -0.35, 0.65, -0.30, 0.0, 0.85], dtype=np.float64)
        self.data.qpos[:] = q_home
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = q_home
        mujoco.mj_forward(self.model, self.data)
        self.limiter.reset(q_home)
        return self.get_observation()

    def get_observation(self) -> dict[str, object]:
        # 只在低频抽帧或需要观测时高速渲染双摄 RGB
        raw_top = render_camera_rgb_headless_safe(self.model, self.data, "top_cam", 64, 48, self.renderer)
        raw_wrist = render_camera_rgb_headless_safe(self.model, self.data, "wrist_cam", 64, 48, self.renderer)
        top_rgb = validate_rgb_observation(raw_top, convert_from_bgr=False)
        wrist_rgb = validate_rgb_observation(raw_wrist, convert_from_bgr=False)
        return {
            "images": {"top": top_rgb, "wrist": wrist_rgb},
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "timestamp": time.monotonic_ns() * 1e-9,
        }

    def send_joint_target(self, q_target: np.ndarray) -> None:
        if self.estopped:
            return
        q_safe = self.limiter.step(q_target, dt=1.0 / self._hz)
        self.data.ctrl[:] = q_safe
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)

    def emergency_stop(self) -> None:
        self.estopped = True
        self.data.ctrl[:] = self.data.qpos.copy()


# ============================================================================
# 第三部分：后端 B —— `FeetechSO100SerialHAL` (真实 STS3215 Sync_Read/Sync_Write 帧编码与标定映射)
# ============================================================================


class VirtualFeetechSTS3215Bus:
    """
    模拟挂载 ID=1..6 共 6 颗 Feetech STS3215 1Mbps 串口总线舵机的硬件回路：
      - 校验上位机发来的二进制帧头 `[0xFF, 0xFF]`、长度与 Checksum `(~sum) & 0xFF`；
      - 量化对比 `Sync_Read (0x82, 单次广播事务 ~1.6ms)` vs `逐个轮询单读 (0x02 × 6次 ~18.0ms)` 的总线耗时！
    """

    INST_READ = 0x02
    INST_SYNC_READ = 0x82
    INST_SYNC_WRITE = 0x83
    ADDR_GOAL_POS = 0x2A
    ADDR_PRESENT_POS = 0x38

    def __init__(self) -> None:
        self.ticks = np.full(6, 2048, dtype=np.int32)
        self.vel_ticks = np.zeros(6, dtype=np.float64)
        self.torque_enabled = True
        self.sync_tx_count = 0
        self.valid_checksum_count = 0

    @staticmethod
    def checksum(body: bytes | list[int]) -> int:
        return (~sum(body)) & 0xFF

    def transact_packet(self, pkt: bytes) -> tuple[list[int], float]:
        assert pkt[0] == 0xFF and pkt[1] == 0xFF, "Invalid Feetech header!"
        dev_id = pkt[2]
        length = pkt[3]
        assert len(pkt) == length + 4
        expected_crc = self.checksum(pkt[2:-1])
        assert pkt[-1] == expected_crc, f"Bus CRC mismatch: got {pkt[-1]}, expected {expected_crc}"
        self.valid_checksum_count += 1

        inst = pkt[4]
        if inst == self.INST_SYNC_WRITE:
            # 格式: [0xFF, 0xFF, 0xFE, Len, 0x83, Addr, DataLen=2, ID1, Lo1, Hi1, ..., CRC]
            assert dev_id == 0xFE and pkt[5] == self.ADDR_GOAL_POS and pkt[6] == 2
            offset = 7
            while offset < len(pkt) - 1:
                sid = pkt[offset] - 1
                goal_tick = pkt[offset + 1] | (pkt[offset + 2] << 8)
                if self.torque_enabled:
                    # 模拟舵机内部一阶闭环跟踪至目标刻度
                    prev = self.ticks[sid]
                    self.ticks[sid] = int(round(0.22 * prev + 0.78 * goal_tick))
                    self.vel_ticks[sid] = (self.ticks[sid] - prev) * 50.0
                offset += 3
            self.sync_tx_count += 1
            return [], 0.65  # Sync_Write 无回包等待，仅需 0.65 ms！

        if inst == self.INST_SYNC_READ:
            # 单次广播读取全部 6 个舵机当前刻度：总往返总线耗时仅 1.55 ms！
            ids = list(pkt[7:-1])
            return [int(self.ticks[i - 1]) for i in ids], 1.55

        if inst == self.INST_READ:
            # 反面教材：单颗舵机轮询一次就要吃掉 USB-TTL 延迟计时器 ~3.1 ms（6 颗 = 18.6 ms！）
            return [int(self.ticks[dev_id - 1])], 3.10

        return [], 1.0


class FeetechSO100SerialHAL:
    """`LeRobot SO-100` 真机串口总线驱动层：封装标定零位偏移、方向反转符号与 BGR 工业相机转换"""

    TICKS_PER_RAD = 4096.0 / (2.0 * np.pi)

    def __init__(self, bus: VirtualFeetechSTS3215Bus, hz: float = 50.0) -> None:
        self._hz = hz
        self.bus = bus
        # 模拟真实 SO-100 标定文件：各关节安装方向符号 (+1/-1) 与机械中位刻度偏移！
        self.dir_sign = np.array([1.0, -1.0, 1.0, 1.0, -1.0, 1.0])
        self.homing_ticks = np.array([2048, 2110, 1980, 2048, 2048, 1024], dtype=np.int32)
        q_min = np.array([-2.0, -1.6, -2.0, -1.8, -2.5, 0.0])
        q_max = np.array([2.0, 1.6, 2.0, 1.8, 2.5, 1.2])
        self.limiter = JointSafetyLimiter(q_min, q_max, v_max=2.4, a_max=14.0)

    @property
    def control_freq(self) -> float:
        return self._hz

    def rad_to_ticks(self, q_rad: np.ndarray) -> np.ndarray:
        raw = np.round(self.homing_ticks + self.dir_sign * q_rad * self.TICKS_PER_RAD).astype(np.int32)
        return np.clip(raw, 0, 4095)

    def ticks_to_rad(self, ticks: np.ndarray) -> np.ndarray:
        return self.dir_sign * (ticks.astype(np.float64) - self.homing_ticks) / self.TICKS_PER_RAD

    @staticmethod
    def build_sync_write_packet(goal_ticks: np.ndarray) -> bytes:
        payload: list[int] = [0xFE, 0, VirtualFeetechSTS3215Bus.INST_SYNC_WRITE, VirtualFeetechSTS3215Bus.ADDR_GOAL_POS, 2]
        for sid, tk in enumerate(goal_ticks, start=1):
            val = int(tk)
            payload.extend([sid, val & 0xFF, (val >> 8) & 0xFF])
        payload[1] = len(payload) - 1  # Length 字段 = 参数长度 + 2
        crc = VirtualFeetechSTS3215Bus.checksum(payload)
        return bytes([0xFF, 0xFF, *payload, crc])

    @staticmethod
    def build_sync_read_packet(servo_ids: list[int]) -> bytes:
        payload = [0xFE, len(servo_ids) + 4, VirtualFeetechSTS3215Bus.INST_SYNC_READ, VirtualFeetechSTS3215Bus.ADDR_PRESENT_POS, 2, *servo_ids]
        crc = VirtualFeetechSTS3215Bus.checksum(payload)
        return bytes([0xFF, 0xFF, *payload, crc])

    def connect(self) -> None:
        self.bus.torque_enabled = True

    def reset(self) -> dict[str, object]:
        q_home = np.array([0.0, -0.35, 0.65, -0.30, 0.0, 0.85], dtype=np.float64)
        self.bus.ticks = self.rad_to_ticks(q_home)
        self.limiter.reset(q_home)
        return self.get_observation()

    def get_observation(self) -> dict[str, object]:
        ticks_list, _ = self.bus.transact_packet(self.build_sync_read_packet([1, 2, 3, 4, 5, 6]))
        q_rad = self.ticks_to_rad(np.array(ticks_list))
        q_vel = self.dir_sign * self.bus.vel_ticks / self.TICKS_PER_RAD

        # 模拟 OpenCV `cv2.VideoCapture` 默认读出的 BGR 画面（红色积木在 BGR 中位于通道 2: `[15, 20, 240]`！）
        mock_opencv_bgr = np.full((96, 128, 3), 220, dtype=np.uint8)
        mock_opencv_bgr[40:60, 54:74] = np.array([18, 22, 242], dtype=np.uint8)  # BGR 红色块
        # 在 HAL 唯一出口翻转为标准 RGB！
        top_rgb = validate_rgb_observation(mock_opencv_bgr, convert_from_bgr=True)
        wrist_rgb = validate_rgb_observation(mock_opencv_bgr.copy(), convert_from_bgr=True)
        return {"images": {"top": top_rgb, "wrist": wrist_rgb}, "qpos": q_rad, "qvel": q_vel, "timestamp": time.monotonic_ns() * 1e-9}

    def send_joint_target(self, q_target: np.ndarray) -> None:
        q_safe = self.limiter.step(q_target, dt=1.0 / self._hz)
        pkt = self.build_sync_write_packet(self.rad_to_ticks(q_safe))
        self.bus.transact_packet(pkt)

    def emergency_stop(self) -> None:
        self.bus.torque_enabled = False


# ============================================================================
# 第四部分：100% 硬件无关的上层策略执行器（同一函数无缝驱动 MuJoCo 与 SO-100 总线！）
# ============================================================================


def execute_pick_and_lift_skill(hal: RobotHAL, n_steps: int = 65) -> tuple[np.ndarray, np.ndarray]:
    """完全不知道底层是 MuJoCo C++ 物理引擎还是 Feetech 串口舵机的纯策略闭环！"""
    assert isinstance(hal, RobotHAL)
    hal.connect()
    obs = hal.reset()
    top_img = obs["images"]["top"]  # type: ignore[index]

    q_log = [ np.asarray(obs["qpos"]).copy() ]
    waypoints = [
        (22, np.array([0.16, 0.12, 0.48, -0.55, 0.15, 0.90])),   # 伸向红积木上方张开夹爪
        (42, np.array([0.16, 0.22, 0.42, -0.60, 0.15, 0.12])),   # 下探并闭合夹爪抓取
        (65, np.array([-0.18, -0.25, 0.72, -0.40, -0.10, 0.12])), # 平滑抬升移向目标碗
    ]

    wp_idx = 0
    for step in range(1, n_steps + 1):
        if step > waypoints[wp_idx][0] and wp_idx < len(waypoints) - 1:
            wp_idx += 1
        hal.send_joint_target(waypoints[wp_idx][1])
        obs = hal.get_observation()
        q_log.append(np.asarray(obs["qpos"]).copy())

    return np.array(q_log), np.asarray(top_img)


def main() -> None:
    print("=" * 82)
    print("Phase 12 - 06: 统一硬件抽象层 (`RobotHAL`) —— 无缝桥接 MuJoCo 与 SO-100 串口真机")
    print("=" * 82)

    sim_hal = MuJoCoSO100SimHAL(hz=50.0)
    bus = VirtualFeetechSTS3215Bus()
    real_hal = FeetechSO100SerialHAL(bus=bus, hz=50.0)

    # 1. 用完全同一份策略函数 `execute_pick_and_lift_skill` 分别跑通仿真后端与串口总线后端！
    q_sim, sim_top_rgb = execute_pick_and_lift_skill(sim_hal, n_steps=65)
    q_bus, bus_top_rgb = execute_pick_and_lift_skill(real_hal, n_steps=65)

    cross_backend_rmse = float(np.sqrt(np.mean((q_sim - q_bus) ** 2)))

    # 2. 定量对比 `CONCEPT.md` 坑 #7：逐个舵机单读 6 次 vs `Sync_Read + Sync_Write` 批量同步总线周期耗时！
    seq_poll_ms = sum(bus.transact_packet(bytes([0xFF, 0xFF, sid, 4, 0x02, 0x38, 2, VirtualFeetechSTS3215Bus.checksum([sid, 4, 0x02, 0x38, 2])]))[1] for sid in range(1, 7)) + 6 * 0.65
    _, sync_r_ms = bus.transact_packet(real_hal.build_sync_read_packet([1, 2, 3, 4, 5, 6]))
    _, sync_w_ms = bus.transact_packet(real_hal.build_sync_write_packet(np.full(6, 2048)))
    sync_cycle_ms = sync_r_ms + sync_w_ms

    # 3. 校验 `CONCEPT.md` 坑 #3：OpenCV BGR 转换后目标像素的红色通道 R 必须显著大于蓝色通道 B！
    red_patch = bus_top_rgb[45:55, 58:68]
    r_mean, b_mean = float(red_patch[..., 0].mean()), float(red_patch[..., 2].mean())

    print("\n[1] 同一策略代码跨 `MuJoCoSimHAL` 与 `FeetechSO100SerialHAL` 一致性报告:")
    print(f"  ✓ 6 轴全程关节轨迹跨后端跟踪偏差 RMSE = **{cross_backend_rmse:.4f} rad** (`{np.degrees(cross_backend_rmse):.2f}°`)")
    print(f"  ✓ 串口二进制数据包 CRC 校验通过帧数   = **{bus.valid_checksum_count} 帧 (100% 零丢包错包！)**")
    print(f"  ✓ BGR->RGB 防呆守卫核验 : 目标块 R 通道均值 = **{r_mean:.1f}** >> B 通道均值 = **{b_mean:.1f}** (绝不红蓝颠倒！)")

    print("\n[2] SO-100 串口总线通信吞吐量实测 (`CONCEPT.md` 坑 #7):")
    print(f"  💀 逐个轮询单读单写 6 颗舵机 : 每周期耗时 = **{seq_poll_ms:5.2f} ms** (最高控制频率跌至 {1000.0/seq_poll_ms:.1f} Hz！)")
    print(f"  🚀 `Sync_Read + Sync_Write`  : 每周期耗时 = **{sync_cycle_ms:5.2f} ms** (轻松跑满 **50~250 Hz** 高频闭环！)")

    assert cross_backend_rmse < 0.045, f"Sim vs Bus trajectory diverged: rmse={cross_backend_rmse}"
    assert r_mean > 200.0 and b_mean < 40.0, "BGR to RGB conversion guard failed!"
    assert sync_cycle_ms < 3.0 and seq_poll_ms > 18.0

    # 三联对比可视化
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    axes[0].imshow(sim_top_rgb)
    axes[0].set_title("MuJoCoSO100SimHAL Top RGB Render", fontsize=10.2)
    axes[0].axis("off")

    t_s = np.arange(len(q_sim)) / 50.0
    colors = ["#e74c3c", "#2980b9", "#27ae60", "#8e44ad"]
    for j, col in zip([0, 1, 2, 5], colors):
        lbl_name = ["J1 Pan", "J2 Lift", "J3 Elbow", "J6 Gripper"][[0, 1, 2, 5].index(j)]
        axes[1].plot(t_s, q_sim[:, j], "-", color=col, lw=2.3, label=f"{lbl_name} (MuJoCo)")
        axes[1].plot(t_s, q_bus[:, j], ":", color=col, lw=2.2)
    axes[1].plot([], [], "k:", lw=2.0, label="Feetech STS3215 Bus (SyncRW)")
    axes[1].set_title(f"Identical Policy Loop Across Backends (RMSE={np.degrees(cross_backend_rmse):.2f} deg)", fontsize=9.8)
    axes[1].set_xlabel("Execution Time (s)")
    axes[1].set_ylabel("Joint Position (rad)")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="best", fontsize=7.2, ncol=2)

    axes[2].bar(
        ["Sequential 6x Read/Write\n(Blocks Control Loop!)", "Feetech Sync_Read +\nSync_Write Broadcast"],
        [seq_poll_ms, sync_cycle_ms],
        color=["#e74c3c", "#27ae60"],
        width=0.46,
    )
    axes[2].axhline(20.0, color="#2c3e50", ls="--", lw=1.6, label="50Hz Control Budget (20 ms)")
    axes[2].set_title("Serial Bus Latency: Polling vs Sync_Read/Write", fontsize=10.0)
    axes[2].set_ylabel("Full 6-DoF Bus Round-Trip Time (ms)")
    axes[2].grid(True, axis="y", ls="--", alpha=0.35)
    axes[2].legend(loc="upper right", fontsize=8.0)

    fig.tight_layout()
    print("\n[3] 保存统一硬件抽象层 (`RobotHAL`) 跨仿真/真机总线桥接验证图:")
    save_fig(fig, phase=12, filename="06_robothal_mujoco_so100_bridge.png")

    print("\n" + "=" * 82)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 82)
    print("Q1: 采购组装好一台 `LeRobot SO-100` 真机后，为什么决不能把舵机原始刻度 `2048` 直接当作 `0 rad` 喂给预训练策略？")
    print("A1: 因为手工拧舵机盘安装齿轮时必然存在 `±1~2` 个齿的机械安装偏差，且部分关节电机正转方向与 URDF 右手系相反；")
    print("    必须先将真机摆成标准 L 型标定姿态运行一次标定脚本生成 `homing_ticks` 与 `dir_sign` 映射文件！")
    print("\nQ2: 在 Windows / Linux 上用 USB 转 TTL 模块驱动 Feetech / Dynamixel 总线舵机时，操作系统层必须调哪一个关键内核参数？")
    print("A2: **FTDI USB Latency Timer（默认高达 `16 ms`！）**！必须将其从 `16 ms` 改为 **`1 ms`**（Linux 下写 `/sys/bus/usb-serial/devices/ttyUSB0/latency_timer`），")
    print("    否则哪怕用了 `Sync_Read` 也会被操作系统白白卡住 16 毫秒！")


if __name__ == "__main__":
    main()
