"""
06 - 标准 Gymnasium 桌面抓取环境封装 (Tabletop Pick-and-Place Gymnasium Env)
================================================================================

概念引入：
    将底层 MuJoCo 物理模型封装为强化学习 (Phase 7) 与模仿学习 (Phase 9) 通用的 `gymnasium.Env`，必须严格遵守三项工程契约：
      1. 帧跳步时间尺度解耦 (`n_substeps`)：物理引擎以 Δt_sim = 2ms (500Hz) 稳定积分，策略以 f_ctrl = 20Hz 步进，
         每次 `env.step(action)` 推进 `n_substeps = 25` 个物理子步，且仅在末尾采集一次观测；
      2. 增量末端动作空间 (Delta EEF Action)：策略输出归一化 `a = [Δx, Δy, Δz, grip] ∈ [-1, 1]^4`，平滑映射为伺服目标；
      3. `terminated` vs `truncated` 严格分离：
         • `terminated = True`：真实到达任务成功吸收态（物块被稳稳放入绿色目标托盘区域），RL 停止价值自举；
         • `truncated = True` ：仅因达到 `max_episode_steps` 时间上限被截断，RL 必须继续 `r + γ V(s')` 自举！
"""

from __future__ import annotations

import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gymnasium as gym
from gymnasium import spaces
from gymnasium.utils.env_checker import check_env
import mujoco
import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：工业标准 TabletopPickPlaceEnv(gym.Env) 完整实现
# ============================================================================


def _load_cam_module():
    p05 = Path(__file__).resolve().parent / "05-offscreen-rgbd-camera.py"
    spec = spec_from_file_location("cam05", p05)
    mod = module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["cam05"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


class TabletopPickPlaceEnv(gym.Env):
    """
    符合 Gymnasium v1.x 严格契约的桌面物块抓取与放置 (Pick-and-Place) 操作环境：
      - 动作空间 `Box(-1, 1, shape=(4,), float32)`：`[dx, dy, dz, grip_cmd]`，其中每步最大位移 ±3.0 cm，`grip_cmd > 0` 为闭合；
      - 观测空间 `Dict`：包含本体感觉 `agent_pos` (4D: ee_xyz + finger_open)、环境状态 `environment_state` (物块位姿 + 目标坐标)，
        以及可选的双视角 `pixels` (`table` & `wrist` RGB 图像)。
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        include_pixels: bool = False,
        image_width: int = 128,
        image_height: int = 96,
        control_freq: int = 20,
        max_episode_steps: int = 120,
        render_mode: str | None = "rgb_array",
    ) -> None:
        super().__init__()
        xml_path = Path(__file__).resolve().parent / "tabletop_arm_pick.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml_path))
        self.data = mujoco.MjData(self.model)

        self.control_freq = control_freq
        self.n_substeps = int(round(1.0 / (control_freq * self.model.opt.timestep)))
        assert self.n_substeps >= 1
        self.max_episode_steps = max_episode_steps
        self.include_pixels = include_pixels
        self.render_mode = render_mode
        self.step_count = 0

        self._ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self._goal_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "goal_site")
        self._cube_jnt_adr = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")]
        )
        self._finger_jnt_adr = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "finger_l")]
        )

        # 维护平滑末端笛卡尔位置目标（相对 carriage 初始中心 [0.26, 0.0, 0.34]）
        self._base_carriage_pos = np.array([0.26, 0.0, 0.34], dtype=np.float64)
        self._ee_offset_z = -0.052
        self._target_slide = np.zeros(3, dtype=np.float64)
        self._delta_scale = 0.032  # 单控制步最大笛卡尔增量 3.2 cm

        self._cam_renderer = None
        if include_pixels or render_mode == "rgb_array":
            mod05 = _load_cam_module()
            self._cam_renderer = mod05.OffscreenRGBDRenderer(self.model, width=image_width, height=image_height)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

        obs_dict: dict[str, spaces.Space] = {
            "agent_pos": spaces.Box(low=-5.0, high=5.0, shape=(4,), dtype=np.float32),
            "cube_pos": spaces.Box(low=-5.0, high=5.0, shape=(3,), dtype=np.float32),
            "goal_pos": spaces.Box(low=-5.0, high=5.0, shape=(3,), dtype=np.float32),
        }
        if self.include_pixels:
            obs_dict["pixels_table"] = spaces.Box(low=0, high=255, shape=(image_height, image_width, 3), dtype=np.uint8)
            obs_dict["pixels_wrist"] = spaces.Box(low=0, high=255, shape=(image_height, image_width, 3), dtype=np.uint8)
        self.observation_space = spaces.Dict(obs_dict)

    def _get_obs(self) -> dict[str, np.ndarray]:
        ee_pos = self.data.site_xpos[self._ee_site_id].astype(np.float32)
        grip_q = np.float32(self.data.qpos[self._finger_jnt_adr])
        cube_pos = self.data.qpos[self._cube_jnt_adr : self._cube_jnt_adr + 3].astype(np.float32)
        goal_pos = self.data.site_xpos[self._goal_site_id].astype(np.float32)

        obs: dict[str, np.ndarray] = {
            "agent_pos": np.array([ee_pos[0], ee_pos[1], ee_pos[2], grip_q], dtype=np.float32),
            "cube_pos": cube_pos.copy(),
            "goal_pos": goal_pos.copy(),
        }
        if self.include_pixels and self._cam_renderer is not None:
            rgb_t, _, _, _ = self._cam_renderer.render_rgbd(self.data, "table_cam")
            rgb_w, _, _, _ = self._cam_renderer.render_rgbd(self.data, "wrist_cam")
            obs["pixels_table"] = rgb_t
            obs["pixels_wrist"] = rgb_w
        return obs

    def _compute_reward_and_success(self, obs: dict[str, np.ndarray]) -> tuple[float, bool]:
        ee_pos = obs["agent_pos"][:3]
        cube_pos = obs["cube_pos"]
        goal_pos = obs["goal_pos"]

        dist_ee_cube = float(np.linalg.norm(ee_pos - cube_pos))
        dist_cube_goal_xy = float(np.linalg.norm(cube_pos[:2] - goal_pos[:2]))
        is_lifted = float(cube_pos[2] > 0.045)

        # 分阶段平滑塑形奖励（接近物块 + 抬升物块 + 对准托盘放置）
        reach_rew = 1.0 - np.tanh(8.0 * dist_ee_cube)
        place_rew = 1.0 - np.tanh(6.0 * dist_cube_goal_xy)
        is_placed = bool(dist_cube_goal_xy < 0.035 and cube_pos[2] < 0.035 and dist_ee_cube > 0.04)
        # 亦认可将物块稳稳携带至目标点正上方并落入托盘区 (dist_xy < 3.5cm 且 z < 3.2cm)
        is_in_tray = bool(dist_cube_goal_xy < 0.035 and cube_pos[2] < 0.032)
        reward = 0.25 * reach_rew + 0.35 * is_lifted + 0.40 * place_rew + (5.0 if is_in_tray else 0.0)
        return float(reward), is_in_tray

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0
        self._target_slide[:] = [0.0, 0.0, 0.0]

        # 随机化目标红块在桌面下半区的初始位置（支持 options 指定固定位置便于确定性复现）
        if options and "cube_xy" in options:
            cx, cy = options["cube_xy"]
        else:
            cx = float(self.np_random.uniform(0.20, 0.33))
            cy = float(self.np_random.uniform(-0.18, -0.05))

        self.data.qpos[self._cube_jnt_adr : self._cube_jnt_adr + 7] = [cx, cy, 0.020, 1.0, 0.0, 0.0, 0.0]
        self.data.ctrl[:] = [0.0, 0.0, 0.0, 0.0, 0.0]
        # 铁律：改写 qpos 后必须调用 mj_forward 同步派生量！
        mujoco.mj_forward(self.model, self.data)

        obs = self._get_obs()
        _, is_success = self._compute_reward_and_success(obs)
        return obs, {"is_success": is_success, "n_substeps": self.n_substeps}

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        ctrl_low = self.model.actuator_ctrlrange[:, 0]
        ctrl_high = self.model.actuator_ctrlrange[:, 1]

        self._target_slide = np.clip(self._target_slide + act[:3] * self._delta_scale, ctrl_low[:3], ctrl_high[:3])
        # grip_cmd ∈ [-1, 1] -> [0.0 (全开), 0.036 (全闭)]
        grip_target = 0.5 * (act[3] + 1.0) * ctrl_high[4]

        self.data.ctrl[0:3] = self._target_slide
        self.data.ctrl[3] = 0.0
        self.data.ctrl[4] = grip_target

        # 推进 n_substeps 个高频物理步 (25 * 2ms = 50ms)
        mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)
        self.step_count += 1

        obs = self._get_obs()
        reward, is_success = self._compute_reward_and_success(obs)
        terminated = bool(is_success)
        truncated = bool(self.step_count >= self.max_episode_steps and not terminated)
        return obs, reward, terminated, truncated, {"is_success": is_success, "step_count": self.step_count}

    def ee_to_action(self, desired_ee_xyz: np.ndarray, close_gripper: bool, gain: float = 0.85) -> np.ndarray:
        """辅助工具：将期望末端三维坐标转换为归一化增量动作 a ∈ [-1, 1]^4"""
        curr_ee = self.data.site_xpos[self._ee_site_id]
        delta_xyz = np.clip((desired_ee_xyz - curr_ee) * gain / self._delta_scale, -1.0, 1.0)
        grip_val = 1.0 if close_gripper else -1.0
        return np.array([*delta_xyz, grip_val], dtype=np.float32)

    def render(self) -> np.ndarray | None:
        if self._cam_renderer is None:
            return None
        rgb, _, _, _ = self._cam_renderer.render_rgbd(self.data, "table_cam")
        return rgb

    def close(self) -> None:
        if self._cam_renderer is not None:
            self._cam_renderer.close()


# ============================================================================
# 主流程：Gymnasium 官方契约校验 → 完整 Pick-and-Place 闭环验证 → 截断语义对比
# ============================================================================


def main() -> None:
    print("=" * 78)
    print("Phase 3 - 06: 标准 Gymnasium 桌面抓取与放置环境 (`TabletopPickPlaceEnv`)")
    print("=" * 78)

    # 1. 通过 Gymnasium 官方 `check_env` 严格检验空间类型、dtype、reset 种子确定性与 API 契约！
    env_check = TabletopPickPlaceEnv(include_pixels=False, max_episode_steps=30)
    check_env(env_check, skip_render_check=True)
    # 检验 truncated 语义：站着不动耗尽 30 步时，应当 truncated=True 且 terminated=False！
    env_check.reset(seed=0)
    term_flag, trunc_flag = False, False
    for _ in range(30):
        _, _, term_flag, trunc_flag, _ = env_check.step(np.zeros(4, dtype=np.float32))
    assert trunc_flag is True and term_flag is False, "Timeout must set truncated=True and terminated=False!"
    env_check.close()
    print("\n[1] Gymnasium 官方 `check_env` API 规范与 `terminated / truncated` 边界校验:")
    print(f"  ✓ 空间契约、float32 类型与种子可复现性 100% 通过 (n_substeps = {env_check.n_substeps} @ 20Hz)")
    print("  ✓ 超时耗尽检验通过: `terminated=False, truncated=True`（保护 RL 价值网络正确自举！）")

    # 2. 执行一次带双视角相机的完整 Pick-and-Place 闭环状态机任务并验证 `terminated=True` 成功触发！
    env = TabletopPickPlaceEnv(include_pixels=True, max_episode_steps=110)
    obs, info = env.reset(seed=42, options={"cube_xy": (0.25, -0.12)})
    cube_init = obs["cube_pos"].copy()
    goal_pos = obs["goal_pos"].copy()

    ee_traj, cube_traj, rewards = [obs["agent_pos"][:3].copy()], [obs["cube_pos"].copy()], []
    keyframes: list[tuple[str, np.ndarray]] = [("1. Reset Start", obs["pixels_table"].copy())]
    grasped_snap_taken = False
    lifted_snap_taken = False
    terminated = False

    for step_idx in range(110):
        cube_p = obs["cube_pos"]
        if step_idx < 14:
            # 阶段 1：张开夹爪移至物块正上方预抓取位
            act = env.ee_to_action(np.array([cube_p[0], cube_p[1], 0.10]), close_gripper=False)
        elif step_idx < 26:
            # 阶段 2：竖直下降对准物块中心
            act = env.ee_to_action(np.array([cube_p[0], cube_p[1], 0.018]), close_gripper=False)
        elif step_idx < 35:
            # 阶段 3：原地闭合夹爪稳稳夹紧
            act = env.ee_to_action(np.array([cube_p[0], cube_p[1], 0.018]), close_gripper=True)
            if step_idx == 33 and not grasped_snap_taken:
                keyframes.append(("2. Grasp Closed", obs["pixels_table"].copy()))
                grasped_snap_taken = True
        elif step_idx < 52:
            # 阶段 4：提起物块并平移至绿色目标托盘正上方
            act = env.ee_to_action(np.array([goal_pos[0], goal_pos[1], 0.13]), close_gripper=True)
            if step_idx == 46 and not lifted_snap_taken:
                keyframes.append(("3. Transporting", obs["pixels_table"].copy()))
                lifted_snap_taken = True
        elif step_idx < 64:
            # 阶段 5：平稳下降至托盘上方 3.5 cm
            act = env.ee_to_action(np.array([goal_pos[0], goal_pos[1], 0.036]), close_gripper=True)
        else:
            # 阶段 6：松开夹爪让物块落入绿色托盘并上抬退避
            act = env.ee_to_action(np.array([goal_pos[0], goal_pos[1], 0.11]), close_gripper=False)

        obs, rew, terminated, truncated, info = env.step(act)
        ee_traj.append(obs["agent_pos"][:3].copy())
        cube_traj.append(obs["cube_pos"].copy())
        rewards.append(rew)
        if terminated or truncated:
            keyframes.append(("4. Placed Success!", obs["pixels_table"].copy()))
            break

    env.close()
    assert terminated is True and info["is_success"] is True, f"Pick-and-place failed! final cube={obs['cube_pos']}"
    print(f"\n[2] 桌面抓取与放置闭环任务执行成功:")
    print(f"  ✓ 物块从 {np.round(cube_init, 3)} 抓取搬运至托盘 {np.round(obs['cube_pos'], 3)} (目标中心 {np.round(goal_pos, 3)})")
    print(f"  ✓ 第 {info['step_count']} 控制步 ({info['step_count']*0.05:.2f}s) 触发 `terminated=True, is_success=True`！")

    # 3. 可视化：上方 4 幅关键帧画面，下方三维夹爪/物块轨迹与分阶段奖励曲线
    fig = plt.figure(figsize=(15.2, 7.6))
    for i, (title_k, img_k) in enumerate(keyframes[:4]):
        ax_img = fig.add_subplot(2, 4, i + 1)
        ax_img.imshow(img_k)
        ax_img.set_title(title_k, fontsize=10)
        ax_img.axis("off")

    ee_arr = np.array(ee_traj)
    cube_arr = np.array(cube_traj)

    ax_traj = fig.add_subplot(2, 2, 3, projection="3d")
    ax_traj.plot(ee_arr[:, 0], ee_arr[:, 1], ee_arr[:, 2], "--", color="#2980b9", lw=2.0, label="End-Effector Path")
    ax_traj.plot(cube_arr[:, 0], cube_arr[:, 1], cube_arr[:, 2], "-", color="#e74c3c", lw=2.8, label="Red Cube Trajectory")
    ax_traj.scatter(*cube_init, color="#c0392b", s=55, label="Cube Start")
    ax_traj.scatter(*goal_pos, color="#27ae60", marker="*", s=150, label="Green Goal Tray")
    ax_traj.set_title("3D Pick-and-Place Trajectory (20Hz Policy / 500Hz Physics)", fontsize=10.5)
    ax_traj.set_xlabel("X (m)")
    ax_traj.set_ylabel("Y (m)")
    ax_traj.set_zlabel("Z (m)")
    ax_traj.legend(loc="upper left", fontsize=8.0)
    ax_traj.view_init(elev=25, azim=-48)

    ax_rew = fig.add_subplot(2, 2, 4)
    t_steps = np.arange(1, len(rewards) + 1) * 0.05
    ax_rew.plot(t_steps, rewards, "-o", ms=3.0, color="#27ae60", lw=2.0, label="Step Shaped + Terminal Bonus Reward")
    ax_rew.set_title("Episode Step Reward Curve (Terminated on Placement)", fontsize=10.5)
    ax_rew.set_xlabel("Episode Time (s)")
    ax_rew.set_ylabel("Reward")
    ax_rew.grid(True, ls="--", alpha=0.35)
    ax_rew.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    print("\n[3] 保存 Gymnasium 抓取放置全流程关键帧与轨迹图:")
    save_fig(fig, phase=3, filename="06_gymnasium_pick_place_rollout.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 如果在 `step()` 的 25 次物理子步循环里每一步都调 `renderer.render()`，会发生什么？")
    print("A1: 策略只看第 25 子步的画面，前 24 次渲染出的像素直接被丢进垃圾桶！这会让环境每秒吞吐量从 ~800 FPS")
    print("    暴跌到 ~35 FPS，平白浪费 96% 的渲染时间——这是自己封装视觉 RL 环境最常见的性能杀手。")
    print("\nQ2: 为什么强化学习把 `truncated` 当成 `terminated` 处理（令未来价值为 0）会导致机器人行为诡异？")
    print("A2: 同一个物理状态 s，在 step=198 时价值是 +10，到 step=200 超时突然变成 0，违背马尔可夫平稳性！Critic 被迫去猜")
    print("    隐含剩余步数，价值估计产生严重负偏置。")


if __name__ == "__main__":
    main()
