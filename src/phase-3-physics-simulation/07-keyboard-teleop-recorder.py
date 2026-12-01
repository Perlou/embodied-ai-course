"""
07 - 遥操作演示数采状态机与数据集落盘器 (Teleoperation State Machine & Demo Recorder)
========================================================================================

概念引入：
    高质量人类演示数据是现代模仿学习 (ACT / Diffusion Policy / π0) 的燃料。
    一个工业级遥操作数采器绝不能简单把所有步无脑写进硬盘，而必须实现严格的**四状态机 (`TeleopStateMachine`)**：
        [IDLE 待机] ──(start_episode)──▶ [RECORDING 内存缓冲当前回合]
             ▲                                │                   │
             │         (成功且帧数合规 commit) ┘                   └ (手滑失误 discard!)
             └──── [COMMIT 递增 episode_index 落盘]               [DISCARD 彻底清空缓冲，绝不污染数据集！]

    运行模式：
      • 默认自动数采模式（无头/终端一键运行）：使用带随机初始位姿与轻微平滑人类微抖动的遥操作代理，
        模拟「5 次成功演示录制 + 1 次中途失误主动按 Backspace 丢弃」，导出标准多集演示包 `outputs/phase-3/teleop_demos.npz`（直通 Phase 4 转 LeRobotDataset！）；
      • 交互键盘模式：`python src/phase-3-physics-simulation/07-keyboard-teleop-recorder.py --interactive`
        支持终端按键 `W/S/A/D` (前后左右)、`Q/E` (升降)、`G` (开合夹爪)、`C` (提交保存)、`X` (作废重来)。
"""

from __future__ import annotations

import argparse
from enum import Enum, auto
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.viz_3d import get_output_dir, save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：工业级四状态遥操作数采状态机 (IDLE / RECORDING / COMMIT / DISCARD)
# ============================================================================


def _load_env_module():
    p06 = Path(__file__).resolve().parent / "06-gymnasium-pick-place-env.py"
    spec = spec_from_file_location("env06", p06)
    mod = module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["env06"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


class RecorderState(Enum):
    IDLE = auto()
    RECORDING = auto()


class TeleopDemonstrationRecorder:
    """支持单集原子提交 (Commit)、失误回滚丢弃 (Discard) 与全局归一化统计量计算的演示录制器"""

    def __init__(self, fps: int = 20, min_episode_len: int = 15) -> None:
        self.fps = fps
        self.min_episode_len = min_episode_len
        self.state = RecorderState.IDLE
        self.num_episodes = 0
        self.discarded_count = 0

        self._ep_buf: list[dict[str, np.ndarray | float]] = []
        self._committed_episodes: list[list[dict[str, np.ndarray | float]]] = []

    def start_episode(self) -> None:
        self._ep_buf.clear()
        self.state = RecorderState.RECORDING

    def record_step(self, obs: dict[str, np.ndarray], action: np.ndarray) -> None:
        if self.state != RecorderState.RECORDING:
            raise RuntimeError("Cannot record_step when recorder is IDLE! Call start_episode() first.")
        frame_idx = len(self._ep_buf)
        item: dict[str, np.ndarray | float] = {
            "frame_index": frame_idx,
            "timestamp": round(frame_idx / float(self.fps), 6),
            "observation.state": np.concatenate([obs["agent_pos"], obs["cube_pos"]]).astype(np.float32),
            "action": np.asarray(action, dtype=np.float32).copy(),
        }
        if "pixels_table" in obs:
            item["observation.images.table"] = obs["pixels_table"].copy()
        if "pixels_wrist" in obs:
            item["observation.images.wrist"] = obs["pixels_wrist"].copy()
        self._ep_buf.append(item)

    def discard_episode(self) -> None:
        """操作员失误或撞倒物块：立即清空当前内存缓冲，确保零脏数据进入训练集"""
        self._ep_buf.clear()
        self.discarded_count += 1
        self.state = RecorderState.IDLE

    def commit_episode(self) -> int:
        """校验帧数合法后原子写入已提交列表，并分配连续递增的 episode_index"""
        if self.state != RecorderState.RECORDING or len(self._ep_buf) < self.min_episode_len:
            raise ValueError(f"Episode too short ({len(self._ep_buf)} < {self.min_episode_len}) or not recording!")
        ep_id = self.num_episodes
        self._committed_episodes.append(list(self._ep_buf))
        self._ep_buf.clear()
        self.num_episodes += 1
        self.state = RecorderState.IDLE
        return ep_id

    def export_npz(self, save_path: Path) -> dict[str, np.ndarray]:
        """导出扁平化对齐数组 + `stats`（min/max/mean/std），供 Phase 4 一键转换为 LeRobotDataset"""
        assert self.num_episodes > 0, "No committed episodes to export!"
        ep_indices, frame_indices, timestamps, states, actions = [], [], [], [], []
        table_imgs, wrist_imgs = [], []

        for ep_id, ep_frames in enumerate(self._committed_episodes):
            for f in ep_frames:
                ep_indices.append(ep_id)
                frame_indices.append(int(f["frame_index"]))
                timestamps.append(float(f["timestamp"]))
                states.append(f["observation.state"])
                actions.append(f["action"])
                if "observation.images.table" in f:
                    table_imgs.append(f["observation.images.table"])
                if "observation.images.wrist" in f:
                    wrist_imgs.append(f["observation.images.wrist"])

        states_arr = np.stack(states, axis=0)
        actions_arr = np.stack(actions, axis=0)
        payload: dict[str, np.ndarray] = {
            "episode_index": np.array(ep_indices, dtype=np.int64),
            "frame_index": np.array(frame_indices, dtype=np.int64),
            "timestamp": np.array(timestamps, dtype=np.float64),
            "observation.state": states_arr,
            "action": actions_arr,
            "stats.state.mean": states_arr.mean(axis=0),
            "stats.state.std": np.maximum(states_arr.std(axis=0), 1e-6),
            "stats.action.min": actions_arr.min(axis=0),
            "stats.action.max": actions_arr.max(axis=0),
        }
        if table_imgs:
            payload["observation.images.table"] = np.stack(table_imgs, axis=0)
        if wrist_imgs:
            payload["observation.images.wrist"] = np.stack(wrist_imgs, axis=0)

        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, **payload)
        return payload


# ============================================================================
# 第二部分：自动化专家遥操作采集演示 vs 交互式键盘遥操作入口
# ============================================================================


def collect_scripted_teleop_demos(num_target_episodes: int = 5) -> tuple[Path, dict[str, np.ndarray]]:
    mod06 = _load_env_module()
    env = mod06.TabletopPickPlaceEnv(include_pixels=True, image_width=96, image_height=72, max_episode_steps=100)
    recorder = TeleopDemonstrationRecorder(fps=env.control_freq)
    rng = np.random.default_rng(2026)

    # 刻意安排第 2 次尝试模拟“操作员手滑按错键 -> 触发 discard_episode() 丢弃重录”！
    trial = 0
    injected_mistake_done = False

    while recorder.num_episodes < num_target_episodes:
        trial += 1
        cx = float(rng.uniform(0.21, 0.32))
        cy = float(rng.uniform(-0.17, -0.06))
        obs, _ = env.reset(seed=100 + trial, options={"cube_xy": (cx, cy)})
        recorder.start_episode()

        # 在 trial == 2 时模拟一次半途失误并主动调用 discard_episode()
        if trial == 2 and not injected_mistake_done:
            for _ in range(18):
                bad_act = np.array([0.8, -0.8, 0.2, -1.0], dtype=np.float32)
                recorder.record_step(obs, bad_act)
                obs, _, _, _, _ = env.step(bad_act)
            recorder.discard_episode()
            injected_mistake_done = True
            print("  [状态机自检] Trial #2 模拟遥操作手滑偏航 -> 执行 `discard_episode()` 清空缓冲，零脏数据落盘！")
            continue

        goal_pos = obs["goal_pos"]
        success = False
        for s in range(95):
            cp = obs["cube_pos"]
            jitter = rng.normal(scale=0.02, size=3)  # 模拟真实人类遥操作的轻微手部抖动
            if s < 13:
                act = env.ee_to_action(np.array([cp[0], cp[1], 0.10]), close_gripper=False)
            elif s < 25:
                act = env.ee_to_action(np.array([cp[0], cp[1], 0.018]), close_gripper=False)
            elif s < 34:
                act = env.ee_to_action(np.array([cp[0], cp[1], 0.018]), close_gripper=True)
            elif s < 52:
                act = env.ee_to_action(np.array([goal_pos[0], goal_pos[1], 0.13]), close_gripper=True)
            elif s < 64:
                act = env.ee_to_action(np.array([goal_pos[0], goal_pos[1], 0.036]), close_gripper=True)
            else:
                act = env.ee_to_action(np.array([goal_pos[0], goal_pos[1], 0.11]), close_gripper=False)

            act[:3] = np.clip(act[:3] + jitter.astype(np.float32), -1.0, 1.0)
            recorder.record_step(obs, act)
            obs, _, terminated, truncated, info = env.step(act)
            if terminated:
                success = True
                break
            if truncated:
                break

        if success:
            ep_id = recorder.commit_episode()
            print(f"  ✓ Episode #{ep_id} 成功抓放并提交 (`COMMIT`): 初始物块=({cx:.2f}, {cy:.2f})m")
        else:
            recorder.discard_episode()

    env.close()
    npz_path = get_output_dir(3) / "teleop_demos.npz"
    data_dict = recorder.export_npz(npz_path)
    assert recorder.discarded_count >= 1
    assert np.array_equal(np.unique(data_dict["episode_index"]), np.arange(num_target_episodes))
    return npz_path, data_dict


def run_interactive_cli() -> None:
    """终端交互式键盘遥操作模式 (`--interactive`)"""
    mod06 = _load_env_module()
    env = mod06.TabletopPickPlaceEnv(include_pixels=False)
    recorder = TeleopDemonstrationRecorder(fps=env.control_freq)
    obs, _ = env.reset(seed=0)
    recorder.start_episode()
    grip_closed = False
    print("\n🎮 进入交互键盘遥操作模式: 输入 w/s(±X) a/d(±Y) q/e(±Z) g(切换夹爪) c(提交) x(丢弃) quit(退出):")
    while True:
        cmd = input(f"[Step {env.step_count:03d} | EE={np.round(obs['agent_pos'][:3],3)} | Cube={np.round(obs['cube_pos'],3)}] > ").strip().lower()
        if cmd == "quit":
            break
        if cmd == "x":
            recorder.discard_episode()
            obs, _ = env.reset()
            recorder.start_episode()
            print("  ↺ 已丢弃当前回合并重置场景")
            continue
        if cmd == "c":
            ep_id = recorder.commit_episode()
            print(f"  ✓ 已提交保存 Episode #{ep_id}")
            obs, _ = env.reset()
            recorder.start_episode()
            continue
        dx = 0.6 if cmd == "w" else (-0.6 if cmd == "s" else 0.0)
        dy = 0.6 if cmd == "a" else (-0.6 if cmd == "d" else 0.0)
        dz = 0.6 if cmd == "q" else (-0.6 if cmd == "e" else 0.0)
        if cmd == "g":
            grip_closed = not grip_closed
        act = np.array([dx, dy, dz, 1.0 if grip_closed else -1.0], dtype=np.float32)
        recorder.record_step(obs, act)
        obs, _, term, _, _ = env.step(act)
        if term:
            print("  🎉 物块已成功放入绿色目标托盘！输入 `c` 提交保存。")
    env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interactive", action="store_true", help="启动终端按键交互遥操作模式")
    parser.add_argument("--num-episodes", type=int, default=5, help="自动采集演示集条数")
    args = parser.parse_args()

    if args.interactive:
        run_interactive_cli()
        return

    print("=" * 78)
    print("Phase 3 - 07: 遥操作四状态机数采器与多模态演示包导出 (`teleop_demos.npz`)")
    print("=" * 78)

    print(f"\n[1] 启动遥操作录制状态机（目标收集 {args.num_episodes} 条多样性初始位置演示）:")
    npz_path, payload = collect_scripted_teleop_demos(num_target_episodes=args.num_episodes)

    total_frames = len(payload["timestamp"])
    print(f"\n[2] 演示数据集导出校验通过 ({npz_path.relative_to(Path(__file__).resolve().parents[2])}):")
    print(f"  • 总有效帧数: {total_frames} 帧 ({args.num_episodes} 条完整成功轨迹，已自动剔除中途作废轨迹)")
    print(f"  • 状态张量 `observation.state`: {payload['observation.state'].shape} | 动作 `action`: {payload['action'].shape}")
    print(f"  • 双视角视频帧: table={payload['observation.images.table'].shape}, wrist={payload['observation.images.wrist'].shape}")
    print(f"  • 内嵌动作统计量 min={np.round(payload['stats.action.min'], 3)}, max={np.round(payload['stats.action.max'], 3)}")

    # 3. 可视化：5 条多样性演示轨迹的三维空间分布 + 动作序列时序曲线
    fig = plt.figure(figsize=(14.5, 5.3))

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    ep_ids = payload["episode_index"]
    states = payload["observation.state"]
    colors = ["#2980b9", "#27ae60", "#8e44ad", "#e67e22", "#c0392b"]

    for ep in range(args.num_episodes):
        mask = ep_ids == ep
        ee_xyz = states[mask, 0:3]
        cube_start = states[mask, 4:7][0]
        col = colors[ep % len(colors)]
        ax1.plot(ee_xyz[:, 0], ee_xyz[:, 1], ee_xyz[:, 2], lw=2.1, color=col, label=f"Demo Ep #{ep} ({np.sum(mask)} steps)")
        ax1.scatter(*cube_start, color=col, s=45, marker="o")

    ax1.scatter(0.28, 0.18, 0.02, color="#2ecc71", marker="*", s=170, label="Shared Goal Tray")
    ax1.set_title("Multi-Episode Teleop Demonstrations (Diverse Initial Cube Poses)", fontsize=10.8)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.view_init(elev=26, azim=-45)

    ax2 = fig.add_subplot(1, 2, 2)
    ep0_mask = ep_ids == 0
    t_ep0 = payload["timestamp"][ep0_mask]
    act_ep0 = payload["action"][ep0_mask]
    for d_idx, (lbl, col) in enumerate([("dx", "#e74c3c"), ("dy", "#27ae60"), ("dz", "#2980b9"), ("gripper", "#2c3e50")]):
        ax2.plot(t_ep0, act_ep0[:, d_idx], lw=1.9, color=col, label=f"action[{d_idx}] ({lbl})")
    ax2.set_title("Episode #0 Recorded Action Stream (Normalized [-1, 1])", fontsize=10.8)
    ax2.set_xlabel("Episode Timestamp (s)")
    ax2.set_ylabel("Action Value")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    print("\n[3] 保存遥操作多集轨迹总览图:")
    save_fig(fig, phase=3, filename="07_teleop_demos_overview.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 采集人类遥操作数据时，如果操作员思考犹豫在原地停顿了 3 秒没动，这段静止帧应该保留还是裁剪掉？")
    print("A1: 强烈建议在落盘前过滤掉连续 `||action_delta|| < ε` 的纯发呆静止帧（但保留夹爪正在闭合施力的关键过渡帧）！")
    print("    否则单步或短窗口策略在看到该观测时，最高概率输出变成 `0`（原地永久死锁发呆，见 Phase 9 踩坑 #12）。")
    print("\nQ2: 为什么录制时记录的是「下发给控制器的目标指令 `action`」，而不是「下一帧实际到达的关节角 `q_{t+1}`」？")
    print("A2: 当夹爪夹住刚性物块时，实际手指停在物块表面 `q = 20mm`，只有目标指令 `action = 36mm`（全闭）才能命令 PD 控制器")
    print("    持续输出夹紧力！若把 `q_{t+1} = 20mm` 当动作标签学，部署时夹爪刚碰到物块表面就停止施力，一抬必掉！")


if __name__ == "__main__":
    main()
