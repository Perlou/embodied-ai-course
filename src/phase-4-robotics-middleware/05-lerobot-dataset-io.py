"""
05 - 现代具身标准数据底座：`LeRobotDataset` 构建与防越界动作块采样器 (LeRobotDataset I/O)
==========================================================================================

概念引入（衔接里程碑项目 3 —— 把 Phase 3 采集的遥操作轨迹编译为标准 `LeRobotDataset`！）：
    `HuggingFace LeRobotDataset` (v2/v3) 已成为模仿学习 (ACT / Diffusion / SmolVLA / π0) 的事实工业标准：
      1. 元数据契约 (`meta/`)：
         • `info.json`     ：fps、机器人本体类型、每个特征的 shape/dtype/names；
         • `stats.json`    ：每个特征的 `min / max / mean / std / q01 / q99`（与模型强绑定，杜绝部署归一化错位！）；
         • `episodes.jsonl`：每条演示的长度与对应自然语言任务描述；
      2. **跨 Episode 边界保护 (`EpisodeSafeChunkSampler`)**：
         训练动作分块策略时，若采样到 Episode #0 的倒数第 4 帧并切取未来 `k=16` 步动作块，
         **绝对严禁顺延读入下一行 Episode #1 第 0 帧的复位动作**！必须沿着 Episode #0 末尾钳位填充，并输出布尔掩码 `action_is_pad`！
"""

from __future__ import annotations

import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.viz_3d import get_output_dir, save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从遥操作原始轨迹构建标准 LeRobotDataset 目录拓扑与统计量字典
# ============================================================================


def ensure_phase3_demos_exist() -> Path:
    """读取 Phase 3 `07` 导出的遥操作轨迹包；若尚未运行则自动调用生成，确保单脚本零前置依赖可运行"""
    npz_path = get_output_dir(3) / "teleop_demos.npz"
    if not npz_path.exists():
        p07 = Path(__file__).resolve().parents[1] / "phase-3-physics-simulation" / "07-keyboard-teleop-recorder.py"
        spec = spec_from_file_location("rec07", p07)
        mod07 = module_from_spec(spec)  # type: ignore[arg-type]
        sys.modules["rec07"] = mod07
        spec.loader.exec_module(mod07)  # type: ignore[union-attr]
        mod07.collect_scripted_teleop_demos(num_target_episodes=5)
    return npz_path


def compute_feature_stats(arr: np.ndarray) -> dict[str, list[float]]:
    """计算 LeRobot 标准六维统计量 (min, max, mean, std, q01, q99)，供 Z-score 或分位数截断归一化直接使用"""
    flat = arr.reshape(arr.shape[0], -1).astype(np.float64)
    return {
        "min": np.min(flat, axis=0).round(6).tolist(),
        "max": np.max(flat, axis=0).round(6).tolist(),
        "mean": np.mean(flat, axis=0).round(6).tolist(),
        "std": np.maximum(np.std(flat, axis=0), 1e-6).round(6).tolist(),
        "q01": np.percentile(flat, 1, axis=0).round(6).tolist(),
        "q99": np.percentile(flat, 99, axis=0).round(6).tolist(),
    }


def export_lerobot_dataset_dir(npz_path: Path, dataset_root: Path) -> Path:
    """构建标准 LeRobotDataset 目录结构：`meta/{info,stats,tasks,episodes}` + `data/chunk-000/`"""
    raw = np.load(npz_path)
    ep_idx = raw["episode_index"]
    frame_idx = raw["frame_index"]
    timestamps = raw["timestamp"]
    states = raw["observation.state"]
    actions = raw["action"]

    meta_dir = dataset_root / "meta"
    data_dir = dataset_root / "data" / "chunk-000"
    meta_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    unique_eps = np.unique(ep_idx)
    total_frames = len(timestamps)
    task_desc = "Pick up the red cube from the table and place it into the green tray."

    # 1. 写入 meta/tasks.jsonl 与 meta/episodes.jsonl
    (meta_dir / "tasks.jsonl").write_text(
        json.dumps({"task_index": 0, "task": task_desc}, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    ep_lines = []
    for ep in unique_eps:
        ep_len = int(np.sum(ep_idx == ep))
        ep_lines.append(json.dumps({"episode_index": int(ep), "tasks": [task_desc], "length": ep_len}))
    (meta_dir / "episodes.jsonl").write_text("\n".join(ep_lines) + "\n", encoding="utf-8")

    # 2. 写入 meta/stats.json（模型部署生死攸关的归一化契约！）
    stats = {
        "observation.state": compute_feature_stats(states),
        "action": compute_feature_stats(actions),
    }
    (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # 3. 写入 meta/info.json
    info = {
        "codebase_version": "v2.1",
        "robot_type": "mujoco_tabletop_arm",
        "fps": 20,
        "total_episodes": int(len(unique_eps)),
        "total_frames": int(total_frames),
        "features": {
            "observation.state": {"dtype": "float32", "shape": [int(states.shape[1])], "names": ["ee_x", "ee_y", "ee_z", "grip", "cube_x", "cube_y", "cube_z"]},
            "action": {"dtype": "float32", "shape": [int(actions.shape[1])], "names": ["dx", "dy", "dz", "grip_cmd"]},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    # 4. 保存列式时序分片表（若装有 pyarrow 则同步写出官方 `.parquet`，同时写出零依赖列式镜像 `.npz`）
    tabular_path = data_dir / "file-000.npz"
    np.savez(
        tabular_path,
        index=np.arange(total_frames, dtype=np.int64),
        episode_index=ep_idx,
        frame_index=frame_idx,
        timestamp=timestamps,
        observation_state=states,
        action=actions,
    )
    try:
        import pyarrow as pa  # type: ignore[import-not-found]
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        table = pa.table(
            {
                "index": np.arange(total_frames, dtype=np.int64),
                "episode_index": ep_idx,
                "frame_index": frame_idx,
                "timestamp": timestamps,
                "observation.state": list(states),
                "action": list(actions),
            }
        )
        pq.write_table(table, data_dir / "file-000.parquet")
    except ImportError:
        pass

    return dataset_root


# ============================================================================
# 第二部分：从零实现带 Episode 边界截断与填充掩码的 O(1) 动作分块读取器
# ============================================================================


class EpisodeSafeChunkDataset:
    """
    复刻 `LeRobotDataset.__getitem__` 的核心时序窗口逻辑：
      - 支持 `delta_timestamps` 查询历史观测帧与未来 `chunk_size = k` 步动作块；
      - 严格保证任何切片绝不跨越 `episode_index` 边界，越界步自动钳位并返回 `action_is_pad` 掩码！
    """

    def __init__(self, dataset_root: Path, chunk_size: int = 16, obs_history: int = 2) -> None:
        self.root = dataset_root
        self.k = chunk_size
        self.obs_history = obs_history

        self.info = json.loads((dataset_root / "meta" / "info.json").read_text(encoding="utf-8"))
        self.stats = json.loads((dataset_root / "meta" / "stats.json").read_text(encoding="utf-8"))

        tab = np.load(dataset_root / "data" / "chunk-000" / "file-000.npz")
        self.ep_idx = tab["episode_index"]
        self.timestamps = tab["timestamp"]
        self.states = tab["observation_state"]
        self.actions = tab["action"]

        # O(N) 预计算每个全局样本所属 Episode 的严格起止行号 [ep_start[i], ep_end[i])
        boundaries = np.flatnonzero(np.diff(self.ep_idx, prepend=-1))
        ends = np.append(boundaries[1:], len(self.ep_idx))
        lengths = ends - boundaries
        self.ep_start = np.repeat(boundaries, lengths)
        self.ep_end = np.repeat(ends, lengths)

    def __len__(self) -> int:
        return len(self.ep_idx)

    def normalize_action_q01_q99(self, action_chunk: np.ndarray) -> np.ndarray:
        """π0 / OpenVLA 标准分位数截断归一化：将 [q01, q99] 映射到 [-1, 1] 抑制极端离群毛刺"""
        q01 = np.asarray(self.stats["action"]["q01"], dtype=np.float32)
        q99 = np.asarray(self.stats["action"]["q99"], dtype=np.float32)
        denom = np.maximum(q99 - q01, 1e-6)
        return np.clip(2.0 * (action_chunk - q01) / denom - 1.0, -1.0, 1.0)

    def get_naive_buggy_chunk(self, global_idx: int) -> np.ndarray:
        """❌ 反面教材：直接 `actions[idx : idx + k]` 切片 -> 在每集末尾把下一集开头拼进来！"""
        raw_ids = np.minimum(global_idx + np.arange(self.k), len(self.actions) - 1)
        return self.actions[raw_ids]

    def __getitem__(self, global_idx: int) -> dict[str, np.ndarray]:
        start_b, end_b = int(self.ep_start[global_idx]), int(self.ep_end[global_idx])

        # 1. 观测历史窗口 [t - obs_history + 1 .. t]，越过本集起点则用首帧左填充
        hist_ids = np.maximum(global_idx - np.arange(self.obs_history - 1, -1, -1), start_b)

        # 2. 未来动作块 [t .. t + k - 1]，越过本集终点则用末帧右钳位并标记 action_is_pad=True！
        act_ids_raw = global_idx + np.arange(self.k)
        action_is_pad = act_ids_raw >= end_b
        act_ids_safe = np.minimum(act_ids_raw, end_b - 1)

        act_chunk = self.actions[act_ids_safe]
        return {
            "episode_index": np.array(self.ep_idx[global_idx], dtype=np.int64),
            "observation.state_seq": self.states[hist_ids],  # [T_o, d_s]
            "action": act_chunk,  # [k, d_a]
            "action_norm": self.normalize_action_q01_q99(act_chunk),
            "action_is_pad": action_is_pad,  # [k] bool
        }


def main() -> None:
    print("=" * 78)
    print("Phase 4 - 05: `LeRobotDataset` 规范构建、分位数统计量与防越界动作分块读取器")
    print("=" * 78)

    npz_src = ensure_phase3_demos_exist()
    ds_dir = get_output_dir(4) / "lerobot_pick_place"
    export_lerobot_dataset_dir(npz_src, ds_dir)

    ds = EpisodeSafeChunkDataset(ds_dir, chunk_size=16, obs_history=2)
    print(f"\n[1] `LeRobotDataset` 标准目录构建完成 ({ds_dir.relative_to(Path(__file__).resolve().parents[2])}):")
    print(f"  • 总集数: {ds.info['total_episodes']} 集 | 总帧数: {len(ds)} 帧 | FPS: {ds.info['fps']} Hz")
    print(f"  • 已生成元数据契约: meta/info.json, meta/stats.json, meta/tasks.jsonl, meta/episodes.jsonl")

    # 2. 严格检验跨 Episode 边界保护（取 Episode #0 倒数第 4 帧做切片对比！）
    ep0_end = int(ds.ep_end[0])
    boundary_idx = ep0_end - 4  # 距离 Episode #0 结束仅剩 4 步，而后 12 步在原始表中属于 Episode #1！

    sample_safe = ds[boundary_idx]
    chunk_safe = sample_safe["action"]
    pad_mask = sample_safe["action_is_pad"]
    chunk_buggy = ds.get_naive_buggy_chunk(boundary_idx)

    # 检验：① 前 4 步为 False，后 12 步严格标记为 True；② 安全块尾部保持本集末帧（松爪退避 -1.0），而错误块串入了下一集的数据！
    expected_mask = np.array([False] * 4 + [True] * 12)
    assert np.array_equal(pad_mask, expected_mask), f"Wrong pad mask: {pad_mask}"
    assert np.allclose(chunk_safe[4:], ds.actions[ep0_end - 1]), "Padded tail must hold Episode #0 final action!"
    cross_ep_contamination = float(np.max(np.abs(chunk_buggy[4:] - chunk_safe[4:])))
    assert cross_ep_contamination > 0.2, "Expected naive slicing to leak Episode #1 actions!"

    print(f"\n[2] 跨 Episode 边界切片防污染自检 (采样点 global_idx={boundary_idx}, 距 Ep#0 结束剩 4 帧):")
    print(f"  ✓ `action_is_pad` 掩码精确生成 : {pad_mask.astype(int).tolist()}")
    print(f"  ⚠️ 朴素越界切片串入下一集动作最大跳变误差 : {cross_ep_contamination:.3f} (会导致真机在任务结束瞬间猛甩回起点！)")
    print("  ✓ `EpisodeSafeChunkDataset` 严格钳位本集末帧，零跨集污染！")

    # 3. 可视化：左图跨 Episode 边界处朴素切片串扰 vs 安全钳位 + Mask 阴影，右图全数据集状态分布与 q01/q99 统计界
    fig = plt.figure(figsize=(14.5, 5.2))

    ax1 = fig.add_subplot(1, 2, 1)
    steps_k = np.arange(ds.k)
    ax1.plot(steps_k, chunk_buggy[:, 1], "o--", color="#e74c3c", lw=2.2, label="Buggy Slice `actions[t:t+16]` (Leaks Ep#1!)")
    ax1.plot(steps_k, chunk_safe[:, 1], "s-", color="#27ae60", lw=2.5, label="Safe Clamped Chunk `action[:, dy]`")
    ax1.axvspan(3.5, 15.5, color="#f39c12", alpha=0.22, label="Padded Region (`action_is_pad = True`)")
    ax1.axvline(3.5, color="#c0392b", ls=":", lw=1.5)
    ax1.set_title("Action Chunk Slicing Near Episode Boundary (t = L_0 - 4)", fontsize=10.6)
    ax1.set_xlabel("Chunk Horizon Step i (0 .. 15)")
    ax1.set_ylabel("Action dy Value")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.0)

    ax2 = fig.add_subplot(1, 2, 2)
    s_names = ds.info["features"]["observation.state"]["names"]
    s_mean = ds.stats["observation.state"]["mean"]
    s_q01 = ds.stats["observation.state"]["q01"]
    s_q99 = ds.stats["observation.state"]["q99"]
    xpos = np.arange(len(s_names))
    ax2.errorbar(
        xpos,
        s_mean,
        yerr=[np.array(s_mean) - np.array(s_q01), np.array(s_q99) - np.array(s_mean)],
        fmt="o",
        color="#2980b9",
        ecolor="#34495e",
        elinewidth=2.2,
        capsize=5,
        label="Mean with [q01, q99] Quantile Range",
    )
    ax2.set_xticks(xpos, s_names, rotation=20)
    ax2.set_title("Embedded `meta/stats.json` State Distribution Profile", fontsize=10.6)
    ax2.set_ylabel("Physical Value (m)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    print("\n[3] 保存 LeRobotDataset 边界保护与统计量分布图:")
    save_fig(fig, phase=4, filename="05_lerobot_chunk_boundary_padding.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 训练 ACT 或 Transformer 动作专家时，`action_is_pad == True` 的位置在损失函数中该如何处理？")
    print("A1: 视任务需求有两种工业做法：1) 若希望机器人在到达终点后学会主动保持静止，可保留末帧驻留监督；")
    print("    2) 若演示是在运动中途被人为按下停止键截断的，则必须用 `~action_is_pad` 掩码屏蔽填充部分的重建损失！")
    print("\nQ2: 为什么 π0 与 OpenVLA 普遍用 `[q01, q99]` 分位数归一化代替传统的 `[min, max]` 归一化？")
    print("A2: 遥操作数据集中难免混入 1~2 帧偶发传感器毛刺或猛甩极值（比正常动作大 5 倍）；若用 `min/max`，99% 的正常精细动作")
    print("    都会被挤压到 `[-0.2, 0.2]` 狭窄区间损失分辨率，而 `q01/q99` 对 1% 离群值天然免疫！")


if __name__ == "__main__":
    main()
