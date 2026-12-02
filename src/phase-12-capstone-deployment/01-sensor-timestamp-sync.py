"""
01 - 多传感器时间戳软同步与在线健康监控：单调时钟内插对齐、晶振漂移补偿与掉帧熔断面板
====================================================================================================

概念引入（为什么真机数采时不能简单写一行 `obs = (cam.read(), arm.get_qpos())`？）：
    真实桌面具身工作站挂载多路 30Hz USB/GMSL 相机与 500Hz CAN/串口机械臂，存在三大隐蔽时间陷阱：
      1. **USB 旧帧缓冲积压 (`BUFFERSIZE=5` 陷阱)**：默认驱动队列返回的是 `80~120ms` 前曝光的陈旧画面，
         若直接配对当前时刻的关节角，快速挥臂时产生 `> 30mm` 的“幻影错位标签 (Phantom Action-Obs Mismatch)”！
      2. **多相机异频相位差与偶发带宽掉帧**：腕部相机偶发卡顿 `125ms` 时，若不设 `|Δt| <= 20ms` 熔断丢帧，
         会把“顶部相机看杯子在左、腕部相机看杯子在右”的精神分裂帧写进 `LeRobotDataset`！
      3. **独立 MCU 晶振时钟线性漂移 (`~150 ppm`)**：长时连续运行数小时后传感器硬件计数器与主机 `monotonic_ns` 逐渐拉开偏差。
    本脚本从零实现工业级 **`MultiSensorSoftSynchronizer`**：以主相机真实曝光时刻 `t_exp` 为锚点，
    在 500Hz 本体环形缓冲中执行二分括号定位 + 关节线性内插 + 末端四元数 (`wxyz`) SLERP 球面内插，将对齐误差压进 `< 0.5mm`！
"""

from __future__ import annotations

import bisect
import math
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.transforms import matrix_to_quat, quat_to_matrix, rot_x, rot_z
from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：构建真实连续三维机械臂轨迹地面真值与多源异步抖动传感器流模拟器
# ============================================================================


def ground_truth_arm_state(t_sec: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    快速 8 字形抓取挥臂连续解析地面真值（峰值末端线速度 ~0.65 m/s）：
      - `qpos (6,)` : 6 轴关节角 (rad)
      - `ee_xyz (3,)`: 末端工具中心三维坐标 (m)
      - `ee_quat (4,)`: 末端姿态四元数 `wxyz`
    """
    w = 2.0 * math.pi * 0.75
    q = np.array(
        [
            0.45 * math.sin(w * t_sec),
            -0.55 + 0.28 * math.cos(w * t_sec),
            0.70 + 0.32 * math.sin(2.0 * w * t_sec),
            0.35 * math.cos(1.5 * w * t_sec),
            -0.40 * math.sin(w * t_sec),
            0.60 * math.sin(2.0 * w * t_sec),
        ],
        dtype=np.float64,
    )
    ee_xyz = np.array(
        [
            0.42 + 0.14 * math.sin(w * t_sec),
            0.16 * math.sin(2.0 * w * t_sec),
            0.26 + 0.08 * math.cos(w * t_sec),
        ],
        dtype=np.float64,
    )
    R_ee = rot_z(0.55 * math.sin(w * t_sec)) @ rot_x(math.pi + 0.35 * math.cos(1.5 * w * t_sec))
    ee_quat = matrix_to_quat(R_ee)
    return q, ee_xyz, ee_quat


def quat_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """四元数 (`wxyz`) 最短弧球面线性内插 (SLERP)，处理符号双覆盖 `q ≡ -q`"""
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        out = (1.0 - alpha) * a + alpha * b
        return out / np.linalg.norm(out)
    theta_0 = math.acos(dot)
    sin_0 = math.sin(theta_0)
    w0 = math.sin((1.0 - alpha) * theta_0) / sin_0
    w1 = math.sin(alpha * theta_0) / sin_0
    return w0 * a + w1 * b


@dataclass
class JointPacket:
    host_mono_ns: int
    mcu_clock_us: float
    qpos: np.ndarray
    ee_xyz: np.ndarray
    ee_quat: np.ndarray


@dataclass
class CameraFrameMeta:
    cam_name: str
    frame_id: int
    exposure_mono_ns: int
    arrival_mono_ns: int
    marker_xyz_in_image: np.ndarray  # 画面中拍摄到的真实夹爪位置


# ============================================================================
# 第二部分：高频本体环形缓冲 + 双相机曝光锚定软同步与在线丢帧熔断器
# ============================================================================


class MonotonicJointRingBuffer:
    """500Hz 本体状态单调时钟缓冲区：支持任意历史曝光时刻 `t_query_ns` 的微秒级内插查询"""

    def __init__(self, capacity: int = 4096) -> None:
        self.capacity = capacity
        self.ts_ns: list[int] = []
        self.packets: list[JointPacket] = []

    def push(self, pkt: JointPacket) -> None:
        if self.ts_ns and pkt.host_mono_ns <= self.ts_ns[-1]:
            return
        self.ts_ns.append(pkt.host_mono_ns)
        self.packets.append(pkt)
        if len(self.ts_ns) > self.capacity:
            self.ts_ns.pop(0)
            self.packets.pop(0)

    def interpolate_at(self, query_ns: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """返回 `(q_interp, xyz_interp, quat_slerp, bracket_gap_ms)`"""
        idx = bisect.bisect_right(self.ts_ns, query_ns)
        if idx == 0:
            p = self.packets[0]
            return p.qpos.copy(), p.ee_xyz.copy(), p.ee_quat.copy(), abs(query_ns - p.host_mono_ns) * 1e-6
        if idx >= len(self.ts_ns):
            p = self.packets[-1]
            return p.qpos.copy(), p.ee_xyz.copy(), p.ee_quat.copy(), abs(query_ns - p.host_mono_ns) * 1e-6

        p0, p1 = self.packets[idx - 1], self.packets[idx]
        span_ns = float(p1.host_mono_ns - p0.host_mono_ns)
        alpha = (query_ns - p0.host_mono_ns) / max(1.0, span_ns)
        q_i = (1.0 - alpha) * p0.qpos + alpha * p1.qpos
        xyz_i = (1.0 - alpha) * p0.ee_xyz + alpha * p1.ee_xyz
        quat_i = quat_slerp_wxyz(p0.ee_quat, p1.ee_quat, alpha)
        return q_i, xyz_i, quat_i, span_ns * 1e-6


def estimate_clock_drift_ppm(host_ns: np.ndarray, mcu_us: np.ndarray) -> tuple[float, float]:
    """用最小二乘线性回归估计下位机 MCU 晶振相对主机单调时钟的频率漂移率 (ppm)"""
    t_host_s = (host_ns - host_ns[0]) * 1e-9
    t_mcu_s = (mcu_us - mcu_us[0]) * 1e-6
    A = np.column_stack([t_host_s, np.ones_like(t_host_s)])
    slope, intercept = np.linalg.lstsq(A, t_mcu_s - t_host_s, rcond=None)[0]
    return float(slope * 1e6), float(intercept * 1e3)


def simulate_workstation_streams(duration_s: float = 3.0, seed: int = 42) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    base_ns = 1_000_000_000_000  # 模拟 monotonic_ns 起点

    # 1. 生成 500Hz 机械臂关节流（含 ±0.15ms 总线抖动与 +145 ppm 下位机晶振快漂）
    joint_buf = MonotonicJointRingBuffer()
    n_joint = int(duration_s * 500)
    true_drift_ppm = 145.0
    host_ns_log, mcu_us_log = [], []

    for k in range(n_joint):
        t_true = k * 0.002 + float(rng.normal(0.0, 0.00015))
        t_true = max(0.0, t_true)
        q, xyz, quat = ground_truth_arm_state(t_true)
        h_ns = base_ns + int(round(t_true * 1e9))
        mcu_us = t_true * (1.0 + true_drift_ppm * 1e-6) * 1e6 + 350.0 + float(rng.normal(0.0, 8.0))
        joint_buf.push(JointPacket(h_ns, mcu_us, q, xyz, quat))
        host_ns_log.append(h_ns)
        mcu_us_log.append(mcu_us)

    # 2. 生成 30Hz 全局主相机流 (USB 传输延迟 15ms ± 1.5ms) + 模拟默认 `BUFFERSIZE=3` 积压旧帧队列！
    top_frames: list[CameraFrameMeta] = []
    t_top = 0.020
    fid = 0
    while t_top < duration_s - 0.05:
        t_exp = t_top + float(rng.normal(0.0, 0.0008))
        usb_delay = 0.015 + float(rng.uniform(0.0, 0.003))
        _, img_xyz, _ = ground_truth_arm_state(t_exp)
        top_frames.append(
            CameraFrameMeta(
                "top",
                fid,
                base_ns + int(round(t_exp * 1e9)),
                base_ns + int(round((t_exp + usb_delay) * 1e9)),
                img_xyz,
            )
        )
        t_top += 1.0 / 30.0
        fid += 1

    # 3. 生成 30Hz 腕部相机流：带 7ms 相位偏移，且在 t ∈ [1.35s, 1.50s] 突发 USB Hub 带宽争抢掉帧卡顿 130ms！
    wrist_frames: list[CameraFrameMeta] = []
    t_wr = 0.027
    wid = 0
    while t_wr < duration_s - 0.05:
        if 1.35 <= t_wr <= 1.48:
            # 模拟连续掉 4 帧！
            t_wr += 1.0 / 30.0
            continue
        t_exp = t_wr + float(rng.normal(0.0, 0.0010))
        usb_delay = 0.016 + float(rng.uniform(0.0, 0.003))
        _, img_xyz, _ = ground_truth_arm_state(t_exp)
        wrist_frames.append(
            CameraFrameMeta(
                "wrist",
                wid,
                base_ns + int(round(t_exp * 1e9)),
                base_ns + int(round((t_exp + usb_delay) * 1e9)),
                img_xyz,
            )
        )
        t_wr += 1.0 / 30.0
        wid += 1

    # 4. 对比评估：
    #    - 反面基线 (`Naive Unsynced FIFO`)：主相机积压 2 帧缓冲 (~66ms) + 到达时刻直接取最新关节包（共错位 ~82ms）！
    #    - 工业方案 (`Soft-Synced + Drop Guard`)：清空积压缓冲 (`BUFFERSIZE=1`) + 按 `t_exp` 双端内插本体 + `|Δt_cam| > 20ms` 坏帧熔断！
    naive_pos_errs_mm: list[float] = []
    synced_pos_errs_mm: list[float] = []
    synced_rot_errs_deg: list[float] = []
    cam_skew_ms_log: list[float] = []
    frame_times_s: list[float] = []
    dropped_flags: list[bool] = []

    wrist_exp_ns = [wf.exposure_mono_ns for wf in wrist_frames]

    for i in range(2, len(top_frames)):
        cur_top = top_frames[i]
        stale_buffered_top = top_frames[i - 2]  # 模拟未设 BUFFERSIZE=1 读到 2 帧前的积压画面！
        t_s = (cur_top.exposure_mono_ns - base_ns) * 1e-9
        frame_times_s.append(t_s)

        # (A) 朴素未同步读取：拿 `cur_top.arrival_mono_ns` 时刻最新本体配对 `stale_buffered_top` 的图像！
        _, xyz_at_arrival, _, _ = joint_buf.interpolate_at(cur_top.arrival_mono_ns)
        naive_err_mm = float(np.linalg.norm(xyz_at_arrival - stale_buffered_top.marker_xyz_in_image) * 1000.0)
        naive_pos_errs_mm.append(naive_err_mm)

        # (B) 查找最近一帧腕部相机并校验跨相机时间偏斜 |t_wrist - t_top| <= 20.0 ms
        w_pos = bisect.bisect_left(wrist_exp_ns, cur_top.exposure_mono_ns)
        cand_idx = [j for j in (w_pos - 1, w_pos) if 0 <= j < len(wrist_frames)]
        best_wr = min(cand_idx, key=lambda j: abs(wrist_exp_ns[j] - cur_top.exposure_mono_ns))
        skew_ms = abs(wrist_frames[best_wr].exposure_mono_ns - cur_top.exposure_mono_ns) * 1e-6
        cam_skew_ms_log.append(skew_ms)

        is_dropped = skew_ms > 20.0
        dropped_flags.append(is_dropped)

        # 用主相机真实曝光时间戳 `cur_top.exposure_mono_ns` 向 500Hz 关节环形缓冲内插！
        _, xyz_sync, quat_sync, _ = joint_buf.interpolate_at(cur_top.exposure_mono_ns)
        _, gt_xyz, gt_quat = ground_truth_arm_state(t_s)
        synced_pos_errs_mm.append(float(np.linalg.norm(xyz_sync - gt_xyz) * 1000.0))

        R_err = quat_to_matrix(gt_quat).T @ quat_to_matrix(quat_sync)
        cos_ang = min(1.0, max(-1.0, 0.5 * (float(np.trace(R_err)) - 1.0)))
        synced_rot_errs_deg.append(math.degrees(math.acos(cos_ang)))

    est_ppm, _ = estimate_clock_drift_ppm(np.array(host_ns_log), np.array(mcu_us_log))
    return {
        "times": np.array(frame_times_s),
        "naive_mm": np.array(naive_pos_errs_mm),
        "sync_mm": np.array(synced_pos_errs_mm),
        "sync_deg": np.array(synced_rot_errs_deg),
        "skew_ms": np.array(cam_skew_ms_log),
        "dropped": np.array(dropped_flags),
        "true_ppm": true_drift_ppm,
        "est_ppm": est_ppm,
    }


def main() -> None:
    print("=" * 78)
    print("Phase 12 - 01: 多传感器时间戳软同步、SLERP 内插对齐与 USB 掉帧在线熔断监控")
    print("=" * 78)

    res = simulate_workstation_streams()
    naive_mean = float(np.mean(res["naive_mm"]))   # type: ignore[arg-type]
    naive_peak = float(np.max(res["naive_mm"]))    # type: ignore[arg-type]
    sync_mean = float(np.mean(res["sync_mm"]))     # type: ignore[arg-type]
    sync_deg = float(np.mean(res["sync_deg"]))     # type: ignore[arg-type]
    n_dropped = int(np.sum(res["dropped"]))        # type: ignore[arg-type]
    ppm_err = abs(float(res["est_ppm"]) - float(res["true_ppm"]))  # type: ignore[arg-type]

    print("\n[1] 视觉—本体跨模态空间对齐误差实测 (峰值挥臂速度 ~0.65 m/s):")
    print(f"  💀 朴素未同步读取 (积压旧帧 + 到达时刻本体) : 均值错位 = **{naive_mean:5.2f} mm** | 峰值幻影偏差 = **{naive_peak:5.2f} mm**！")
    print(f"  ✓ 曝光锚定 500Hz 双端内插 (`Linear + SLERP`) : 均值错位 = **{sync_mean:5.4f} mm** | 姿态内插误差 = **{sync_deg:.4f}°** (精度提升 {naive_mean / max(1e-6, sync_mean):.0f} 倍！)")

    print("\n[2] 在线传感器健康监控与 MCU 晶振漂移辨识:")
    print(f"  🚨 检测到 t ∈ [1.35s, 1.48s] 腕部相机 USB 带宽卡顿 : 自动熔断拦截坏帧 = **{n_dropped} 帧** (`|Δt_cam| > 20ms`，零脏数据入库！)")
    print(f"  ⏱️ 下位机晶振漂移在线回归估计 : 真值 = {float(res['true_ppm']):.1f} ppm | 辨识值 = **{float(res['est_ppm']):.2f} ppm** (误差 {ppm_err:.2f} ppm)")

    assert naive_mean > 25.0 and sync_mean < 0.25, f"Sync precision check failed: naive={naive_mean}, sync={sync_mean}"
    assert n_dropped >= 3, f"Stale frame detector missed USB drop burst: dropped={n_dropped}"
    assert ppm_err < 3.0, f"Clock drift estimator inaccurate: err={ppm_err}"

    # 三合一监控仪表盘可视化
    t_arr = np.asarray(res["times"])
    naive_arr = np.asarray(res["naive_mm"])
    sync_arr = np.asarray(res["sync_mm"])
    skew_arr = np.asarray(res["skew_ms"])
    drop_arr = np.asarray(res["dropped"])

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9))

    axes[0].plot(t_arr, naive_arr, "--", color="#e74c3c", lw=2.2, label=f"Unsynced Buffered Read (Mean={naive_mean:.1f}mm)")
    axes[0].plot(t_arr, sync_arr, "-", color="#27ae60", lw=2.5, label=f"Exposure-Interpolated Sync (Mean={sync_mean:.3f}mm)")
    axes[0].set_title("Action-Observation Spatial Alignment Error", fontsize=10.2)
    axes[0].set_xlabel("Monotonic Timeline (s)")
    axes[0].set_ylabel("3D End-Effector Mismatch (mm)")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8.0)

    axes[1].plot(t_arr, skew_arr, "o-", color="#2980b9", lw=1.9, ms=3.8, label="|t_wrist - t_top| Inter-Cam Skew")
    axes[1].axhline(20.0, color="#c0392b", ls="--", lw=1.8, label="Max Skew Circuit Breaker (20 ms)")
    if np.any(drop_arr):
        axes[1].scatter(t_arr[drop_arr], skew_arr[drop_arr], s=95, color="#e74c3c", zorder=6, label="Dropped Corrupted Pairs!")
    axes[1].axvspan(1.35, 1.48, color="#f39c12", alpha=0.18, label="USB Hub Bandwidth Stall")
    axes[1].set_title("Multi-Camera Skew & Stale-Frame Breaker", fontsize=10.2)
    axes[1].set_xlabel("Monotonic Timeline (s)")
    axes[1].set_ylabel("Camera Timestamp Skew (ms)")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="upper left", fontsize=7.6)

    axes[2].bar(
        ["Naive FIFO Read\n(BUFFERSIZE=3 + Arrival q)", "Exposure-Anchored\n500Hz RingBuffer Interp"],
        [naive_mean, sync_mean],
        color=["#e74c3c", "#27ae60"],
        width=0.46,
    )
    axes[2].set_yscale("log")
    axes[2].set_title("Log-Scale Alignment Error Comparison (mm)", fontsize=10.2)
    axes[2].set_ylabel("Mean 3D Position Mismatch (mm, Log Scale)")
    axes[2].grid(True, which="both", axis="y", ls="--", alpha=0.35)

    fig.tight_layout()
    print("\n[3] 保存多传感器时间同步与丢帧熔断监控面板:")
    save_fig(fig, phase=12, filename="01_sensor_timestamp_sync_panel.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么采集真机演示前，必须强制关闭所有 USB 相机的自动曝光 (`Auto-Exposure`) 与自动白平衡？")
    print("A1: 到了傍晚或阴影遮挡时，自动曝光会把快门拉长到 `33ms` 以上：不仅导致快速移动的夹爪糊成残影，")
    print("    还会使有效曝光中心时刻向后漂移十几毫秒并拖垮帧率，直接导致白天训好的模型晚上抓取全偏！")
    print("\nQ2: 组装观测字典时，为什么应当“以 30Hz 视觉帧时间戳为锚点去内插 500Hz 关节角”，而不是反过来对图像做像素插值？")
    print("A2: 关节角与 `SE(3)` 位姿位于低维光滑流形上，`2ms` 间隔内的线性/SLERP 内插误差小于 `0.1mm`；")
    print("    而对两帧 RGB 图像做线性混合只会制造重影鬼影，彻底破坏视觉编码器的边缘特征！")


if __name__ == "__main__":
    main()
