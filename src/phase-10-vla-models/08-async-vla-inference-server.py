"""
08 - 里程碑实战项目 9：异步 VLA 流式推理服务器与实时动作分块融合 (Real-Time Chunking, RTC) 消除 120ms 顿挫
================================================================================================================

概念引入（当 3B VLA 推理一帧要花 120ms，如何让 50Hz 机械臂丝滑端起满满一杯水一滴不洒？）：
    设底层控制频率 50 Hz（每步 `Δt = 20 ms`），远端 GPU 服务器跑一次完整 VLA 动作块（`k = 20` 步 = 400 ms）耗时
    `T_inf = 120 ms`（折合 **`d = 6` 个控制周期**的固有推理延迟！）。本毕业级脚本定量对比三种部署架构：
      1. ❌ **同步阻塞模式 (`Synchronous Blocking`)**：
         跑完 20 步动作 -> 机械臂原地急刹冻结干等 120 ms 等新块返回 -> 再猛冲跑下 20 步！速度呈剧烈锯齿归零，水杯当场泼洒！
      2. ⚠️ **朴素未对齐异步预取 (`Naive Unaligned Async`)**：
         后台提前算新块，但收到时刻 `t_req + d` 返回的新块时，**忘了剪掉已经在后台推理期间流逝掉的前 `d=6` 步过期动作**，
         直接从 `new_chunk[0]` 开始执行 -> 机械臂每隔 0.3 秒就往回倒退瞬移一截！
      3. ✅ **工业级 Real-Time Chunking (`RTC: Delay-Compensated Truncation + Cosine Cross-Fade`)**：
         • 在旧块还剩 `10` 步时提前异步触发推理请求（附带时间戳 `t_req`）；
         • 在 `t_arr = t_req + d` 收到新块时，**精准丢弃头 `d = 6` 步过期前缀**，从 `new_chunk[d]` 对齐当前物理时刻！
         • 在交接重叠窗口 (`W = 4` 步) 上用半余弦窗 `0.5 * (1 - cos(π u))` 将旧块尾部与新块平滑交叉淡入淡出 ——
           **实现 0 ms 停顿等待、零相位回跳、加速度全程连续的丝滑 50Hz 流式控制**！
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
# 第一部分：模拟带 120ms (`d = 6` 步 @ 50Hz) 推理延迟的远端 VLA 动作块生成服务
# ============================================================================


class SimulatedRemoteVLAServer:
    """
    模拟在时刻 `t_req` 拍下相机画面后，经过 `inference_delay_steps = 6` (`120 ms`) 返回自 `t_req` 起未来 `k = 24` 步动作块：
      - 目标物理轨迹：匀速圆周/正弦平滑追踪移动水杯 `p*(t)`，叠加轻微感知抖动模拟真实多次去噪之间的微幅轨迹分歧！
    """

    def __init__(self, chunk_size: int = 24, delay_steps: int = 6, dt: float = 0.02, seed: int = 42) -> None:
        self.k = chunk_size
        self.d = delay_steps
        self.dt = dt
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def ground_truth_target(t_sec: np.ndarray) -> np.ndarray:
        # 平滑 2D S 型端水轨迹：x 匀速前进，y 正弦绕障
        x = 0.22 * t_sec
        y = 0.12 * np.sin(2.0 * math.pi * 0.45 * t_sec)
        return np.stack([x, y], axis=-1)

    def query_chunk_from_snapshot(self, t_req_step: int) -> np.ndarray:
        """基于 `t_req_step` 时刻的观测，预测 `[t_req, t_req + 1, ..., t_req + k - 1]` 共 k 步理想位置"""
        future_steps = np.arange(t_req_step, t_req_step + self.k)
        t_vec = future_steps * self.dt
        clean_chunk = self.ground_truth_target(t_vec)
        # 模拟相邻两次扩散/流匹配采样之间的 ±3mm 轻微多模态轨迹偏移（检验跨块切换平滑器的消跳变本领！）
        chunk_bias = self.rng.normal(0.0, 0.003, size=(1, 2))
        return clean_chunk + chunk_bias


# ============================================================================
# 第二部分：三种端侧 50Hz 控制循环状态机实测对决（阻塞 vs 未对齐异步 vs RTC 流式融合）
# ============================================================================


def simulate_synchronous_blocking(server: SimulatedRemoteVLAServer, total_ctrl_steps: int = 120) -> dict[str, np.ndarray]:
    """❌ 模式 1：跑完一整块 (exec_len=16 步) -> 停机死等 d=6 步 (120ms) 拿新块 -> 继续跑！"""
    exec_len = 16
    pos_cur = server.ground_truth_target(np.array([0.0]))[0]
    pos_log, vel_log = [], []

    # 注意：阻塞停顿期间物理真实时间仍在流逝！
    phys_step = 0
    while phys_step < total_ctrl_steps:
        # 1) 发起同步阻塞请求：原地冻结 d = 6 个物理控制周期！
        chunk = server.query_chunk_from_snapshot(phys_step)
        for _ in range(server.d):
            if phys_step >= total_ctrl_steps:
                break
            pos_log.append(pos_cur.copy())
            vel_log.append(np.zeros(2))  # 冻结等待期间速度跌落为 0！
            phys_step += 1

        # 2) 收到返回块后执行 exec_len 步（更糟的是返回块已整体滞后了 d 步！）
        for i in range(exec_len):
            if phys_step >= total_ctrl_steps:
                break
            next_p = chunk[i]
            vel = (next_p - pos_cur) / server.dt
            pos_cur = next_p.copy()
            pos_log.append(pos_cur.copy())
            vel_log.append(vel)
            phys_step += 1

    return {"pos": np.array(pos_log), "vel": np.array(vel_log)}


def simulate_naive_unaligned_async(server: SimulatedRemoteVLAServer, total_ctrl_steps: int = 120) -> dict[str, np.ndarray]:
    """⚠️ 模式 2：后台异步提前预取（零停顿等待），但新块到达时忘了砍掉头 d=6 步过期前缀，直接从索引 0 执行！"""
    refresh_period = 14
    active_chunk = server.query_chunk_from_snapshot(0)
    chunk_ptr = 0
    pending_req: tuple[int, np.ndarray] | None = None

    pos_cur = active_chunk[0].copy()
    pos_log, vel_log = [], []

    for step in range(total_ctrl_steps):
        # 每隔 refresh_period 步在后台发起异步推理请求（将在 step + d 时刻返回！）
        if step > 0 and step % refresh_period == 0:
            pending_req = (step + server.d, server.query_chunk_from_snapshot(step))

        if pending_req is not None and step == pending_req[0]:
            active_chunk = pending_req[1]
            chunk_ptr = 0  # 💀 致命 Bug：此时物理时间已是 t_req + d，却从 t_req 对应的索引 0 开始读，时光倒流回跳！
            pending_req = None

        target_p = active_chunk[min(chunk_ptr, server.k - 1)]
        vel = (target_p - pos_cur) / server.dt if step > 0 else np.zeros(2)
        pos_cur = target_p.copy()
        chunk_ptr += 1
        pos_log.append(pos_cur.copy())
        vel_log.append(vel)

    return {"pos": np.array(pos_log), "vel": np.array(vel_log)}


def simulate_rtc_streaming_client(
    server: SimulatedRemoteVLAServer, total_ctrl_steps: int = 120, blend_window: int = 7
) -> dict[str, np.ndarray]:
    """
    ✅ 模式 3 (Real-Time Chunking, Black et al. 2025)：
      1) 在旧块耗尽前提前 `d + blend_window` 步后台异步发起新块推理；
      2) 在 `t_arr = t_req + d` 收到新块时，严格按 `offset = step - t_req = d` 砍掉过期头 `d` 步！
      3) 在接下来的 `blend_window = 5` 步内，用半余弦权重 `w(u) = 0.5 * (1 - cos(π u))` 将旧块剩余预测与新块平滑缝合！
    """
    refresh_period = 11  # 确保 k=24 >= refresh_period(11) + d(6) + blend_window(7) 永不断粮！
    active_chunk = server.query_chunk_from_snapshot(0)
    active_t_req = 0

    prev_chunk: np.ndarray | None = None
    prev_t_req = 0
    blend_remaining = 0

    pending: tuple[int, int, np.ndarray] | None = None  # (arrival_step, req_step, chunk)
    pos_cur = active_chunk[0].copy()
    pos_log, vel_log = [], []

    for step in range(total_ctrl_steps):
        if step > 0 and step % refresh_period == 0 and pending is None:
            pending = (step + server.d, step, server.query_chunk_from_snapshot(step))

        if pending is not None and step == pending[0]:
            # 新块准时送达！将当前旧块退居为过渡基准 `prev_chunk`，启动余弦交叉淡入淡出窗口！
            prev_chunk = active_chunk
            prev_t_req = active_t_req
            active_t_req = pending[1]
            active_chunk = pending[2]
            blend_remaining = blend_window
            pending = None

        # 精确时间戳对齐索引：`idx_new = step - active_t_req`（在到达首帧恰等于 d=6，精准跳过过期前缀！）
        idx_new = min(step - active_t_req, server.k - 1)
        p_new = active_chunk[idx_new]

        if blend_remaining > 0 and prev_chunk is not None:
            idx_old = min(step - prev_t_req, server.k - 1)
            p_old = prev_chunk[idx_old]
            # 半余弦平滑过渡：u 从 1/W 递增至 1.0
            u = (blend_window - blend_remaining + 1) / float(blend_window)
            w_new = 0.5 * (1.0 - math.cos(math.pi * u))
            target_p = (1.0 - w_new) * p_old + w_new * p_new
            blend_remaining -= 1
        else:
            target_p = p_new

        vel = (target_p - pos_cur) / server.dt if step > 0 else np.array([0.22, 0.0])
        pos_cur = target_p.copy()
        pos_log.append(pos_cur.copy())
        vel_log.append(vel)

    return {"pos": np.array(pos_log), "vel": np.array(vel_log)}


def main() -> None:
    print("=" * 78)
    print("Phase 10 - 08: 里程碑项目 9 —— 异步 VLA 流式推理与 Real-Time Chunking 消除 120ms 顿挫")
    print("=" * 78)

    N_steps = 120  # 2.4 秒 @ 50Hz
    dt = 0.02
    t_axis = np.arange(N_steps) * dt
    gt_pos = SimulatedRemoteVLAServer.ground_truth_target(t_axis)

    res_sync = simulate_synchronous_blocking(SimulatedRemoteVLAServer(seed=42), N_steps)
    res_naive = simulate_naive_unaligned_async(SimulatedRemoteVLAServer(seed=42), N_steps)
    res_rtc = simulate_rtc_streaming_client(SimulatedRemoteVLAServer(seed=42), N_steps)

    def eval_metrics(r: dict[str, np.ndarray]) -> tuple[float, float, float]:
        pos_rmse_cm = float(np.sqrt(np.mean(np.sum((r["pos"] - gt_pos) ** 2, axis=-1))) * 100.0)
        vx = r["vel"][4:, 0]
        min_vx = float(np.min(vx))  # < 0 说明倒车回跳；== 0 说明停顿卡死；≈ +0.22 m/s 说明全程匀速丝滑！
        acc_peak = float(np.max(np.linalg.norm(np.diff(r["vel"][3:], axis=0) / dt, axis=-1)))
        return pos_rmse_cm, min_vx, acc_peak

    err_sync, minv_sync, acc_sync = eval_metrics(res_sync)
    err_naive, minv_naive, acc_naive = eval_metrics(res_naive)
    err_rtc, minv_rtc, acc_rtc = eval_metrics(res_rtc)

    # 严格物理断言：
    # 1) 同步阻塞每隔 16 步停机卡死 (`min_vx == 0.0`)；
    # 2) 未对齐异步每次换块往后倒车瞬移 (`min_vx < -0.5 m/s`！)；
    # 3) RTC 全程保持正向匀速 (`min_vx > +0.14 m/s`)，跟踪误差 < 1.0 cm，峰值冲击加速度降低 5 倍以上！
    assert minv_sync == 0.0, "Synchronous blocking must stall to 0 velocity during 120ms inference!"
    assert minv_naive < -0.5, f"Unaligned async should jump backwards when replaying stale prefix, got min_vx={minv_naive:.2f}"
    assert minv_rtc > 0.12 and err_rtc < 1.0 and acc_rtc < 0.22 * acc_sync and acc_rtc < 0.15 * acc_naive

    print("\n[1] 50Hz 机械臂在 120ms (`d = 6` 步) 大模型推理延迟下的端水稳定性实测对比:")
    print(f"  {'流式部署架构':<28} | {'轨迹跟踪 RMSE':>14} | {'最低前进速度 v_min':>18} | {'峰值冲击加速度 a_max':>20}")
    print("  " + "-" * 88)
    print(f"  {'❌ 同步阻塞 (Sync Blocking)':<26} | {err_sync:11.2f} cm | {minv_sync:14.2f} m/s | {acc_sync:16.2f} m/s² (急刹泼水！)")
    print(f"  {'⚠️ 异步未截断 (Unaligned)':<26} | {err_naive:11.2f} cm | {minv_naive:14.2f} m/s | {acc_naive:16.2f} m/s² (时光倒流闪回！)")
    print(f"  {'✅ RTC 延迟截断+余弦融合':<26} | **{err_rtc:9.2f} cm** | **{minv_rtc:12.2f} m/s** | **{acc_rtc:14.2f} m/s²** (如丝般顺滑！)")

    # 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.9))

    axes[0].plot(t_axis, gt_pos[:, 0], "k:", lw=2.0, label="Ideal Continuous Target X(t)")
    axes[0].plot(t_axis, res_sync["pos"][:, 0], "--", color="#e74c3c", lw=2.1, label="Sync Blocking (Staircase Stalls!)")
    axes[0].plot(t_axis, res_naive["pos"][:, 0], "-.", color="#e67e22", lw=2.0, label="Unaligned Async (Sawtooth Back-Jumps!)")
    axes[0].plot(t_axis, res_rtc["pos"][:, 0], "-", color="#27ae60", lw=2.6, label=f"RTC Async Streaming (RMSE={err_rtc:.2f}cm)")
    axes[0].set_title("Forward Position X(t) Under 120ms VLA Latency", fontsize=10.2)
    axes[0].set_xlabel("Physical Time (s)")
    axes[0].set_ylabel("End-Effector X Position (m)")
    axes[0].grid(True, ls="--", alpha=0.35)
    axes[0].legend(loc="upper left", fontsize=7.8)

    axes[1].axhline(0.22, color="black", ls=":", lw=1.6, label="Nominal Speed (0.22 m/s)")
    axes[1].plot(t_axis, res_sync["vel"][:, 0], "--", color="#e74c3c", lw=1.8, alpha=0.85, label="Sync Blocking (Drops to 0 Every 0.4s!)")
    axes[1].plot(t_axis, res_naive["vel"][:, 0], "-.", color="#e67e22", lw=1.6, alpha=0.8, label="Unaligned Async (Negative Spike!)")
    axes[1].plot(t_axis, res_rtc["vel"][:, 0], "-", color="#27ae60", lw=2.6, label="RTC Cosine Cross-Fade (Zero Stall!)")
    axes[1].set_ylim(-0.65, 0.55)
    axes[1].set_title("Forward Velocity v_x(t) Continuity (Cup-Spill Test)", fontsize=10.2)
    axes[1].set_xlabel("Physical Time (s)")
    axes[1].set_ylabel("Forward Velocity v_x (m/s)")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=7.6)

    axes[2].plot(gt_pos[:, 0], gt_pos[:, 1], "k:", lw=2.0, label="Ideal S-Curve")
    axes[2].plot(res_naive["pos"][:, 0], res_naive["pos"][:, 1], "--", color="#e67e22", lw=1.6, alpha=0.75, label="Unaligned Async Path")
    axes[2].plot(res_rtc["pos"][:, 0], res_rtc["pos"][:, 1], "-", color="#27ae60", lw=2.6, label="RTC Delay-Truncated + Blended Path")
    axes[2].set_title("2D Tabletop S-Curve Tracking Fidelity", fontsize=10.2)
    axes[2].set_xlabel("Tabletop X (m)")
    axes[2].set_ylabel("Tabletop Y (m)")
    axes[2].set_aspect("equal")
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    print("\n[2] 保存异步 VLA 流式推理与 RTC 平滑过渡三联图:")
    save_fig(fig, phase=10, filename="08_async_vla_rtc_streaming.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 如果局域网 Wi-Fi 偶发抖动，使得某一次推理耗时从平时的 `120 ms (6步)` 突然拉长到了 `180 ms (9步)`，RTC 客户端怎么自适应？")
    print("A1: 绝不能写死固定截断常数 `6`！客户端只需给每次请求打上发出时刻的单调递增控制帧号 `req_step_id`，")
    print("    新块到达时动态计算真实流逝步数 `d_actual = current_step_id - req_step_id`（只要 `k > refresh_period + d_max` 留足缓冲余量），")
    print("    自动跳过前 `d_actual = 9` 步即可毫秒不差对齐物理世界！")
    print("\nQ2: 原论文 Real-Time Chunking (Black et al., 2025) 除了客户端余弦混合外，还在服务端流匹配去噪内部做了一步什么更彻底的操作？")
    print("A2: **测试时流修复引导 (Flow Inpainting / Guided Prefix Freezing)**！服务端知道未来 `d ~ d+W` 这几步机器人已经在执行旧块尾部了，")
    print("    于是在 10 步欧拉积分的每一步把新块的前缀强制软锚定在旧块即将走完的轨迹上，使新生成的后续轨迹从根源上与当前惯性天衣无缝衔接！")


if __name__ == "__main__":
    main()
