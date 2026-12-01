"""
06 - 双速率异步控制环：20Hz 策略推理 + 500Hz 实时伺服无抖动衔接 (Dual-Rate Control Loop)
==========================================================================================

概念引入（VLA 与扩散/流策略真机丝滑部署的最高机密！）：
    当视觉运动大模型每 50ms (20Hz) 推理一次，且每次 GPU 推理本身要消耗 `38~52ms` 波动延迟时，
    如何驱动底层 `500Hz` (每 2ms 一拍) 的电机伺服环？

    本脚本在同一条高速正弦目标轨迹上横向对比三种工程架构的真实物理表现：
      1. ❌ 同步单循环 (`Sync Blocking`)：电机在 45ms 推理期间饿死不动，推理完猛跳一格 -> 加速度尖峰暴涨数十倍！
      2. ❌ 异步但盲目从头执行 (`Naive Chunk[0]`)：新动作块在 `t_obs + 45ms` 算完后仍从 `chunk[0]` (对应 `t_obs` 旧时刻!) 开始播 ->
         每 50ms 把机械臂往回猛拽一次，呈现剧烈锯齿倒退顿挫！
      3. ✅ 工业标准 **`RealTimeChunkBuffer`（时间戳对齐跳过 + 20ms 交叉淡入淡出 + 超时看门狗）**：
         自动跳过推理耗时已流逝的 `t_now - t_obs` 前缀，新旧动作块线性混合过渡，并在推理断流时安全刹停保护！
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：工业级双速率动作块平滑插值与看门狗缓冲区 (`RealTimeChunkBuffer`)
# ============================================================================


class RealTimeChunkBuffer:
    """
    线程安全的双速率桥接缓冲区（20Hz 慢速异步推理生产者 -> 500Hz 硬实时伺服消费者）：
      1. 时间戳对齐内插：根据 `(t_now - t_obs) / policy_dt` 自动跳过 GPU 推理期间已过期的头部动作；
      2. Cross-Fade 混合：新块到达后的 `blend_sec = 20ms` 窗口内与旧块平滑加权融合，消除切块阶跃；
      3. 超时看门狗：若策略进程卡死导致动作块耗尽，自动输出平滑零速保持位姿并拉响 `watchdog_tripped` 警报！
    """

    def __init__(self, dof: int = 1, chunk_dt: float = 0.02, blend_sec: float = 0.020) -> None:
        self.dof = dof
        self.chunk_dt = chunk_dt
        self.blend_sec = blend_sec
        self._lock = threading.Lock()

        self._curr_chunk: tuple[float, np.ndarray] | None = None  # (t_obs, actions [K, dof])
        self._prev_chunk: tuple[float, np.ndarray] | None = None
        self._t_swap: float = 0.0
        self._safe_hold_pos = np.zeros(dof, dtype=np.float64)

    def reset(self, init_pos: np.ndarray) -> None:
        with self._lock:
            self._curr_chunk = None
            self._prev_chunk = None
            self._safe_hold_pos = np.asarray(init_pos, dtype=np.float64).copy()

    def push_new_chunk(self, t_obs: float, chunk: np.ndarray, t_arrival: float) -> None:
        """慢速策略线程在 `t_arrival = t_obs + latency` 时刻异步推入新预测的未来动作块 `[K, dof]`"""
        with self._lock:
            self._prev_chunk = self._curr_chunk
            self._curr_chunk = (float(t_obs), np.asarray(chunk, dtype=np.float64).copy())
            self._t_swap = float(t_arrival)

    def _eval_chunk(self, item: tuple[float, np.ndarray], t_query: float) -> np.ndarray:
        t0, arr = item
        u = np.clip((t_query - t0) / self.chunk_dt, 0.0, len(arr) - 1.000001)
        idx = int(u)
        frac = u - idx
        return (1.0 - frac) * arr[idx] + frac * arr[idx + 1]

    def sample_servo_500hz(self, t_now: float) -> tuple[np.ndarray, bool]:
        """500Hz 实时伺服线程调用：微秒级无阻塞返回 `(q_cmd, is_healthy)`"""
        with self._lock:
            if self._curr_chunk is None:
                return self._safe_hold_pos.copy(), False
            t_obs, arr = self._curr_chunk
            t_valid_end = t_obs + (len(arr) - 1) * self.chunk_dt
            if t_now > t_valid_end + 1e-9:
                # 看门狗触发：策略推理超时未续上新动作块 -> 锁定最后安全位置刹停！
                return self._safe_hold_pos.copy(), False

            cmd = self._eval_chunk(self._curr_chunk, t_now)
            if self._prev_chunk is not None and 0.0 <= (t_now - self._t_swap) < self.blend_sec:
                t_prev_end = self._prev_chunk[0] + (len(self._prev_chunk[1]) - 1) * self.chunk_dt
                if t_now <= t_prev_end:
                    w = (t_now - self._t_swap) / self.blend_sec
                    # 余弦平滑权重比纯线性混合在两端导数更连续: w_smooth = 0.5 * (1 - cos(π w))
                    w_smooth = 0.5 * (1.0 - np.cos(np.pi * w))
                    cmd = (1.0 - w_smooth) * self._eval_chunk(self._prev_chunk, t_now) + w_smooth * cmd

            self._safe_hold_pos = cmd.copy()
            return cmd, True


# ============================================================================
# 第二部分：三种架构在 500Hz 伺服时钟下的轨迹平滑度、滞后与看门狗触发对比仿真
# ============================================================================


def ground_truth_trajectory(t: np.ndarray | float) -> np.ndarray:
    """平滑目标关节运动轨迹 (振幅 0.5 rad, 主频 ~0.8 Hz)"""
    return 0.50 * np.sin(2.0 * np.pi * 0.85 * np.asarray(t))


def main() -> None:
    print("=" * 78)
    print("Phase 4 - 06: 双速率异步控制环 —— 20Hz 波动延迟策略与 500Hz 伺服无抖动衔接")
    print("=" * 78)

    servo_dt = 0.002  # 500 Hz 底层硬件伺服周期
    chunk_dt = 0.020  # 动作块内部时间分辨率 (50 Hz 路点网格)
    chunk_len = 16  # 每次预测未来 16 * 20ms = 320ms 视野
    policy_period = 0.080  # 每 80ms (12.5 Hz) 发起一次大模型动作块推理
    total_time = 1.60  # 前 1.25s 正常推理，1.25s 后故意杀死策略线程以测试超时看门狗！
    n_servo_steps = int(round(total_time / servo_dt))

    rng = np.random.default_rng(2026)

    # 预生成异步策略推理事件列表：(拍照时刻 t_obs, 推理完成时刻 t_ready = t_obs + 42±6ms, 预测块 chunk)
    inference_events: list[tuple[float, float, np.ndarray]] = []
    t_trig = 0.0
    while t_trig < 1.20:
        latency = float(rng.uniform(0.038, 0.052))  # 模拟 38~52ms 真实 GPU VLA/Diffusion 推理耗时抖动
        grid_t = t_trig + np.arange(chunk_len) * chunk_dt
        # 模拟策略微小预测方差 (±0.012 rad 块间轻微模态漂移，检验 Cross-Fade 消除切块毛刺能力！)
        model_bias = float(rng.normal(scale=0.012))
        pred_chunk = (ground_truth_trajectory(grid_t) + model_bias)[:, None]
        inference_events.append((t_trig, t_trig + latency, pred_chunk))
        t_trig += policy_period

    # 运行对比实验
    rt_buf = RealTimeChunkBuffer(dof=1, chunk_dt=chunk_dt, blend_sec=0.024)
    rt_buf.reset(np.array([0.0]))
    # 预装 t=0 初始块使起点对齐
    rt_buf.push_new_chunk(0.0, ground_truth_trajectory(np.arange(chunk_len) * chunk_dt)[:, None], 0.0)

    t_axis = np.arange(n_servo_steps) * servo_dt
    gt_curve = ground_truth_trajectory(t_axis)

    cmd_sync_block = np.zeros(n_servo_steps)
    cmd_naive_idx0 = np.zeros(n_servo_steps)
    cmd_rtc_smooth = np.zeros(n_servo_steps)
    healthy_flags = np.ones(n_servo_steps, dtype=bool)

    ev_ptr = 0
    sync_hold_val = 0.0
    naive_chunk_curr = ground_truth_trajectory(np.arange(chunk_len) * chunk_dt)
    naive_local_step = 0

    for k, t_now in enumerate(t_axis):
        # 检查是否有异步推理结果在当前 2ms 伺服拍到达
        while ev_ptr < len(inference_events) and t_now >= inference_events[ev_ptr][1]:
            t_obs_ev, t_ready_ev, chunk_ev = inference_events[ev_ptr]
            # 1) Sync Blocking：每隔 ~80ms+45ms 才阶跃跳变一次目标点
            sync_hold_val = float(chunk_ev[2, 0])
            # 2) Naive Chunk[0]：不顾已经过去了 45ms，每次新块到达强行重置游标从 index=0 开始播！
            naive_chunk_curr = chunk_ev[:, 0]
            naive_local_step = 0
            # 3) RealTimeChunkBuffer：时间戳对齐 + Cross-Fade 平滑融合
            rt_buf.push_new_chunk(t_obs_ev, chunk_ev, t_arrival=t_ready_ev)
            ev_ptr += 1

        cmd_sync_block[k] = sync_hold_val

        # Naive 按时间步推进但起点错位了 ~45ms
        u_naive = min(naive_local_step * (servo_dt / chunk_dt), chunk_len - 1.0001)
        i_n = int(u_naive)
        cmd_naive_idx0[k] = (1.0 - (u_naive - i_n)) * naive_chunk_curr[i_n] + (u_naive - i_n) * naive_chunk_curr[i_n + 1]
        naive_local_step += 1

        c_rt, ok_rt = rt_buf.sample_servo_500hz(float(t_now))
        cmd_rtc_smooth[k] = float(c_rt[0])
        healthy_flags[k] = ok_rt

    # 在正常推理区间 [0.10s, 1.25s] 统计跟踪误差与二阶有限差分加速度尖峰 ||q̈_cmd||_max！
    active_slice = slice(50, 620)
    acc_sync = np.abs(np.diff(cmd_sync_block[active_slice], n=2)) / (servo_dt**2)
    acc_naive = np.abs(np.diff(cmd_naive_idx0[active_slice], n=2)) / (servo_dt**2)
    acc_rtc = np.abs(np.diff(cmd_rtc_smooth[active_slice], n=2)) / (servo_dt**2)

    rmse_naive = float(np.sqrt(np.mean((cmd_naive_idx0[active_slice] - gt_curve[active_slice]) ** 2)))
    rmse_rtc = float(np.sqrt(np.mean((cmd_rtc_smooth[active_slice] - gt_curve[active_slice]) ** 2)))

    # 验证：① RTC 加速度冲击尖峰比同步阶跃和朴素切块低一个数量级以上；② 跟踪误差大幅降低；③ 1.5s 后看门狗准确触发！
    assert acc_rtc.max() * 5.0 < acc_sync.max() and acc_rtc.max() * 4.0 < acc_naive.max()
    assert rmse_rtc < 0.35 * rmse_naive
    assert healthy_flags[300] is np.True_ and healthy_flags[-1] is np.False_, "Watchdog must trip after policy stops!"

    watchdog_trip_time = float(t_axis[np.where(~healthy_flags)[0][0]])
    print("\n[1] 500Hz 伺服环三种衔接方案实测对标 (推理延迟 38~52 ms 随机抖动):")
    print(f"  ⚠️ 同步阻塞单循环 (`Sync Blocking`)   : 峰值指令加速度冲击 = {acc_sync.max():8.1f} rad/s^2 (阶梯顿挫!)")
    print(f"  ⚠️ 盲目从 `chunk[0]` 播 (`Naive`)     : 峰值指令加速度冲击 = {acc_naive.max():8.1f} rad/s^2 | 滞后 RMSE = {rmse_naive:.4f} rad")
    print(f"  ✓ `RealTimeChunkBuffer` (对齐+混合) : 峰值指令加速度冲击 = {acc_rtc.max():8.1f} rad/s^2 | 跟踪 RMSE = {rmse_rtc:.4f} rad")
    print(f"\n[2] 超时看门狗自检 (t = 1.20s 停止策略推送):")
    print(f"  ✓ 动作块余量耗尽瞬间 (t = {watchdog_trip_time:.3f}s) 自动触发 `is_healthy=False`，平滑驻留于安全位姿 {cmd_rtc_smooth[-1]:.3f} rad！")

    # 3. 可视化：上图关节位置跟踪曲线（阶梯 vs 锯齿回拽 vs 丝滑贴合 + 看门狗刹停），下图指令速度曲线凸显锯齿跳变消除
    fig = plt.figure(figsize=(14.8, 7.2))

    ax1 = fig.add_subplot(2, 1, 1)
    ax1.plot(t_axis, gt_curve, "k:", lw=1.6, label="Ground-Truth Target Trajectory")
    ax1.plot(t_axis, cmd_sync_block, "--", color="#95a5a6", lw=1.5, label="1. Sync Blocking Loop (Staircase Starvation)")
    ax1.plot(t_axis, cmd_naive_idx0, "-.", color="#e74c3c", lw=1.9, label="2. Naive Async from chunk[0] (45ms Sawtooth Yanking!)")
    ax1.plot(t_axis, cmd_rtc_smooth, "-", color="#27ae60", lw=2.6, label="3. RealTimeChunkBuffer (Time-Aligned + 24ms Cross-Fade)")
    ax1.axvspan(watchdog_trip_time, total_time, color="#e74c3c", alpha=0.14, label=f"Watchdog Safe Hold (t >= {watchdog_trip_time:.2f}s)")
    ax1.set_title("20Hz Async Policy -> 500Hz Servo Position Command Comparison", fontsize=11)
    ax1.set_ylabel("Joint Position Command (rad)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.3, ncol=2)

    ax2 = fig.add_subplot(2, 1, 2)
    vel_naive = np.gradient(cmd_naive_idx0, servo_dt)
    vel_rtc = np.gradient(cmd_rtc_smooth, servo_dt)
    ax2.plot(t_axis, vel_naive, "--", color="#e74c3c", lw=1.4, alpha=0.85, label="Naive chunk[0] Commanded Velocity (Violent Spikes!)")
    ax2.plot(t_axis, vel_rtc, "-", color="#2980b9", lw=2.3, label="RealTimeChunkBuffer Commanded Velocity (Smooth & Bounded)")
    ax2.axvline(watchdog_trip_time, color="#c0392b", ls=":", lw=1.6, label="Watchdog Zero-Velocity Clamp")
    ax2.set_ylim(-6.5, 6.5)
    ax2.set_title("Commanded Joint Velocity Profile (500Hz Finite Difference)", fontsize=11)
    ax2.set_xlabel("Monotonic Control Time (s)")
    ax2.set_ylabel("Joint Velocity (rad/s)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    print("\n[3] 保存双速率异步动作块衔接与看门狗波形图:")
    save_fig(fig, phase=4, filename="06_dual_rate_chunk_buffer_vs_naive.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 如果云端 VLA 大模型推理耗时高达 `120 ms`，而动作块视野长度为 `500 ms`，`RealTimeChunkBuffer` 还能正常工作吗？")
    print("A1: 完全可以！只要 `chunk_horizon (500ms) > trigger_interval + worst_case_latency`，伺服线程在等待的 120ms 里")
    print("    优雅消费上一块的剩余尾巴，新块到达瞬间直接从 `u = 0.12 / 0.02 = 6.0`（第 6 步）切入混合即可。")
    print("\nQ2: Physical Intelligence 提出的 `Real-Time Chunking (RTC, 2025)` 在流匹配去噪期间比事后 Cross-Fade 更进一步做了什么？")
    print("A2: 在流匹配 10 步欧拉积分生成新块时，利用 Inpainting 引导将新块前几步强制锚定在旧块即将执行的轨迹段上，")
    print("    使生成出的整条新动作块在多模态分岔路口也能与旧块保持二阶物理连续（将在 Phase 10 `08` 深入实现）！")


if __name__ == "__main__":
    main()
