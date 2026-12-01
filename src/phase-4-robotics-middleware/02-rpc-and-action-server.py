"""
02 - 同步 RPC Service 与支持抢占取消的异步 Action 状态机 (Service vs Preemptable Action)
========================================================================================

概念引入：
    为什么绝对不能用同步 RPC (`Service`) 让机械臂去执行一段耗时 3 秒的抓取轨迹？
    因为同步 RPC 会死死卡住高层决策线程，万一中途人手伸入工作区或目标水杯被人挪走，调用方连“喊停 (Cancel)”的通道都没有！

    ROS 2 为长耗时物理动作专门设计了异步 **Action 状态机**：
      • `send_goal_async()` -> 立即返回 `GoalHandle`（状态 `ACCEPTED -> EXECUTING`）；
      • 执行线程以固定频率流式回调 `Feedback(progress_pct, dist_to_goal)`；
      • 支持随时调用 `cancel_goal()` 或被新目标**无缝抢占 (Preempt)**：底层并非瞬间急刹断电，而是转入 `CANCELING`
        执行平滑减速刹停，返回 `CANCELED` 后立即转向新目标位置！
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
import sys
import threading
import time
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从零实现同步 ServiceServer 与支持平滑减速抢占的异步 ActionServer
# ============================================================================


class GoalStatus(Enum):
    ACCEPTED = auto()
    EXECUTING = auto()
    CANCELING = auto()
    SUCCEEDED = auto()
    CANCELED = auto()
    ABORTED = auto()


@dataclass
class MoveArmGoal:
    goal_id: str
    target_xyz: np.ndarray
    max_speed: float = 0.35


@dataclass
class MoveArmFeedback:
    goal_id: str
    progress: float
    current_xyz: np.ndarray
    remaining_dist: float


@dataclass
class MoveArmResult:
    goal_id: str
    status: GoalStatus
    final_xyz: np.ndarray
    elapsed_sec: float


class SyncParameterService:
    """模拟 ROS 2 Service：专用于毫秒级幂等短事务（如切换柔顺模式、读取标定参数）"""

    def __init__(self) -> None:
        self._params = {"compliance_stiffness": 300.0, "gripper_force_limit": 25.0}

    def call(self, key: str, new_value: float) -> dict[str, float | bool]:
        if key not in self._params or new_value <= 0.0:
            return {"success": False, "old_value": -1.0, "new_value": -1.0}
        old = self._params[key]
        self._params[key] = float(new_value)
        return {"success": True, "old_value": old, "new_value": self._params[key]}


class PreemptableMoveArmActionServer:
    """
    模拟 ROS 2 机械臂轨迹跟踪 Action Server：
      内部运行 200Hz 物理插值循环，支持流式 Feedback 回调与随时抢占取消（带平滑速度斜坡减速刹停）。
    """

    def __init__(self, init_xyz: np.ndarray) -> None:
        self.ee_pos = np.asarray(init_xyz, dtype=np.float64).copy()
        self.ee_vel = np.zeros(3, dtype=np.float64)
        self._lock = threading.Lock()
        self._cancel_requested = False
        self._worker: threading.Thread | None = None
        self.status = GoalStatus.SUCCEEDED

        # 轨迹日志供可视化分析：(sim_time, ee_xyz, speed, status_code)
        self.sim_time = 0.0
        self.trace_t: list[float] = []
        self.trace_pos: list[np.ndarray] = []
        self.trace_speed: list[float] = []
        self.trace_goal_id: list[str] = []

    def request_cancel(self) -> None:
        with self._lock:
            if self.status == GoalStatus.EXECUTING:
                self._cancel_requested = True
                self.status = GoalStatus.CANCELING

    def send_goal_async(
        self,
        goal: MoveArmGoal,
        feedback_cb: Callable[[MoveArmFeedback], None] | None = None,
        done_cb: Callable[[MoveArmResult], None] | None = None,
    ) -> None:
        # 若上一个目标仍在执行，自动触发抢占取消并等待其安全刹停 (<= 几毫秒仿真步)
        if self._worker is not None and self._worker.is_alive():
            self.request_cancel()
            self._worker.join()

        with self._lock:
            self._cancel_requested = False
            self.status = GoalStatus.ACCEPTED

        def _run_loop() -> None:
            t_start = self.sim_time
            start_pos = self.ee_pos.copy()
            total_dist = max(float(np.linalg.norm(goal.target_xyz - start_pos)), 1e-6)
            dt = 0.01  # 每次步进代表 10ms 物理控制时间

            with self._lock:
                self.status = GoalStatus.EXECUTING

            step = 0
            while True:
                with self._lock:
                    canceling = self._cancel_requested

                to_goal = goal.target_xyz - self.ee_pos
                rem_dist = float(np.linalg.norm(to_goal))

                if not canceling and rem_dist < 0.003 and np.linalg.norm(self.ee_vel) < 0.02:
                    with self._lock:
                        self.status = GoalStatus.SUCCEEDED
                    break

                if canceling:
                    # CANCELING 阶段：以高阻尼平滑刹停速度，绝不直接阶跃锁死伤减速器！
                    self.ee_vel *= 0.65
                    if np.linalg.norm(self.ee_vel) < 0.008:
                        self.ee_vel[:] = 0.0
                        with self._lock:
                            self.status = GoalStatus.CANCELED
                        break
                else:
                    # 正常比例限幅平滑速度追踪
                    desired_vel = np.clip(4.0 * to_goal, -goal.max_speed, goal.max_speed)
                    norm_v = float(np.linalg.norm(desired_vel))
                    if norm_v > goal.max_speed:
                        desired_vel = desired_vel * (goal.max_speed / norm_v)
                    self.ee_vel = 0.8 * self.ee_vel + 0.2 * desired_vel

                self.ee_pos = self.ee_pos + self.ee_vel * dt
                self.sim_time += dt
                step += 1

                self.trace_t.append(self.sim_time)
                self.trace_pos.append(self.ee_pos.copy())
                self.trace_speed.append(float(np.linalg.norm(self.ee_vel)))
                self.trace_goal_id.append("CANCELING" if canceling else goal.goal_id)

                if feedback_cb and step % 5 == 0:
                    prog = float(np.clip(1.0 - rem_dist / total_dist, 0.0, 1.0))
                    feedback_cb(MoveArmFeedback(goal.goal_id, prog, self.ee_pos.copy(), rem_dist))

                time.sleep(0.0004)  # 加速墙钟运行（总墙钟仅需 < 0.15s），同时保持真实多线程并发抢占时序！

            if done_cb:
                done_cb(MoveArmResult(goal.goal_id, self.status, self.ee_pos.copy(), self.sim_time - t_start))

        self._worker = threading.Thread(target=_run_loop, daemon=True)
        self._worker.start()

    def wait_until_done(self) -> None:
        if self._worker is not None:
            self._worker.join()


def main() -> None:
    print("=" * 78)
    print("Phase 4 - 02: 同步 Service 短事务 vs 异步可抢占 Action 状态机实战")
    print("=" * 78)

    # 1. 验证同步 Service 调用（毫秒级修改控制刚度）
    srv = SyncParameterService()
    resp = srv.call("compliance_stiffness", 180.0)
    assert resp["success"] is True and resp["new_value"] == 180.0
    print(f"\n[1] 同步 Service RPC 参数切换通过: stiffness {resp['old_value']} -> {resp['new_value']} N/m")

    # 2. 异步 Action 抢占实验：
    #    机械臂先前往杯子旧位置 Goal_A=[0.45, -0.20, 0.15]；当 Feedback 报告进度超过 45% 时，
    #    视觉感知发现人类把杯子挪到了 Goal_B=[0.32, +0.22, 0.18] -> 立即抢占取消 Goal_A 并平滑转向 Goal_B！
    server = PreemptableMoveArmActionServer(init_xyz=np.array([0.15, 0.0, 0.28]))
    goal_a = MoveArmGoal("Goal_A (Old Cup)", np.array([0.45, -0.20, 0.15]), max_speed=0.40)
    goal_b = MoveArmGoal("Goal_B (Moved Cup)", np.array([0.32, 0.22, 0.18]), max_speed=0.40)

    results_log: list[MoveArmResult] = []
    preempt_event = threading.Event()

    def on_feedback_a(fb: MoveArmFeedback) -> None:
        if fb.progress >= 0.45 and not preempt_event.is_set():
            print(f"  ⚡ [Feedback 监控] {fb.goal_id} 进度达 {fb.progress*100:.1f}%，检测到目标水杯移动 -> 触发抢占取消！")
            preempt_event.set()

    server.send_goal_async(goal_a, feedback_cb=on_feedback_a, done_cb=results_log.append)
    assert preempt_event.wait(timeout=3.0), "Goal A never reached 45% progress!"

    # 发送新目标 Goal_B，自动抢占 Goal_A（Goal_A 经历 CANCELING 柔性减速 -> CANCELED，随后 Goal_B 启动并 SUCCEEDED）
    server.send_goal_async(goal_b, done_cb=results_log.append)
    server.wait_until_done()

    assert len(results_log) == 2
    assert results_log[0].status == GoalStatus.CANCELED
    assert results_log[1].status == GoalStatus.SUCCEEDED
    final_err_mm = float(np.linalg.norm(results_log[1].final_xyz - goal_b.target_xyz) * 1000.0)
    assert final_err_mm < 5.0

    print("\n[2] 异步 Action 全生命周期状态流转校验通过:")
    print(f"  • {results_log[0].goal_id:<20} -> 终态: {results_log[0].status.name:<9} (中途柔性刹停于 {np.round(results_log[0].final_xyz, 3)})")
    print(f"  • {results_log[1].goal_id:<20} -> 终态: {results_log[1].status.name:<9} (最终定位误差 {final_err_mm:.2f} mm)")

    # 3. 可视化：左图 3D 空间轨迹（Goal_A 半途平滑刹停拐向 Goal_B），右图速度平滑过渡曲线
    fig = plt.figure(figsize=(14.4, 5.2))
    pos_arr = np.array(server.trace_pos)
    t_arr = np.array(server.trace_t)
    spd_arr = np.array(server.trace_speed)
    tags = np.array(server.trace_goal_id)

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    m_a = tags == goal_a.goal_id
    m_can = tags == "CANCELING"
    m_b = tags == goal_b.goal_id

    ax1.plot(pos_arr[m_a, 0], pos_arr[m_a, 1], pos_arr[m_a, 2], "-", color="#2980b9", lw=2.6, label="Executing Goal A")
    if np.any(m_can):
        ax1.plot(pos_arr[m_can, 0], pos_arr[m_can, 1], pos_arr[m_can, 2], "-", color="#e67e22", lw=3.2, label="CANCELING (Smooth Ramp-Down)")
    ax1.plot(pos_arr[m_b, 0], pos_arr[m_b, 1], pos_arr[m_b, 2], "-", color="#27ae60", lw=2.8, label="Preempted -> Goal B")

    ax1.scatter(0.15, 0.0, 0.28, color="#2c3e50", s=55, label="Start Pose")
    ax1.scatter(*goal_a.target_xyz, color="#e74c3c", marker="x", s=90, lw=2.5, label="Abandoned Goal A")
    ax1.scatter(*goal_b.target_xyz, color="#27ae60", marker="*", s=150, label="Reached Goal B")
    ax1.set_title("3D Action Preemption: Mid-Flight Cancel & Reroute", fontsize=10.8)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_zlabel("Z (m)")
    ax1.legend(loc="upper left", fontsize=8.0)
    ax1.view_init(elev=25, azim=-42)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(t_arr, spd_arr, color="#2c3e50", lw=2.2, label="End-Effector Speed ||v|| (m/s)")
    if np.any(m_can):
        t_c0, t_c1 = t_arr[m_can][0], t_arr[m_can][-1]
        ax2.axvspan(t_c0, t_c1, color="#f39c12", alpha=0.28, label="CANCELING Deceleration Window")
    ax2.set_title("Smooth Speed Profile Across Action Preemption", fontsize=10.8)
    ax2.set_xlabel("Simulated Control Time (s)")
    ax2.set_ylabel("Linear Speed (m/s)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    print("\n[3] 保存异步 Action 抢占轨迹与平滑减速曲线图:")
    save_fig(fig, phase=4, filename="02_action_server_preemption_state.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么收到 `cancel_goal` 时不能立即把当前电机期望速度直接置 0，而必须进入 `CANCELING` 斜坡减速状态？")
    print("A1: 机械臂高速运动时携带显著动能 1/2 q̇^T M(q) q̇；若单拍指令速度瞬间归零，底层高增益伺服会输出满额反向制动扭矩，")
    print("    引发剧烈机械振铃甚至谐波减速器打齿！因此标准 Action 必须经历 `EXECUTING -> CANCELING -> CANCELED` 平滑减速。")
    print("\nQ2: 在具身大模型架构（System 2 VLM + System 1 控制器）中，VLM 与底层技能库之间该用 Topic 还是 Action？")
    print("A2: 高层子任务调度（如 `PickCup`、`NavigateToKitchen`）最适合用 **Action**：VLM 既能订阅 Feedback 感知进度，")
    print("    又能在人类临时插话改主意（“算了别拿杯子，帮我拿纸巾”）时一键 Cancel 当前子任务。")


if __name__ == "__main__":
    main()
