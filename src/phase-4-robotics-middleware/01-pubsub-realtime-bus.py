"""
01 - 高频传感器 Pub/Sub 总线与 DDS QoS 策略模拟 (Realtime Pub/Sub & DDS QoS)
================================================================================

概念引入：
    ROS 2 底层基于 DDS (Data Distribution Service)，摒弃了“所有消息一视同仁走 TCP”的做法，允许按话题定制 QoS：
      1. **RxO 契约匹配规则 (Request vs Offered)**：
         发布端 `BEST_EFFORT`（相机默认）若遇上订阅端 `RELIABLE`（普通订阅默认），DDS 静默拒绝建连且不抛异常！
      2. **实时传感器铁律 (`BEST_EFFORT + KEEP_LAST(1)`)**：
         在有网络抖动或消费者偶发慢于生产者的闭环控制中，`RELIABLE + 深队列` 会发生队头阻塞与陈旧帧积压，
         导致机器人看着几百毫秒前的“历史录像”做控制；而 `BEST_EFFORT + KEEP_LAST(1)` 永远覆盖旧帧，保证最低观测年龄 (Age of Information)！
      3. **`TRANSIENT_LOCAL` 持久性**：为晚启动节点自动重放 `/tf_static` 标定外参。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import IntEnum
import sys
from pathlib import Path
from typing import Any, Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从零实现支持 DDS RxO 契约检查与环形缓冲语义的 Pub/Sub 消息总线
# ============================================================================


class Reliability(IntEnum):
    BEST_EFFORT = 0
    RELIABLE = 1


class Durability(IntEnum):
    VOLATILE = 0
    TRANSIENT_LOCAL = 1


@dataclass(frozen=True)
class QoSProfile:
    reliability: Reliability = Reliability.RELIABLE
    depth: int = 10
    durability: Durability = Durability.VOLATILE


QOS_SENSOR_DATA = QoSProfile(reliability=Reliability.BEST_EFFORT, depth=1, durability=Durability.VOLATILE)
QOS_DEFAULT_CMD = QoSProfile(reliability=Reliability.RELIABLE, depth=10, durability=Durability.VOLATILE)
QOS_TF_STATIC = QoSProfile(reliability=Reliability.RELIABLE, depth=1, durability=Durability.TRANSIENT_LOCAL)


def check_qos_compatible(pub_qos: QoSProfile, sub_qos: QoSProfile) -> tuple[bool, str]:
    """DDS RxO 核心准则：Offered 等级必须 >= Requested 等级，否则静默拒连！"""
    if pub_qos.reliability < sub_qos.reliability:
        return False, "Incompatible Reliability: Publisher offers BEST_EFFORT, Subscriber requests RELIABLE!"
    if pub_qos.durability < sub_qos.durability:
        return False, "Incompatible Durability: Publisher offers VOLATILE, Subscriber requests TRANSIENT_LOCAL!"
    return True, "OK"


@dataclass
class StampedMessage:
    seq: int
    stamp_sec: float
    payload: Any


class DDSBusSimulator:
    """轻量级单进程确定性 DDS 话题与链路仿真器（支持丢包重传延迟模拟与环形队列覆盖）"""

    def __init__(self) -> None:
        self._pubs: dict[str, tuple[QoSProfile, list[StampedMessage]]] = {}
        self._subs: dict[str, list[tuple[QoSProfile, deque[StampedMessage], Callable[[StampedMessage], None] | None]]] = {}
        self.qos_warnings: list[str] = []

    def create_publisher(self, topic: str, qos: QoSProfile) -> None:
        self._pubs[topic] = (qos, [])

    def create_subscription(
        self, topic: str, qos: QoSProfile, callback: Callable[[StampedMessage], None] | None = None
    ) -> deque[StampedMessage]:
        rx_queue: deque[StampedMessage] = deque(maxlen=qos.depth)
        if topic in self._pubs:
            pub_qos, latched_msgs = self._pubs[topic]
            ok, reason = check_qos_compatible(pub_qos, qos)
            if not ok:
                self.qos_warnings.append(f"[{topic}] {reason}")
                return rx_queue  # 模拟 ROS 2 静默不建连：返回永远为空的队列！
            # 若双方支持 TRANSIENT_LOCAL，为晚启动订阅者立即补发最后保留的历史消息
            if qos.durability == Durability.TRANSIENT_LOCAL and latched_msgs:
                for m in latched_msgs[-qos.depth :]:
                    rx_queue.append(m)
                    if callback:
                        callback(m)
        self._subs.setdefault(topic, []).append((qos, rx_queue, callback))
        return rx_queue

    def publish(self, topic: str, msg: StampedMessage, packet_lost: bool = False) -> None:
        pub_qos, latched = self._pubs[topic]
        if pub_qos.durability == Durability.TRANSIENT_LOCAL:
            latched.append(msg)
        for sub_qos, rx_q, cb in self._subs.get(topic, []):
            ok, _ = check_qos_compatible(pub_qos, sub_qos)
            if not ok:
                continue
            if packet_lost and sub_qos.reliability == Reliability.BEST_EFFORT:
                continue  # BEST_EFFORT 直接丢弃受损包，零重传阻塞！
            rx_q.append(msg)  # deque(maxlen=depth) 自动在满载时覆盖最老旧帧
            if cb:
                cb(msg)


# ============================================================================
# 第二部分：仿真对比 —— 高频相机流在无线抖动/慢消费下的观测年龄 (Age of Information)
# ============================================================================


def simulate_sensor_freshness(n_Camera_frames: int = 120) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    场景复现：
      相机以 30Hz (每 33.3ms) 产生带真实曝光时间戳的图像；策略每 50ms (20Hz) 消费 1 帧（慢于生产速率！），
      且无线链路有 12% 概率发生单包重传卡顿 (+65ms 队头阻塞)。
      对比：
        • 配置 A (`RELIABLE + KEEP_LAST(25)`)：积压旧帧 + 重传阻塞，观测年龄一路恶化到 > 400ms！
        • 配置 B (`BEST_EFFORT + KEEP_LAST(1)`)：新帧永远覆盖未读旧帧，观测年龄始终锁定在 ~20–45ms！
    """
    rng = np.random.default_rng(2026)
    cam_dt = 1.0 / 30.0
    policy_dt = 1.0 / 20.0

    q_rel: deque[float] = deque(maxlen=25)
    q_be: deque[float] = deque(maxlen=1)

    hol_delay_rel = 0.0  # RELIABLE 累积重传队头阻塞时间
    next_cam_t = 0.0
    next_pol_t = 0.04

    pol_times, age_reliable_ms, age_best_effort_ms = [], [], []
    last_seen_be = 0.0

    t_end = n_Camera_frames * cam_dt
    t_now = 0.0
    dt_tick = 0.001

    while t_now <= t_end:
        if t_now >= next_cam_t:
            stamp = next_cam_t
            lost = bool(rng.random() < 0.12)
            # BEST_EFFORT: 丢包则跳过，不丢包直接覆盖 maxlen=1 槽位
            if not lost:
                q_be.append(stamp)
            # RELIABLE: 丢包触发 ACK 超时重传，产生队头阻塞，且所有旧帧排队不丢弃
            if lost:
                hol_delay_rel += 0.055
            else:
                hol_delay_rel = max(0.0, hol_delay_rel - 0.015)
            q_rel.append(stamp - hol_delay_rel)
            next_cam_t += cam_dt

        if t_now >= next_pol_t:
            pol_times.append(t_now)
            # RELIABLE 队列按 FIFO popleft() 顺序读取积压的旧帧！
            if q_rel:
                oldest_stamp = q_rel.popleft()
                age_reliable_ms.append((t_now - oldest_stamp) * 1000.0)
            # BEST_EFFORT + KEEP_LAST(1) 永远取最新槽位
            if q_be:
                last_seen_be = q_be[-1]
            age_best_effort_ms.append((t_now - last_seen_be) * 1000.0)
            next_pol_t += policy_dt

        t_now += dt_tick

    return np.array(pol_times), np.array(age_reliable_ms), np.array(age_best_effort_ms)


def main() -> None:
    print("=" * 78)
    print("Phase 4 - 01: 高频传感器 Pub/Sub 总线、DDS QoS 契约匹配与陈旧帧积压剖析")
    print("=" * 78)

    bus = DDSBusSimulator()

    # 1. 复现工业界头号隐蔽事故：BEST_EFFORT 发布者遇上默认 RELIABLE 订阅者 -> 静默失联！
    bus.create_publisher("/camera/wrist/image_raw", QOS_SENSOR_DATA)
    broken_sub_q = bus.create_subscription("/camera/wrist/image_raw", QOS_DEFAULT_CMD)  # 错误：请求 RELIABLE
    healthy_sub_q = bus.create_subscription("/camera/wrist/image_raw", QOS_SENSOR_DATA)  # 正确：匹配 BEST_EFFORT

    for seq in range(5):
        bus.publish("/camera/wrist/image_raw", StampedMessage(seq=seq, stamp_sec=seq * 0.033, payload=f"frame_{seq}"))

    assert len(broken_sub_q) == 0 and len(bus.qos_warnings) == 1
    assert len(healthy_sub_q) == 1 and healthy_sub_q[0].seq == 4  # KEEP_LAST(1) 自动保留最新第 4 帧！
    print("\n[1] DDS RxO 服务质量契约匹配自检:")
    print(f"  ⚠️ 错误订阅端 (请求 RELIABLE) 收到消息数 : {len(broken_sub_q)} (成功复现静默拒连: {bus.qos_warnings[0]})")
    print(f"  ✓ 正确订阅端 (SensorDataQoS) 最新帧序号  : seq={healthy_sub_q[0].seq} (`KEEP_LAST(1)` 自动淘汰前 4 帧过期图像)")

    # 2. 验证 `/tf_static` 的 `TRANSIENT_LOCAL` 晚启动自动重放机制
    bus.create_publisher("/tf_static", QOS_TF_STATIC)
    bus.publish("/tf_static", StampedMessage(seq=0, stamp_sec=0.0, payload={"T_base_cam": [0.68, -0.38, 0.48]}))
    # 模拟策略节点晚启动了 5 秒才建立订阅
    late_tf_q = bus.create_subscription("/tf_static", QOS_TF_STATIC)
    assert len(late_tf_q) == 1 and "T_base_cam" in late_tf_q[0].payload
    print("\n[2] `/tf_static` 持久性 (`TRANSIENT_LOCAL`) 校验通过:")
    print(f"  ✓ 晚启动节点建连瞬间即收到历史静态标定外参: {late_tf_q[0].payload}")

    # 3. 定量评测：30Hz 相机 -> 20Hz 策略在无线波动下的观测年龄 (Age of Information)
    t_pol, age_rel, age_be = simulate_sensor_freshness(n_Camera_frames=120)
    assert age_rel[-1] > 400.0 and float(np.percentile(age_be, 95)) < 85.0
    print("\n[3] 30Hz 相机 -> 20Hz 慢速策略闭环新鲜度实测 (4.0s 运行):")
    print(f"  ⚠️ RELIABLE + FIFO(25) 末态图像滞后年龄 : {age_rel[-1]:6.1f} ms (严重积压，机器人在看 0.5 秒前的旧录像！)")
    print(f"  ✓ BEST_EFFORT + KEEP_LAST(1) 平均滞后  : {age_be.mean():6.1f} ms (全程新鲜实时，零队头阻塞！)")

    # 4. 可视化：左图观测年龄随时间演变曲线，右图 DDS QoS 兼容性真值矩阵
    fig = plt.figure(figsize=(14.5, 5.2))

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(t_pol, age_rel, "--", color="#e74c3c", lw=2.3, label="RELIABLE + KEEP_LAST(25) (FIFO Backlog + HoL Block!)")
    ax1.plot(t_pol, age_be, "-", color="#27ae60", lw=2.4, label="BEST_EFFORT + KEEP_LAST(1) (SensorDataQoS)")
    ax1.axhline(50.0, color="#2980b9", ls=":", lw=1.3, label="1 Policy Period Budget (50 ms)")
    ax1.set_title("Age of Information (AoI): Why Camera Topics Must Drop Stale Frames", fontsize=10.5)
    ax1.set_xlabel("System Wall Time (s)")
    ax1.set_ylabel("Consumed Frame Age (t_now - t_exposure) [ms]")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.2)

    ax2 = fig.add_subplot(1, 2, 2)
    matrix = np.array([[1.0, 0.0], [1.0, 1.0]])  # Rows: Pub [BEST_EFFORT, RELIABLE], Cols: Sub [BEST_EFFORT, RELIABLE]
    ax2.imshow(matrix, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    labels_txt = [
        ["Compatible\n(Sensor Stream)", "SILENT DROP!\n(RxO Mismatch #1 Pitfall)"],
        ["Compatible\n(Downgraded)", "Compatible\n(E-Stop / Commands)"],
    ]
    for r in range(2):
        for c in range(2):
            ax2.text(c, r, labels_txt[r][c], ha="center", va="center", fontsize=10, fontweight="bold", color="#1a1a1a")
    ax2.set_xticks([0, 1], ["Sub: BEST_EFFORT", "Sub: RELIABLE (Default)"])
    ax2.set_yticks([0, 1], ["Pub: BEST_EFFORT\n(Camera Driver)", "Pub: RELIABLE\n(State / Cmd)"])
    ax2.set_title("ROS 2 DDS Reliability RxO Compatibility Matrix", fontsize=10.8)

    fig.tight_layout()
    print("\n[4] 保存 DDS QoS 延迟积压对比与兼容性矩阵图:")
    save_fig(fig, phase=4, filename="01_dds_qos_latency_vs_freshness.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 既然 `BEST_EFFORT + KEEP_LAST(1)` 延迟这么低，能不能把 `/emergency_stop` 急停话题也设成它？")
    print("A1: 绝对不行！急停按钮只会在危险瞬间触发一次事件脉冲；若恰逢 Wi-Fi/总线单包丢失，`BEST_EFFORT` 不重传会导致")
    print("    机器人错过救命急停信号！离散状态切换与安全指令必须用 `RELIABLE` + 周期心跳双保险。")
    print("\nQ2: 在真实 ROS 2 现场遇到话题有名字但收不到数据，最快的一行排查命令是什么？")
    print("A2: `ros2 topic info -v /topic_name` —— 直接对比 Publisher 与 Subscription 两端的 Reliability 与 Durability 是否匹配。")


if __name__ == "__main__":
    main()
