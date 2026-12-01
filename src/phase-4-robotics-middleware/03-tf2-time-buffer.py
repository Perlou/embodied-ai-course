"""
03 - 带时间环形缓冲与 SLERP 内插的 TF2 时空坐标对齐器 (`TF2` Temporal Buffer)
================================================================================

概念引入：
    在 Phase 1 `06` 中我们构建了瞬时 TF 树；但在真实机器人中，传感器永远是**异构异步且带传输延迟**的：
      • 关节编码器以 500Hz 持续推送 `{base} -> {wrist}` 的位姿快照流；
      • 腕部相机在硬件快门时刻 `t_hw` 拍到水杯，但图像经曝光、USB 传输与检测模型推理，
        直到 `t_recv = t_hw + 42ms` 才算出相机系下的水杯位姿 `^cam T_mug(t_hw)`！

    如果你偷懒拿 `t_recv` 最新时刻的机械臂位姿去转换水杯坐标，在 0.8 m/s 运动速度下会产生 **> 3.3 cm 的幻影抓偏**！
    本脚本从零实现完整版 **`TemporalTFTree`**：
      1. 每条动态边维护 10 秒有序环形历史缓冲，采用 `bisect` 二分查找 + 平移 `LERP` + 旋转最短路径 `SLERP` 精确内插；
      2. 严格拦截向未来时刻或超界过去时刻的非法外推 (`ExtrapolationError`)，用数学实证将动态定位误差从 3.5 cm 压降至 0.02 mm！
"""

from __future__ import annotations

from bisect import bisect_right
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.transforms import (
    inv_se3,
    matrix_to_quat,
    rot_y,
    rot_z,
    se3_from_pos_quat,
    slerp,
)
from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从零实现 ROS 2 TF2 同构时间环形缓冲与多节点时空变换树
# ============================================================================


class TFExtrapolationError(RuntimeError):
    """当请求的查询时间戳超出历史缓冲包络区间 [t_oldest, t_latest] 时抛出，严禁危险的物理外推！"""


class StampedEdgeBuffer:
    """单条有向父子坐标边的带时间戳环形历史缓存（支持静态边与高频动态边内插）"""

    def __init__(self, is_static: bool = False, max_history_sec: float = 10.0) -> None:
        self.is_static = is_static
        self.max_history = max_history_sec
        self.times: list[float] = []
        self.poses: list[tuple[np.ndarray, np.ndarray]] = []  # (pos_xyz, quat_wxyz)

    def push(self, stamp_sec: float, T_parent_child: np.ndarray) -> None:
        pos = T_parent_child[:3, 3].astype(np.float64).copy()
        quat = matrix_to_quat(T_parent_child[:3, :3])
        if self.is_static:
            self.times = [0.0]
            self.poses = [(pos, quat)]
            return
        if self.times and stamp_sec <= self.times[-1]:
            return  # 过滤乱序包
        self.times.append(float(stamp_sec))
        self.poses.append((pos, quat))
        cutoff = stamp_sec - self.max_history
        while len(self.times) > 2 and self.times[0] < cutoff:
            self.times.pop(0)
            self.poses.pop(0)

    def sample(self, t_query: float | None) -> np.ndarray:
        """t_query=None 表示非安全地取最新一帧 (`Time(0)`)；指定 t_query 则执行严格内插"""
        if not self.poses:
            raise TFExtrapolationError("Transform buffer is empty!")
        if self.is_static or t_query is None:
            return se3_from_pos_quat(*self.poses[-1])

        if t_query < self.times[0] - 1e-9 or t_query > self.times[-1] + 1e-9:
            raise TFExtrapolationError(
                f"Requested time {t_query:.4f}s outside buffer [{self.times[0]:.4f}, {self.times[-1]:.4f}]s (No Extrapolation!)"
            )
        t_clamped = float(np.clip(t_query, self.times[0], self.times[-1]))
        idx = bisect_right(self.times, t_clamped) - 1
        idx = max(0, min(idx, len(self.times) - 1))
        if idx == len(self.times) - 1 or abs(self.times[idx] - t_clamped) < 1e-12:
            return se3_from_pos_quat(*self.poses[idx])

        t0, t1 = self.times[idx], self.times[idx + 1]
        alpha = (t_clamped - t0) / (t1 - t0)
        (p0, q0), (p1, q1) = self.poses[idx], self.poses[idx + 1]
        p_interp = (1.0 - alpha) * p0 + alpha * p1
        q_interp = slerp(q0, q1, alpha, shortest=True)  # 自动翻转负点积保证最短球面弧！
        return se3_from_pos_quat(p_interp, q_interp)


class TemporalTFTree:
    """支持任意两坐标系在指定历史时刻 `t_query` 合成相对位姿的迷你版 TF2 引擎"""

    def __init__(self, max_history_sec: float = 10.0) -> None:
        self.max_history = max_history_sec
        self._parent_of: dict[str, str] = {}
        self._edges: dict[tuple[str, str], StampedEdgeBuffer] = {}

    def set_transform(self, parent: str, child: str, T_parent_child: np.ndarray, stamp_sec: float = 0.0, is_static: bool = False) -> None:
        if child in self._parent_of and self._parent_of[child] != parent:
            raise ValueError(f"Frame '{child}' already has parent '{self._parent_of[child]}'")
        self._parent_of[child] = parent
        key = (parent, child)
        if key not in self._edges:
            self._edges[key] = StampedEdgeBuffer(is_static=is_static, max_history_sec=self.max_history)
        self._edges[key].push(stamp_sec, T_parent_child)

    def _ancestors(self, frame: str) -> list[str]:
        chain = [frame]
        curr = frame
        while curr in self._parent_of:
            curr = self._parent_of[curr]
            chain.append(curr)
        return chain

    def lookup_transform(self, target_frame: str, source_frame: str, t_query: float | None = None) -> np.ndarray:
        """返回 ^target T_source(t_query)，把 source 系在 t_query 时刻的坐标变换到 target 系"""
        if target_frame == source_frame:
            return np.eye(4)
        anc_t = self._ancestors(target_frame)
        anc_s = self._ancestors(source_frame)
        anc_t_set = set(anc_t)
        lca = next((f for f in anc_s if f in anc_t_set), None)
        if lca is None:
            raise KeyError(f"Disconnected TF subtrees between '{target_frame}' and '{source_frame}'")

        def accum_from_lca(leaf: str) -> np.ndarray:
            path = []
            c = leaf
            while c != lca:
                p = self._parent_of[c]
                path.append((p, c))
                c = p
            T = np.eye(4)
            for p, c in reversed(path):
                T = T @ self._edges[(p, c)].sample(t_query)
            return T

        T_lca_target = accum_from_lca(target_frame)
        T_lca_source = accum_from_lca(source_frame)
        return inv_se3(T_lca_target) @ T_lca_source


# ============================================================================
# 第二部分：高速扫掠腕部相机定位静态水杯 —— 曝光时间戳内插 vs 接收时间戳错位对比
# ============================================================================


def true_wrist_pose_in_base(t: float) -> np.ndarray:
    """机械臂手腕在基座系下的连续光滑真实扫掠轨迹（线速度约 0.85 m/s，同时伴随俯仰偏航转动）"""
    pos = np.array(
        [
            0.42 + 0.12 * np.sin(2.6 * t),
            0.28 * np.sin(3.1 * t),
            0.38 + 0.06 * np.cos(2.2 * t),
        ]
    )
    R = rot_z(0.55 * np.sin(2.4 * t)) @ rot_y(0.35 + 0.20 * np.cos(2.8 * t))
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = pos
    return T


def main() -> None:
    print("=" * 78)
    print("Phase 4 - 03: 带时间环形缓冲与 SLERP 内插的 TF2 多异步传感器对齐器")
    print("=" * 78)

    tf_tree = TemporalTFTree(max_history_sec=5.0)

    # 1. 注册静态手眼标定外参：base 在 world 原点，wrist_cam 固连在 wrist 上
    T_world_base = np.eye(4)
    T_wrist_cam = se3_from_pos_quat([0.045, 0.0, -0.02], matrix_to_quat(rot_y(0.4)))
    tf_tree.set_transform("world", "base", T_world_base, is_static=True)
    tf_tree.set_transform("wrist", "wrist_cam", T_wrist_cam, is_static=True)

    # 桌面上静止不动的目标水杯真实世界坐标（黄金真值！）
    p_mug_world_gt = np.array([0.58, 0.05, 0.06])

    # 2. 模拟 2.0 秒运行：关节编码器以 250Hz (dt=4ms) 推送 `base -> wrist`，
    #    腕部相机每 50ms 曝光拍照一次 (`t_hw`)，但经过 42ms 传输+视觉检测延迟后在 `t_recv` 才请求坐标变换！
    encoder_dt = 0.004  # 250 Hz
    pipeline_delay = 0.042  # 42 ms 视觉处理总延迟

    cam_exposures: list[tuple[float, float, np.ndarray]] = []  # (t_hw, t_recv, p_mug_in_cam)
    for step in range(501):
        t_enc = step * encoder_dt
        tf_tree.set_transform("base", "wrist", true_wrist_pose_in_base(t_enc), stamp_sec=t_enc, is_static=False)

        # 每隔 50ms 相机快门曝光一次（刻意加 +1.3ms 非整数倍偏移，使得 t_hw 严格落在两帧编码器中间以检验内插精度！）
        if 15 <= step <= 460 and step % 12 == 0:
            t_hw = t_enc + 0.0013
            T_wc_true = T_world_base @ true_wrist_pose_in_base(t_hw) @ T_wrist_cam
            p_mug_cam = (inv_se3(T_wc_true) @ np.append(p_mug_world_gt, 1.0))[:3]
            cam_exposures.append((t_hw, t_hw + pipeline_delay, p_mug_cam))

    # 补齐末尾编码器时间以包络全部曝光时刻
    tf_tree.set_transform("base", "wrist", true_wrist_pose_in_base(2.05), stamp_sec=2.05, is_static=False)

    # 3. 验证严禁未来外推异常拦截 (`t_query = 2.50s > 2.05s`)
    extrap_caught = False
    try:
        tf_tree.lookup_transform("world", "wrist_cam", t_query=2.50)
    except TFExtrapolationError:
        extrap_caught = True
    assert extrap_caught, "Must reject future timestamp extrapolation!"
    print("\n[1] 未来时刻非法外推拦截校验通过 (`TFExtrapolationError` 已触发，拒绝猜测未来碰撞位姿)")

    # 4. 对比错误做法 (`t_recv` 最新位姿) vs 正确做法 (`t_hw` 历史缓冲 LERP+SLERP 内插)
    t_eval, err_naive_mm, err_tf2_mm = [], [], []
    est_naive_pts, est_tf2_pts = [], []

    for t_hw, t_recv, p_cam in cam_exposures:
        t_eval.append(t_hw)
        # ❌ 反例：用收到检测结果那一刻 `t_recv` 的机械臂位姿去转换 42ms 前拍到的图像坐标
        T_wc_stale = tf_tree.lookup_transform("world", "wrist_cam", t_query=t_recv)
        p_naive = (T_wc_stale @ np.append(p_cam, 1.0))[:3]
        est_naive_pts.append(p_naive)
        err_naive_mm.append(float(np.linalg.norm(p_naive - p_mug_world_gt) * 1000.0))

        # ✅ 正例：传入硬件快门曝光时间戳 `t_hw`，TF2 在 4ms 编码器网格间执行精确 LERP + SLERP 内插！
        T_wc_aligned = tf_tree.lookup_transform("world", "wrist_cam", t_query=t_hw)
        p_aligned = (T_wc_aligned @ np.append(p_cam, 1.0))[:3]
        est_tf2_pts.append(p_aligned)
        err_tf2_mm.append(float(np.linalg.norm(p_aligned - p_mug_world_gt) * 1000.0))

    max_naive = max(err_naive_mm)
    max_tf2 = max(err_tf2_mm)
    assert max_naive > 35.0, f"Expected large naive timestamp error, got {max_naive} mm"
    assert max_tf2 < 0.15, f"Expected sub-0.15mm TF2 interpolation accuracy, got {max_tf2} mm"

    print(f"\n[2] 机械臂运动中腕部相机定位静态水杯精度对比 (延迟 Δt = {pipeline_delay*1000:.0f} ms):")
    print(f"  ⚠️ 误用接收时刻 `t_recv` 定位峰值误差 : {max_naive:6.2f} mm (静止水杯在算法眼里来回狂晃 7 厘米，必抓空！)")
    print(f"  ✓ `TF2` 曝光时刻 `t_hw` 内插峰值误差 : {max_tf2:6.4f} mm (误差缩小 {max_naive/max_tf2:.0f} 倍，水杯稳如泰山！)")

    # 5. 可视化：左图水杯世界系 X-Y 定位散点（幻影漂移椭圆 vs 单点重合），右图定位误差时序对比（对数坐标）
    fig = plt.figure(figsize=(14.4, 5.2))
    naive_arr = np.array(est_naive_pts)
    tf2_arr = np.array(est_tf2_pts)

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(naive_arr[:, 0], naive_arr[:, 1], "o--", color="#e74c3c", ms=4.5, lw=1.2, alpha=0.8, label="Using t_recv (42ms Late -> Ghost Drift!)")
    ax1.scatter(tf2_arr[:, 0], tf2_arr[:, 1], color="#27ae60", s=45, zorder=4, label="TF2 Interpolated at Shutter t_hw")
    ax1.scatter(p_mug_world_gt[0], p_mug_world_gt[1], color="k", marker="+", s=140, lw=2.5, zorder=5, label="Ground-Truth Static Mug")
    ax1.set_aspect("equal")
    ax1.set_title("World X-Y Mug Localization While Wrist Camera Sweeps", fontsize=10.8)
    ax1.set_xlabel("World X (m)")
    ax1.set_ylabel("World Y (m)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.0)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.semilogy(t_eval, err_naive_mm, "o--", ms=4, color="#e74c3c", lw=1.8, label="t_recv Misaligned Error (mm)")
    ax2.semilogy(t_eval, err_tf2_mm, "s-", ms=4, color="#27ae60", lw=2.2, label="TF2 LERP+SLERP at t_hw Error (mm)")
    ax2.axhline(1.0, color="#2980b9", ls=":", lw=1.3, label="1 mm Precision Target")
    ax2.set_title("3D Localization Error Over Time (Log Scale)", fontsize=10.8)
    ax2.set_xlabel("Camera Exposure Timestamp t_hw (s)")
    ax2.set_ylabel("3D Position Error (mm, log scale)")
    ax2.grid(True, which="both", ls="--", alpha=0.35)
    ax2.legend(loc="center right", fontsize=8.3)

    fig.tight_layout()
    print("\n[3] 保存 TF2 时空对齐精度对比图:")
    save_fig(fig, phase=4, filename="03_tf2_temporal_alignment_accuracy.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 如果在 `StampedEdgeBuffer.sample` 中偷懒对四元数直接做线性插值不检查符号（漏掉 `shortest=True`），会发生什么？")
    print("A1: 当相邻两帧编码器姿态跨越四元数半球边界导致 `q_k` 与 `q_{k+1}` 点积为负时，中点 `0.5*(q_k + q_{k+1})` 会几乎抵消为 0，")
    print("    归一化后瞬间翻转 180°，算出腕部相机在一毫秒内倒扣过来的荒谬外参！")
    print("\nQ2: 当相机使用卷帘快门 (Rolling Shutter) 而非全局快门 (Global Shutter) 时，即使时间戳对齐还会有什么问题？")
    print("A2: 卷帘快门图像第 1 行和第 480 行曝光时刻相差 ~15ms，高速运动下水杯在图像里本身就发生了几何果冻倾斜畸变！")
    print("    因此高速腕部相机选型（如 RealSense D405 / 全局快门工业相机）强烈推荐优先选 Global Shutter。")


if __name__ == "__main__":
    main()
