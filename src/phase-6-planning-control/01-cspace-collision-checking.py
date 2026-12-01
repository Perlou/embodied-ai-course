"""
01 - 关节构型空间 (C-Space) 障碍物非线性映射与连续边碰撞检测器 (C-Space & Capsule Collision)
==================================================================================================

概念引入：
    为什么机械臂避障不能像扫地机器人那样直接在 (x, y) 平面画圆膨胀？
    因为即使夹爪末端离障碍物还有 30 cm，大臂或手肘也可能一头撞上去！
    Lozano-Pérez 的**构型空间 (Configuration Space, C-Space)** 将整条复杂连杆机械臂浓缩为一个点 `q ∈ R^n`：
      1. 三维物理空间里一个规则的圆形柱子，映射到关节角 `(q_1, q_2)` 空间后会扭曲成奇异的弯曲禁区 `C_obs`；
      2. **穿墙大坑 (`Tunneling Bug`)**：仅检查起点 `q_a` 和终点 `q_b` 无碰撞是远远不够的！必须按中点二分序
         (`0.5 -> 0.25, 0.75 -> ...`) 执行连续边碰撞检测，才能以最少计算次数毫秒级拦截薄壁穿模！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：连杆胶囊体 (Capsule) 对球/圆柱障碍物的闭式解析距离与二分边碰撞检测
# ============================================================================


def segment_to_point_distance(p0: np.ndarray, p1: np.ndarray, center: np.ndarray) -> float:
    """计算线段 [p0, p1] 到空间点 center 的精确欧氏最短距离（胶囊体碰撞核心算子，纳秒级无网格开销！）"""
    seg = p1 - p0
    seg_len_sq = float(seg @ seg)
    if seg_len_sq < 1e-12:
        return float(np.linalg.norm(center - p0))
    t = float(np.clip(((center - p0) @ seg) / seg_len_sq, 0.0, 1.0))
    proj = p0 + t * seg
    return float(np.linalg.norm(center - proj))


class PlanarArmCollisionChecker:
    """带胶囊连杆包络半径的二连杆机械臂碰撞预言机 (`is_state_free` + 中点二分序 `is_edge_free`)"""

    def __init__(
        self,
        l1: float = 0.44,
        l2: float = 0.38,
        link_radius: float = 0.032,
        obstacles: list[tuple[np.ndarray, float]] | None = None,
    ) -> None:
        self.l1 = l1
        self.l2 = l2
        self.link_radius = link_radius
        self.obstacles = obstacles or [
            (np.array([0.36, 0.32]), 0.10),
            (np.array([-0.28, 0.42]), 0.11),
            (np.array([0.22, -0.38]), 0.12),
        ]

    def forward_joints(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p0 = np.array([0.0, 0.0])
        p1 = np.array([self.l1 * np.cos(q[0]), self.l1 * np.sin(q[0])])
        p2 = p1 + np.array([self.l2 * np.cos(q[0] + q[1]), self.l2 * np.sin(q[0] + q[1])])
        return p0, p1, p2

    def signed_clearance(self, q: np.ndarray) -> float:
        """返回整条机械臂所有胶囊连杆到最近障碍物表面的最小有符号净距 d(q) (d <= 0 即发生碰撞！)"""
        p0, p1, p2 = self.forward_joints(q)
        min_d = float("inf")
        for obs_c, obs_r in self.obstacles:
            safe_r = obs_r + self.link_radius
            d1 = segment_to_point_distance(p0, p1, obs_c) - safe_r
            d2 = segment_to_point_distance(p1, p2, obs_c) - safe_r
            min_d = min(min_d, d1, d2)
        return min_d

    def is_state_free(self, q: np.ndarray) -> bool:
        return self.signed_clearance(q) > 0.0

    def is_edge_free_bisection(self, qa: np.ndarray, qb: np.ndarray, max_step: float = 0.04) -> tuple[bool, int]:
        """
        工业级中点二分顺序连续碰撞检测（对比顺序从头扫描，遇到居中障碍物时仅查 1 次中点即刻短路退出！）：
          返回 `(is_free, num_checks_performed)`。
        """
        if not (self.is_state_free(qa) and self.is_state_free(qb)):
            return False, 2
        dist = float(np.linalg.norm(qb - qa))
        n_segs = int(np.ceil(dist / max_step))
        if n_segs <= 1:
            return True, 2

        # 按二叉树层级广度优先生成二分采样比例序列 (0.5 -> 0.25, 0.75 -> 0.125, 0.375, ...)
        checks = 2
        queue = [(0, n_segs)]
        visited = {0, n_segs}
        while queue:
            lo, hi = queue.pop(0)
            mid = (lo + hi) // 2
            if mid not in visited:
                visited.add(mid)
                checks += 1
                q_mid = qa + (mid / n_segs) * (qb - qa)
                if not self.is_state_free(q_mid):
                    return False, checks  # 第一时间命中中间障碍物，立即短路返回！
            if mid - lo > 1:
                queue.append((lo, mid))
            if hi - mid > 1:
                queue.append((mid, hi))
        return True, checks


def main() -> None:
    print("=" * 78)
    print("Phase 6 - 01: 关节构型空间 (C-Space) 障碍映射与中点二分连续碰撞检测器")
    print("=" * 78)

    checker = PlanarArmCollisionChecker()

    # 1. 扫描 180×180 分辨率 C-Space 全景图（直观展示简单圆形障碍如何扭曲成非凸 C_obs 流形！）
    grid_n = 180
    q1_vals = np.linspace(-np.pi, np.pi, grid_n)
    q2_vals = np.linspace(-np.pi, np.pi, grid_n)
    clearance_map = np.zeros((grid_n, grid_n), dtype=np.float64)

    for r, q2 in enumerate(q2_vals):
        for c, q1 in enumerate(q1_vals):
            clearance_map[r, c] = checker.signed_clearance(np.array([q1, q2]))

    c_obs_ratio = float(np.mean(clearance_map <= 0.0) * 100.0)
    print(f"\n[1] 二连杆机械臂构型空间扫描完成 ({grid_n}x{grid_n} = {grid_n**2} 个构型):")
    print(f"  • 3 个简单圆形物理障碍物在 (q_1, q_2) 空间映射为非凸禁区，占据 C-Space 面积比例: {c_obs_ratio:.1f}%")

    # 2. 复现「仅查两端点导致的穿模事故」并对比「线性顺序扫描 vs 中点二分短路扫描」的查询次数！
    qa_tunnel = np.array([0.22, 0.25])   # 位于障碍物 #1 右下方安全区
    qb_tunnel = np.array([1.18, 0.25])   # 位于障碍物 #1 左上方安全区（直线连接正穿障碍物中心！）
    assert checker.is_state_free(qa_tunnel) and checker.is_state_free(qb_tunnel)

    free_bisect, n_checks_bisect = checker.is_edge_free_bisection(qa_tunnel, qb_tunnel, max_step=0.02)
    # 对比朴素线性扫描从 s=0 一步步走到碰撞边界所需的检查次数
    n_segs_lin = int(np.ceil(np.linalg.norm(qb_tunnel - qa_tunnel) / 0.02))
    n_checks_linear = 2
    for i in range(1, n_segs_lin):
        n_checks_linear += 1
        if not checker.is_state_free(qa_tunnel + (i / n_segs_lin) * (qb_tunnel - qa_tunnel)):
            break

    assert free_bisect is False, "Must catch mid-segment obstacle collision!"
    assert n_checks_bisect <= 4 and n_checks_bisect < n_checks_linear
    print("\n[2] 薄障穿模拦截与二分碰撞检测效率验证:")
    print("  ⚠️ 仅查两端点 (`qa`, `qb` 均无碰撞) : 误判为安全 -> 机械臂大臂在运动中点直接砸穿障碍柱！")
    print(f"  ✓ 顺序步进扫描捕获碰撞所需查询次数  : {n_checks_linear} 次正运动学")
    print(f"  ✓ 中点二分扫描捕获碰撞所需查询次数  : **{n_checks_bisect} 次**（首拍查中点 `s=0.5` 当场命中短路退出！）")

    # 3. 可视化：左图物理工作空间（展示两端合法构型与中点撞障红虚线构型），右图完整 C-Space 碰撞禁区与等值线
    fig = plt.figure(figsize=(14.6, 5.6))

    ax1 = fig.add_subplot(1, 2, 1)
    theta_c = np.linspace(0, 2 * np.pi, 100)
    for idx, (oc, orad) in enumerate(checker.obstacles, start=1):
        circle = plt.Circle(oc, orad, color="#c0392b", alpha=0.78, label="Workspace Obstacle" if idx == 1 else None)
        pad_circle = plt.Circle(oc, orad + checker.link_radius, color="#e74c3c", fill=False, ls=":", lw=1.2)
        ax1.add_patch(circle)
        ax1.add_patch(pad_circle)

    q_mid_crash = 0.5 * (qa_tunnel + qb_tunnel)
    for q_vis, col, ls, lbl in [
        (qa_tunnel, "#27ae60", "-", "Endpoint q_a (Collision-Free)"),
        (qb_tunnel, "#2980b9", "-", "Endpoint q_b (Collision-Free)"),
        (q_mid_crash, "#e74c3c", "--", "Midpoint 0.5*(q_a+q_b) (CRASH!)"),
    ]:
        p0, p1, p2 = checker.forward_joints(q_vis)
        ax1.plot([p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]], marker="o", color=col, ls=ls, lw=3.2, ms=6, label=lbl)

    ax1.plot(0.82 * np.cos(theta_c), 0.82 * np.sin(theta_c), "k--", lw=0.8, alpha=0.35)
    ax1.set_aspect("equal")
    ax1.set_xlim(-0.88, 0.88)
    ax1.set_ylim(-0.88, 0.88)
    ax1.set_title("2D Workspace W: Endpoints Safe Yet Midpoint Collides!", fontsize=10.8)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.0)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.contourf(np.degrees(q1_vals), np.degrees(q2_vals), clearance_map, levels=[-1.0, 0.0, 2.0], colors=["#e74c3c", "#ecf0f1"], alpha=0.82)
    cs = ax2.contour(np.degrees(q1_vals), np.degrees(q2_vals), clearance_map, levels=[0.0, 0.08, 0.18], colors=["#922b21", "#7f8c8d", "#bdc3c7"], linewidths=[2.0, 0.9, 0.7])
    ax2.clabel(cs, inline=True, fontsize=7.5, fmt="d=%.2fm")

    ax2.plot(
        np.degrees([qa_tunnel[0], qb_tunnel[0]]),
        np.degrees([qa_tunnel[1], qb_tunnel[1]]),
        "k--",
        lw=2.2,
        label="Straight Edge q_a -> q_b (Crosses C_obs!)",
    )
    ax2.scatter(*np.degrees(qa_tunnel), color="#27ae60", s=65, zorder=5, label="q_a")
    ax2.scatter(*np.degrees(qb_tunnel), color="#2980b9", s=65, zorder=5, label="q_b")
    ax2.scatter(*np.degrees(q_mid_crash), color="#f1c40f", edgecolors="k", marker="X", s=110, zorder=6, label="Bisection First Check (Hit!)")
    ax2.set_aspect("equal")
    ax2.set_title(r"Configuration Space $\mathcal{C}$: Twisted $\mathcal{C}_{obs}$ Regions", fontsize=10.8)
    ax2.set_xlabel(r"Shoulder Joint $q_1$ (deg)")
    ax2.set_ylabel(r"Elbow Joint $q_2$ (deg)")
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    print("\n[3] 保存物理工作空间与构型空间 C_obs 映射图:")
    save_fig(fig, phase=6, filename="01_cspace_obstacle_mapping.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么在上面的右图 C-Space 中，有些红色碰撞禁区即使手腕/末端还在很空旷的地方也会一整条竖直贯通所有 q_2？")
    print("A1: 那正是**第一连杆（大臂）撞上靠近基座的障碍物**的几何特征！一旦大臂关节角 q_1 撞上障碍柱，")
    print("    无论小臂关节 q_2 怎么转（-180° 到 +180°），整台机械臂都处于碰撞态，因此在 C-Space 形成竖直贯通带！")
    print("\nQ2: 如果机械臂是无限连续旋转关节（无机械线束限位，-π 与 +π 相通），它的构型空间拓扑是什么形状？")
    print("A2: 不是平坦矩形，而是二维**环面 (Flat Torus T^2 = S^1 × S^1)**！计算距离时必须对角度差做模 2π 最短环绕处理。")


if __name__ == "__main__":
    main()
