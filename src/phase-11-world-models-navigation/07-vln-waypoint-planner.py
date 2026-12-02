"""
07 - 视觉语言导航 (VLN)：陌生房间 VLM 常识前沿探索 (Frontier Exploration) 与 20Hz 局部 DWA 动态行人避障
========================================================================================================

概念引入（当机器人第一次走进一间完全陌生的公寓，地图全是灰色未知区，怎么最快找到“吹风机”还不撞到走动的人？）：
    纯几何最近前沿探索 (`Nearest Frontier`) 会像没头苍蝇一样先钻进厨房储物间把角落扫遍；
    现代具身视觉语言导航 (**Semantic Frontier VLN + Local Dynamic Window Approach**) 采用高低频双层架构：
      1. **高层语义前沿探索 (`Semantic Frontier Scoring`)**：
         • 在实时扩建的 2D 栅格图 (`Unknown=-1, Free=0, Wall=1`) 上自动聚类提取“已知自由区与未知黑雾区”的交界前沿点 `{f_1..f_K}`；
         • 结合门口感知到的局部语义线索（如瓷砖洗手台 vs 餐桌锅具），由 VLM 常识先验 `P(Target | RoomCue)` 给各前沿打分，
           **一步直奔浴室走廊找吹风机，探索路程比盲目最近前沿缩短一半以上**！
      2. **底层 20Hz 动态窗口法 (`DWA, Fox et al. 1997`) 局部速度空间避障**：
         • 在差速底盘 `(v, ω)` 可达速度窗口内前瞻模拟圆弧轨迹，实时绕开走廊里迎面走来的移动行人！
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.ndimage import label

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：构建三岔口未知公寓栅格地图与前沿边界簇提取器 (`extract_frontiers`)
# ============================================================================


class UnknownApartmentGrid:
    """
    `60 × 60` 栅格地图（分辨率 `0.15 m/格` => `9.0m × 9.0m`）：
      - 机器人出生在下方中央门厅 `(4.5m, 1.2m)`
      - 左翼房间 (`x < 2.5m`)：厨房（门牌线索 `kitchen_stove`，无吹风机）
      - 正上房间 (`y > 6.5m`)：储藏室（距离门厅较近但无吹风机）
      - 右翼房间 (`x > 6.5m`)：洗漱浴室（门牌线索 `bathroom_vanity_mirror`，内藏目标 `hair_dryer (8.0m, 4.5m)`！）
    """

    UNKNOWN = -1
    FREE = 0
    OCCUPIED = 1

    def __init__(self) -> None:
        self.H = self.W = 60
        self.res = 0.15
        self.gt_occ = np.zeros((self.H, self.W), dtype=np.int8)
        self._carve_walls()
        self.belief = np.full((self.H, self.W), self.UNKNOWN, dtype=np.int8)

        self.target_xy = np.array([7.95, 4.50])  # 右侧浴室最深处的吹风机！
        # 各走廊入口处的视觉语义提示锚点：(坐标, 线索名称, VLM 对寻找“吹风机”给出的常识相关度分 [0, 1])
        self.semantic_cues = [
            (np.array([2.2, 4.2]), "Kitchen_Stove_Cue", 0.08),
            (np.array([4.5, 6.2]), "Storage_Closet_Cue", 0.15),
            (np.array([6.8, 4.2]), "Bathroom_Mirror_Sink_Cue", 0.96),
        ]

    def _carve_walls(self) -> None:
        g = self.gt_occ
        g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = 1
        # 左墙隔断厨房 (x = 2.4m => col 16)，仅在 y ∈ [3.6, 4.8]m (row 24..32) 留门洞！
        g[:, 16] = 1
        g[24:32, 16] = 0
        # 右墙隔断浴室 (x = 6.6m => col 44)，仅在 y ∈ [3.6, 4.8]m (row 24..32) 留门洞！
        g[:, 44] = 1
        g[24:32, 44] = 0
        # 上墙隔断北侧储物间 (y = 6.3m => row 42)，在 x ∈ [3.9, 5.1]m (col 26..34) 留门洞！
        g[42, :] = 1
        g[42, 26:34] = 0

    def world_to_grid(self, xy: np.ndarray) -> tuple[int, int]:
        c = int(np.clip(xy[0] / self.res, 0, self.W - 1))
        r = int(np.clip(xy[1] / self.res, 0, self.H - 1))
        return r, c

    def grid_to_world(self, r: float, c: float) -> np.ndarray:
        return np.array([(c + 0.5) * self.res, (r + 0.5) * self.res])

    def sense_lidar_360(self, robot_xy: np.ndarray, max_range: float = 2.7) -> None:
        """模拟 360° 激光/深度相机射线扫描更新 `belief` 栅格（遇墙阻挡，不穿墙透视！）"""
        n_rays = 90
        max_steps = int(max_range / (0.5 * self.res))
        for ang in np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False):
            dx, dy = math.cos(ang), math.sin(ang)
            for s in range(max_steps):
                d = s * 0.5 * self.res
                px, py = robot_xy[0] + d * dx, robot_xy[1] + d * dy
                r, c = self.world_to_grid(np.array([px, py]))
                if self.gt_occ[r, c] == 1:
                    self.belief[r, c] = self.OCCUPIED
                    break
                self.belief[r, c] = self.FREE

    def extract_frontiers(self) -> list[np.ndarray]:
        """提取所有与 `UNKNOWN` 四邻域接壤的 `FREE` 边界像素，连通域聚类后输出簇质心世界坐标！"""
        free_m = self.belief == self.FREE
        unk_m = self.belief == self.UNKNOWN
        unk_dilated = (
            np.roll(unk_m, 1, axis=0)
            | np.roll(unk_m, -1, axis=0)
            | np.roll(unk_m, 1, axis=1)
            | np.roll(unk_m, -1, axis=1)
        )
        frontier_mask = free_m & unk_dilated
        labeled, n_comp = label(frontier_mask)
        centers: list[np.ndarray] = []
        for cid in range(1, n_comp + 1):
            rs, cs = np.where(labeled == cid)
            if len(rs) >= 3:  # 过滤零星单像素噪点
                centers.append(self.grid_to_world(float(np.mean(rs)), float(np.mean(cs))))
        return centers


# ============================================================================
# 第二部分：高层语义前沿探索对比（纯几何最近前沿 vs VLM 常识打分前沿）
# ============================================================================


def bfs_next_waypoint_on_belief(apt: UnknownApartmentGrid, cur_xy: np.ndarray, goal_xy: np.ndarray) -> tuple[np.ndarray, int]:
    """在当前已知非墙壁栅格 (`belief != OCCUPIED`) 上执行 BFS 网格最短路搜索，确保跨门洞绕墙返回而不撞死墙！"""
    from collections import deque

    sr, sc = apt.world_to_grid(cur_xy)
    gr, gc = apt.world_to_grid(goal_xy)
    if (sr, sc) == (gr, gc):
        return goal_xy, 0

    vis = np.zeros((apt.H, apt.W), dtype=bool)
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    q: deque[tuple[int, int]] = deque([(sr, sc)])
    vis[sr, sc] = True

    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    found = False
    while q:
        r, c = q.popleft()
        if (r, c) == (gr, gc):
            found = True
            break
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < apt.H and 0 <= nc < apt.W and (not vis[nr, nc]) and apt.belief[nr, nc] != apt.OCCUPIED:
                vis[nr, nc] = True
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))

    if not found:
        return goal_xy, 999
    chain = [(gr, gc)]
    cur_rc = (gr, gc)
    while cur_rc != (sr, sc):
        cur_rc = parent[cur_rc]
        chain.append(cur_rc)
    chain.reverse()
    step_idx = min(2, len(chain) - 1)
    return apt.grid_to_world(chain[step_idx][0], chain[step_idx][1]), len(chain)


def run_frontier_exploration(use_vlm_semantics: bool) -> dict[str, np.ndarray | float | int]:
    apt = UnknownApartmentGrid()
    cur = np.array([3.6, 3.8], dtype=np.float64)  # 出生在门厅偏左处（几何上离左厨房门最近！）
    path = [cur.copy()]
    total_dist = 0.0

    for _ in range(160):
        apt.sense_lidar_360(cur, max_range=2.6)
        tr, tc = apt.world_to_grid(apt.target_xy)
        if apt.belief[tr, tc] == apt.FREE:
            # 视野已直接发现浴室里的吹风机！直奔终点！
            goal = apt.target_xy
        else:
            frontiers = apt.extract_frontiers()
            if not frontiers:
                break
            best_score = -1e9
            goal = frontiers[0]
            for f_xy in frontiers:
                _, grid_hops = bfs_next_waypoint_on_belief(apt, cur, f_xy)
                path_cost = grid_hops * apt.res
                sem_bonus = 0.0
                if use_vlm_semantics:
                    # VLM 结合附近已看到的门口语义线索为前沿赋予强烈常识引力！
                    for cue_xy, _, vlm_prob in apt.semantic_cues:
                        if np.linalg.norm(f_xy - cue_xy) < 2.4:
                            sem_bonus = max(sem_bonus, 12.0 * vlm_prob)
                score = sem_bonus - 1.0 * path_cost
                if score > best_score:
                    best_score = score
                    goal = f_xy

        wp_next, _ = bfs_next_waypoint_on_belief(apt, cur, goal)
        vec = wp_next - cur
        d = float(np.linalg.norm(vec))
        if d > 1e-5:
            move = min(0.28, d) * (vec / d)
            nxt = cur + move
            nr, nc = apt.world_to_grid(nxt)
            if apt.gt_occ[nr, nc] == 0:
                total_dist += float(np.linalg.norm(move))
                cur = nxt
                path.append(cur.copy())

        if np.linalg.norm(cur - apt.target_xy) < 0.25:
            break

    return {"path": np.array(path), "dist": total_dist, "steps": len(path), "belief": apt.belief.copy(), "gt": apt.gt_occ}


# ============================================================================
# 第三部分：底层 20Hz 动态窗口法 (DWA) 局部速度空间采样躲避迎面走来的移动行人
# ============================================================================


def simulate_local_dwa_pedestrian_avoidance() -> dict[str, np.ndarray | float]:
    """
    差速移动底盘 `(x, y, θ)` 从 `(0.0, 0.0, 0°)` 驶向走廊前方路点 `(4.5, 0.0)`，
    一名低头看手机的行人从对面 `(3.8, +0.06)` 沿走廊逆向匀速走来 (`vx = -0.45 m/s`)！
    DWA 在每个 `dt = 0.1s` 搜索 `(v ∈ [0.1, 0.9] m/s, ω ∈ [-1.6, +1.6] rad/s)` 前滚 `1.2s` 圆弧择优避让！
    """
    dt = 0.10
    rx, ry, rth = 0.0, 0.0, 0.0
    ped_x, ped_y = 3.6, 0.06
    goal = np.array([4.5, 0.0])

    robot_traj, ped_traj = [[rx, ry]], [[ped_x, ped_y]]
    min_ped_dist = 999.0

    v_grid = np.linspace(0.15, 0.85, 8)
    w_grid = np.linspace(-1.6, 1.6, 17)

    for _ in range(80):
        best_j = -1e9
        best_vw = (0.4, 0.0)

        for v in v_grid:
            for w in w_grid:
                # 在局部前瞻窗口 H = 12 步 (1.2s) 内推演差速圆弧与行人未来位置相对安全距离！
                sx, sy, sth = rx, ry, rth
                min_clear = 999.0
                for h in range(1, 13):
                    sth += w * dt
                    sx += v * math.cos(sth) * dt
                    sy += v * math.sin(sth) * dt
                    fut_px = ped_x - 0.42 * (h * dt)
                    min_clear = min(min_clear, math.hypot(sx - fut_px, sy - ped_y))

                if min_clear < 0.50:
                    continue  # 碰撞硬否决护栏（保持 >= 50cm 行人社交安全半径！）

                heading_to_goal = math.atan2(goal[1] - sy, goal[0] - sx)
                ang_err = abs(math.atan2(math.sin(heading_to_goal - sth), math.cos(heading_to_goal - sth)))
                dist_goal = math.hypot(goal[0] - sx, goal[1] - sy)
                j_score = -2.2 * dist_goal - 0.6 * ang_err + 0.8 * min(min_clear, 1.2) + 0.3 * v
                if j_score > best_j:
                    best_j = j_score
                    best_vw = (float(v), float(w))

        v_cmd, w_cmd = best_vw
        rth += w_cmd * dt
        rx += v_cmd * math.cos(rth) * dt
        ry += v_cmd * math.sin(rth) * dt
        ped_x -= 0.42 * dt

        robot_traj.append([rx, ry])
        ped_traj.append([ped_x, ped_y])
        min_ped_dist = min(min_ped_dist, math.hypot(rx - ped_x, ry - ped_y))
        if math.hypot(rx - goal[0], ry - goal[1]) < 0.20:
            break

    return {"robot": np.array(robot_traj), "ped": np.array(ped_traj), "min_dist": min_ped_dist, "final_err": math.hypot(rx - goal[0], ry - goal[1])}


def main() -> None:
    print("=" * 78)
    print("Phase 11 - 07: 视觉语言导航 (VLN) —— VLM 语义前沿探索与局部 DWA 动态行人避让")
    print("=" * 78)

    res_nearest = run_frontier_exploration(use_vlm_semantics=False)
    res_semantic = run_frontier_exploration(use_vlm_semantics=True)
    res_dwa = simulate_local_dwa_pedestrian_avoidance()

    dist_near = float(res_nearest["dist"])
    dist_sem = float(res_semantic["dist"])
    assert dist_sem < 0.62 * dist_near, f"VLM semantic frontier must save significant travel distance: {dist_sem:.2f}m vs {dist_near:.2f}m"
    assert float(res_dwa["min_dist"]) > 0.48 and float(res_dwa["final_err"]) < 0.22, (
        f"DWA obstacle avoidance failed: min_dist={res_dwa['min_dist']:.2f}m, err={res_dwa['final_err']:.2f}m"
    )

    print('\n[1] 陌生三居室寻找“吹风机 (Hair Dryer)”前沿探索里程对比:')
    print(f"  ⚠️ 传统几何最近前沿 (`Nearest Frontier`) : 先误入厨房与储物间白跑冤枉路，总里程 = **{dist_near:.2f} m** ({res_nearest['steps']} 步)")
    print(f"  🚀 VLM 常识引导前沿 (`Semantic VLN`)     : 识别浴室镜台线索直奔右翼，总里程 = **{dist_sem:.2f} m** (**节省 {(1 - dist_sem/dist_near)*100:.1f}% 路程！**)")

    print("\n[2] 底层 20Hz DWA 走廊迎面行人动态避障实测:")
    print(f"  ✓ 与逆向行走路人的最小安全净空 = **{float(res_dwa['min_dist'])*100:.1f} cm (> 48 cm 社交红线！)** | 路点到达误差 = {float(res_dwa['final_err'])*100:.1f} cm")

    # 三合一可视化
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0))

    # 左图 & 中图：对比盲目几何前沿 vs VLM 语义前沿在未知黑雾地图上的探索足迹
    for ax, res, title_str, col in [
        (axes[0], res_nearest, f"Geometric Nearest Frontier ({dist_near:.1f}m: Detours Kitchen!)", "#e67e22"),
        (axes[1], res_semantic, f"VLM Semantic Frontier ({dist_sem:.1f}m: Straight to Bath!)", "#27ae60"),
    ]:
        bel = np.asarray(res["belief"])
        vis_img = np.zeros((*bel.shape, 3), dtype=np.float32)
        vis_img[bel == -1] = [0.82, 0.85, 0.88]  # 未知迷雾灰
        vis_img[bel == 0] = [0.98, 0.99, 1.00]   # 已探索自由白
        vis_img[bel == 1] = [0.18, 0.24, 0.31]   # 墙壁深蓝黑
        ax.imshow(vis_img, origin="lower", extent=[0.0, 9.0, 0.0, 9.0])
        pth = np.asarray(res["path"])
        ax.plot(pth[:, 0], pth[:, 1], "o-", color=col, lw=2.5, ms=3.5, label="Exploration Path")
        ax.scatter([3.6], [3.8], marker="^", s=130, color="#2980b9", edgecolors="black", zorder=6, label="Start")
        ax.scatter([7.95], [4.50], marker="*", s=220, color="#f1c40f", edgecolors="black", zorder=6, label="Hair Dryer Goal")
        ax.text(1.2, 7.8, "Kitchen", fontsize=9.0, fontweight="bold")
        ax.text(4.5, 7.8, "Closet", ha="center", fontsize=9.0, fontweight="bold")
        ax.text(7.8, 7.8, "Bathroom", ha="center", fontsize=9.0, fontweight="bold")
        ax.set_title(title_str, fontsize=9.8)
        ax.set_xlabel("World X (m)")
        ax.set_ylabel("World Y (m)")
        ax.legend(loc="lower left", fontsize=7.8)

    # 右图：局部 DWA 圆弧避让迎面行人时空轨迹
    r_tr = np.asarray(res_dwa["robot"])
    p_tr = np.asarray(res_dwa["ped"])
    axes[2].plot(r_tr[:, 0], r_tr[:, 1], "o-", color="#27ae60", lw=2.6, ms=4.0, label="Robot DWA Smooth Evasive Arc")
    axes[2].plot(p_tr[:, 0], p_tr[:, 1], "s--", color="#e74c3c", lw=2.0, ms=3.5, alpha=0.8, label="Oncoming Pedestrian (-0.42 m/s)")
    # 标出交汇最近时刻两者的社交安全圈
    d_seq = np.linalg.norm(r_tr - p_tr, axis=-1)
    idx_closest = int(np.argmin(d_seq))
    c_ped = plt.Circle(p_tr[idx_closest], 0.48, color="#e74c3c", alpha=0.18, label="48cm Social Safety Zone at Pass")
    axes[2].add_patch(c_ped)
    axes[2].scatter([r_tr[idx_closest, 0]], [r_tr[idx_closest, 1]], s=110, color="#27ae60", edgecolors="black", zorder=6)
    axes[2].scatter([p_tr[idx_closest, 0]], [p_tr[idx_closest, 1]], s=110, color="#c0392b", edgecolors="black", zorder=6)
    axes[2].scatter([4.5], [0.0], marker="*", s=220, color="#f1c40f", edgecolors="black", zorder=6, label="Corridor Sub-Goal")
    axes[2].set_title(f"20Hz Local DWA Dynamic Avoidance (MinClear={float(res_dwa['min_dist'])*100:.0f}cm)", fontsize=9.8)
    axes[2].set_xlabel("Corridor X (m)")
    axes[2].set_ylabel("Corridor Y (m)")
    axes[2].set_aspect("equal")
    axes[2].set_ylim(-1.3, 1.3)
    axes[2].grid(True, ls="--", alpha=0.35)
    axes[2].legend(loc="lower left", fontsize=7.6)

    fig.tight_layout()
    print("\n[3] 保存语义前沿探索与局部 DWA 动态避障三联图:")
    save_fig(fig, phase=11, filename="07_vln_frontier_and_local_dwa.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 如果机器人在浴室里把所有角落都扫完了（浴室前沿全部清零），发现今天主人恰好把吹风机忘在了客厅茶几上，算法会卡死在浴室吗？")
    print("A1: 绝不会卡死！因为一旦浴室全部栅格由 `UNKNOWN` 翻成 `FREE`，浴室内部的 Frontier 集合自动消失归零；")
    print("    全局前沿优先队列自然弹出下一个次高分的客厅/卧室未知前沿，保证对异常摆放具备 **100% 图完备兜底探索能力**！")
    print("\nQ2: 在移动操作任务最后一步（底盘距离桌子 0.8m 准备伸机械臂拿吹风机），为什么不继续用 2D 栅格 DWA 贴死桌子，而要切给全身/VLA 控制器？")
    print("A2: 2D 激光雷达往往扫不到悬空的桌面边缘（或把整张桌子当成不可靠近的死墙）；最后 1 米切入三维 RGB-D 全身手眼协调控制，")
    print("    能让底盘停在最佳可操作度距离，同时伸出机械臂探入桌面上方精准抓取！")


if __name__ == "__main__":
    main()
