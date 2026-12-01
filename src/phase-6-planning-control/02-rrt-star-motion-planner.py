"""
02 - 采样运动规划三剑客：RRT、双向 RRT-Connect (剪枝) 与渐近最优 RRT*
================================================================================

概念引入：
    面对高维非凸构型空间 `C_free`，从零手写对比现代工业运动规划库（MoveIt 2 / OMPL）的三大核心引擎：
      1. **基础 `RRT`**：随机采样驱动 Voronoi 空白扩张，能找路但路径呈锯齿折线（概率完备但永不收敛最优！）；
      2. **双向 `RRT-Connect` + `Shortcut Smoothing`**：起点树与终点树同时相向生长贪心握手，速度比单向 RRT 快一个数量级，
         配合随机捷径剪枝即可在几毫秒内产出高质量平滑折线（工业实时点到点首选！）；
      3. **渐近最优 `RRT*`**：新增邻域择优认父 (`ChooseParent`) 与反向重连 (`Rewire`)，随采样增加渐近逼近全局最短无碰撞路径！
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从零实现 RRT、双向 RRT-Connect、渐近最优 RRT* 与随机捷径剪枝器
# ============================================================================


def _load_cspace_module():
    p01 = Path(__file__).resolve().parent / "01-cspace-collision-checking.py"
    spec = spec_from_file_location("cspace01", p01)
    mod = module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules["cspace01"] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


@dataclass
class TreeNode:
    q: np.ndarray
    parent: int | None
    cost: float = 0.0


def steer(q_from: np.ndarray, q_to: np.ndarray, step_size: float) -> np.ndarray:
    diff = q_to - q_from
    d = float(np.linalg.norm(diff))
    return q_to.copy() if d <= step_size else q_from + (step_size / d) * diff


def path_length(path: list[np.ndarray]) -> float:
    return float(sum(np.linalg.norm(path[i + 1] - path[i]) for i in range(len(path) - 1)))


def extract_path(nodes: list[TreeNode], leaf_idx: int) -> list[np.ndarray]:
    out = []
    curr: int | None = leaf_idx
    while curr is not None:
        out.append(nodes[curr].q.copy())
        curr = nodes[curr].parent
    out.reverse()
    return out


def shortcut_smooth(path: list[np.ndarray], edge_free_fn, n_iters: int = 80, seed: int = 0) -> list[np.ndarray]:
    """随机捷径剪枝：若折线上非相邻两点连线无碰撞，则直接跳过中间冗余拐点"""
    rng = np.random.default_rng(seed)
    pts = [p.copy() for p in path]
    for _ in range(n_iters):
        if len(pts) <= 2:
            break
        i, j = sorted(rng.choice(len(pts), size=2, replace=False).tolist())
        if j - i > 1 and edge_free_fn(pts[i], pts[j]):
            pts = pts[: i + 1] + pts[j:]
    return pts


def plan_rrt(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    edge_free_fn,
    bounds: tuple[float, float] = (-np.pi, np.pi),
    step_size: float = 0.22,
    goal_bias: float = 0.10,
    max_iters: int = 1500,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[TreeNode], int]:
    rng = np.random.default_rng(seed)
    nodes = [TreeNode(q_start.copy(), parent=None, cost=0.0)]

    for it in range(1, max_iters + 1):
        q_rand = q_goal.copy() if rng.random() < goal_bias else rng.uniform(bounds[0], bounds[1], size=len(q_start))
        dists = [float(np.linalg.norm(n.q - q_rand)) for n in nodes]
        near_idx = int(np.argmin(dists))
        q_new = steer(nodes[near_idx].q, q_rand, step_size)

        if edge_free_fn(nodes[near_idx].q, q_new):
            new_cost = nodes[near_idx].cost + float(np.linalg.norm(q_new - nodes[near_idx].q))
            nodes.append(TreeNode(q_new, parent=near_idx, cost=new_cost))
            if float(np.linalg.norm(q_new - q_goal)) <= step_size and edge_free_fn(q_new, q_goal):
                nodes.append(TreeNode(q_goal.copy(), parent=len(nodes) - 1, cost=new_cost + float(np.linalg.norm(q_goal - q_new))))
                return extract_path(nodes, len(nodes) - 1), nodes, it

    raise RuntimeError("Vanilla RRT failed to find path within max_iters")


def plan_rrt_connect(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    edge_free_fn,
    bounds: tuple[float, float] = (-np.pi, np.pi),
    step_size: float = 0.22,
    max_iters: int = 800,
    seed: int = 42,
) -> tuple[list[np.ndarray], int]:
    """双向快速扩展随机树 (RRT-Connect)：两棵树交替采样 + 贪心连续推进握手！"""
    rng = np.random.default_rng(seed)
    tree_a = [TreeNode(q_start.copy(), parent=None)]
    tree_b = [TreeNode(q_goal.copy(), parent=None)]
    swapped = False

    for it in range(1, max_iters + 1):
        q_rand = rng.uniform(bounds[0], bounds[1], size=len(q_start))
        near_a = int(np.argmin([np.linalg.norm(n.q - q_rand) for n in tree_a]))
        q_new = steer(tree_a[near_a].q, q_rand, step_size)

        if edge_free_fn(tree_a[near_a].q, q_new):
            tree_a.append(TreeNode(q_new, parent=near_a))
            idx_a_new = len(tree_a) - 1

            # Connect 阶段：让另一棵树 tree_b 朝着 q_new 贪心连续迈步直到撞障或直接连通！
            near_b = int(np.argmin([np.linalg.norm(n.q - q_new) for n in tree_b]))
            curr_b = near_b
            while True:
                q_step = steer(tree_b[curr_b].q, q_new, step_size)
                if not edge_free_fn(tree_b[curr_b].q, q_step):
                    break
                tree_b.append(TreeNode(q_step, parent=curr_b))
                curr_b = len(tree_b) - 1
                if float(np.linalg.norm(q_step - q_new)) < 1e-6:
                    path_a = extract_path(tree_a, idx_a_new)
                    path_b = extract_path(tree_b, curr_b)
                    path_b.reverse()
                    joined = path_a + path_b[1:]
                    if swapped:
                        joined.reverse()
                    return joined, it

        tree_a, tree_b = tree_b, tree_a
        swapped = not swapped

    raise RuntimeError("RRT-Connect failed to find path")


def plan_rrt_star(
    q_start: np.ndarray,
    q_goal: np.ndarray,
    edge_free_fn,
    bounds: tuple[float, float] = (-np.pi, np.pi),
    step_size: float = 0.24,
    rewire_radius: float = 0.65,
    goal_bias: float = 0.08,
    n_iters: int = 650,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[TreeNode]]:
    """渐近最优 RRT*：包含超球邻域择优认父 (ChooseParent) 与反向重连传播代价更新 (Rewire)！"""
    rng = np.random.default_rng(seed)
    nodes = [TreeNode(q_start.copy(), parent=None, cost=0.0)]
    goal_indices: list[int] = []

    def propagate_cost_update(parent_idx: int) -> None:
        for idx, nd in enumerate(nodes):
            if nd.parent == parent_idx:
                nd.cost = nodes[parent_idx].cost + float(np.linalg.norm(nd.q - nodes[parent_idx].q))
                propagate_cost_update(idx)

    for _ in range(n_iters):
        q_rand = q_goal.copy() if rng.random() < goal_bias else rng.uniform(bounds[0], bounds[1], size=len(q_start))
        dists = np.array([np.linalg.norm(n.q - q_rand) for n in nodes])
        near_idx = int(np.argmin(dists))
        q_new = steer(nodes[near_idx].q, q_rand, step_size)
        if not edge_free_fn(nodes[near_idx].q, q_new):
            continue

        # 1. ChooseParent：在半径 r 邻域内寻找能使总累计路径长度最小的合法父节点
        d_new = np.array([np.linalg.norm(n.q - q_new) for n in nodes])
        neighbor_ids = np.where(d_new <= rewire_radius)[0]

        best_parent = near_idx
        best_cost = nodes[near_idx].cost + float(d_new[near_idx])
        for nb in neighbor_ids:
            cand_cost = nodes[nb].cost + float(d_new[nb])
            if cand_cost < best_cost and edge_free_fn(nodes[nb].q, q_new):
                best_parent = int(nb)
                best_cost = cand_cost

        new_idx = len(nodes)
        nodes.append(TreeNode(q_new, parent=best_parent, cost=best_cost))

        # 2. Rewire：检查邻域节点若改认 q_new 为父是否更短，若是则斩断旧边重连并向下游传播代价下降！
        for nb in neighbor_ids:
            if nb == best_parent:
                continue
            via_new_cost = best_cost + float(d_new[nb])
            if via_new_cost + 1e-6 < nodes[nb].cost and edge_free_fn(q_new, nodes[nb].q):
                nodes[nb].parent = new_idx
                nodes[nb].cost = via_new_cost
                propagate_cost_update(int(nb))

        if float(np.linalg.norm(q_new - q_goal)) <= step_size and edge_free_fn(q_new, q_goal):
            g_cost = nodes[new_idx].cost + float(np.linalg.norm(q_goal - q_new))
            nodes.append(TreeNode(q_goal.copy(), parent=new_idx, cost=g_cost))
            goal_indices.append(len(nodes) - 1)

    assert goal_indices, "RRT* did not reach goal within n_iters"
    best_goal_idx = min(goal_indices, key=lambda idx: nodes[idx].cost)
    return extract_path(nodes, best_goal_idx), nodes


def main() -> None:
    print("=" * 78)
    print("Phase 6 - 02: 采样运动规划对比 —— RRT vs RRT-Connect (+剪枝) vs 渐近最优 RRT*")
    print("=" * 78)

    mod01 = _load_cspace_module()
    # 布置位于前臂扫掠半径处 (r ≈ 0.60m > l1) 的三颗障碍柱：伸直手臂必撞，唯有主动折叠手肘穿过狭窄构型走廊才能通行！
    corridor_obstacles = [
        (np.array([0.46, 0.38]), 0.095),
        (np.array([-0.16, 0.57]), 0.095),
        (np.array([0.40, -0.45]), 0.095),
    ]
    checker = mod01.PlanarArmCollisionChecker(obstacles=corridor_obstacles)
    edge_ok = lambda a, b: checker.is_edge_free_bisection(a, b, max_step=0.05)[0]

    # 设定起点（右下象限伸展）到终点（左上象限伸展，中间被两颗障碍柱死死挡住直线通路！）
    q_start = np.array([0.0, 0.0])
    q_goal = np.array([2.55, 0.0])
    assert checker.is_state_free(q_start) and checker.is_state_free(q_goal)

    path_rrt, tree_rrt, iters_rrt = plan_rrt(q_start, q_goal, edge_ok, seed=12)
    path_bi, iters_bi = plan_rrt_connect(q_start, q_goal, edge_ok, seed=12)
    path_bi_smooth = shortcut_smooth(path_bi, edge_ok, n_iters=90, seed=12)
    path_star, tree_star = plan_rrt_star(q_start, q_goal, edge_ok, n_iters=650, seed=12)

    len_rrt = path_length(path_rrt)
    len_bi_raw = path_length(path_bi)
    len_bi_smooth = path_length(path_bi_smooth)
    len_star = path_length(path_star)

    # 严格验证所有输出路径每一段均 100% 无碰撞，且 RRT* / 剪枝路径显著优于原始锯齿 RRT！
    for p_list in (path_rrt, path_bi, path_bi_smooth, path_star):
        for i in range(len(p_list) - 1):
            assert edge_ok(p_list[i], p_list[i + 1]), "Planned path segment collided!"
    assert iters_bi < iters_rrt, f"Expected RRT-Connect faster than single-tree RRT: {iters_bi} vs {iters_rrt}"
    assert len_star < len_rrt and len_bi_smooth < len_bi_raw

    print("\n[1] 多障碍物非凸 C-Space 规划基准对比结果:")
    print(f"  • 基础单向 RRT              : 首次命中迭代 = {iters_rrt:4d} 步 | 关节路径长度 = {len_rrt:.3f} rad (锯齿严重)")
    print(f"  • 双向 RRT-Connect (原始)   : 首次握手迭代 = **{iters_bi:4d} 步** | 关节路径长度 = {len_bi_raw:.3f} rad")
    print(f"  • RRT-Connect + 捷径剪枝    : 剪枝后拐点数 = {len(path_bi_smooth):4d} 个 | 关节路径长度 = **{len_bi_smooth:.3f} rad** (工业实时首选!)")
    print(f"  • 渐近最优 RRT* (650 iters) : 重连优化树高 = {len(tree_star):4d} 点 | 关节路径长度 = **{len_star:.3f} rad**")

    # 2. 预计算背景 C-Space 障碍底图供可视化叠加
    gn = 130
    g1 = np.linspace(-np.pi, np.pi, gn)
    g2 = np.linspace(-np.pi, np.pi, gn)
    cmap_obs = np.array([[checker.signed_clearance(np.array([x, y])) <= 0.0 for x in g1] for y in g2], dtype=float)

    fig = plt.figure(figsize=(15.2, 5.5))

    # 左图：C-Space 中 RRT* 辐射状最优树结构 + 三种路径几何对比
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.contourf(g1, g2, cmap_obs, levels=[-0.5, 0.5, 1.5], colors=["#f8f9fa", "#e74c3c"], alpha=0.72)
    for nd in tree_star:
        if nd.parent is not None:
            qp = tree_star[nd.parent].q
            ax1.plot([qp[0], nd.q[0]], [qp[1], nd.q[1]], "-", color="#95a5a6", lw=0.45, alpha=0.45)

    p_rrt_a = np.array(path_rrt)
    p_bis_a = np.array(path_bi_smooth)
    p_str_a = np.array(path_star)
    ax1.plot(p_rrt_a[:, 0], p_rrt_a[:, 1], "--", color="#e67e22", lw=2.0, label=f"Vanilla RRT (L={len_rrt:.2f} rad)")
    ax1.plot(p_bis_a[:, 0], p_bis_a[:, 1], "-.", color="#2980b9", lw=2.4, label=f"RRT-Connect + Shortcut (L={len_bi_smooth:.2f} rad)")
    ax1.plot(p_str_a[:, 0], p_str_a[:, 1], "-", color="#27ae60", lw=2.8, label=f"RRT* Rewired Optimal (L={len_star:.2f} rad)")
    ax1.scatter(*q_start, color="#2c3e50", s=70, zorder=5, label="q_start")
    ax1.scatter(*q_goal, color="#8e44ad", marker="*", s=160, zorder=6, label="q_goal")
    ax1.set_aspect("equal")
    ax1.set_title("C-Space Search Tree (RRT* Fan-Out) & Planned Paths", fontsize=10.8)
    ax1.set_xlabel("Joint q_1 (rad)")
    ax1.set_ylabel("Joint q_2 (rad)")
    ax1.legend(loc="lower left", fontsize=7.8)

    # 右图：物理工作空间中机械臂沿 RRT* 无碰撞扫掠绕开全部 3 颗障碍柱的序列残影！
    ax2 = fig.add_subplot(1, 2, 2)
    for oc, orad in checker.obstacles:
        ax2.add_patch(plt.Circle(oc, orad, color="#c0392b", alpha=0.82))

    # 均匀插值 14 个中间构型绘制连杆扫掠包络
    s_dense = np.linspace(0.0, 1.0, 14)
    cum_d = np.insert(np.cumsum(np.linalg.norm(np.diff(p_str_a, axis=0), axis=1)), 0, 0.0)
    cum_d /= cum_d[-1]
    ee_sweep = []
    for k_idx, s_val in enumerate(s_dense):
        q_interp = np.array([np.interp(s_val, cum_d, p_str_a[:, 0]), np.interp(s_val, cum_d, p_str_a[:, 1])])
        p0, p1, p2 = checker.forward_joints(q_interp)
        ee_sweep.append(p2)
        col_arm = "#2c3e50" if k_idx == 0 else ("#8e44ad" if k_idx == len(s_dense) - 1 else "#3498db")
        al = 0.95 if k_idx in (0, len(s_dense) - 1) else 0.32
        lbl = "Start Arm Pose" if k_idx == 0 else ("Goal Arm Pose" if k_idx == len(s_dense) - 1 else None)
        ax2.plot([p0[0], p1[0], p2[0]], [p0[1], p1[1], p2[1]], "-o", color=col_arm, lw=2.6, ms=4.5, alpha=al, label=lbl)

    ee_arr = np.array(ee_sweep)
    ax2.plot(ee_arr[:, 0], ee_arr[:, 1], "-", color="#27ae60", lw=2.4, label="Collision-Free EE Path")
    ax2.set_aspect("equal")
    ax2.set_xlim(-0.88, 0.88)
    ax2.set_ylim(-0.88, 0.88)
    ax2.set_title("2D Workspace Execution: Sweeping Safely Around Obstacles", fontsize=10.8)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="lower left", fontsize=8.2)

    fig.tight_layout()
    print("\n[2] 保存采样规划树与机械臂扫掠避障图:")
    save_fig(fig, phase=6, filename="02_rrt_connect_vs_rrt_star.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么在左图中 RRT* 生成的灰色搜索树枝干呈优美的“从起点向外辐射状直丝”，而普通 RRT 的树像杂乱海藻？")
    print("A1: 这正是 `Rewire` 邻域重连的直观签名！每当树中心刷出更近的采样点，周围绕远路的旧树枝就会纷纷斩断旧父边、")
    print("    改连到更靠近起点的主干上，使整棵树渐近逼近以起点为源的最短测地线场！")
    print("\nQ2: 既然 RRT* 渐近最优，为什么工业机械臂实时抓取中 `RRT-Connect + Shortcut` 反而用得更普遍？")
    print("A2: 在 7 维空间中，RRT* 的超球体积随维度指数衰减，要收敛到最优往往需数千次碰撞检测（耗时数百毫秒）；")
    print("    而 `RRT-Connect` 双向夹击通常几十步即打通狭窄通道，再花 2ms 做 50 次捷径拉直，性价比极高！")


if __name__ == "__main__":
    main()
