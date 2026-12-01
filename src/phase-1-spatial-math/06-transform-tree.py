"""
06-transform-tree.py
====================
Phase 1 - 第 6 讲（实战项目 1）：迷你版 ROS 2 TF2 动态坐标变换树 TransformTree

学习目标：
    1. 从零设计并实现工业级思想的坐标变换树 TransformTree：
       - 支持静态外参边 (STATIC) 与高频关节/感知动态边 (DYNAMIC) 注册及权限保护
       - 支持单父节点树拓扑约束与任意深度循环依赖 (Cycle) 检测拦截
       - 基于最近公共祖先 (LCA, Lowest Common Ancestor) 高效查询任意两坐标系相对变换
         lookup_transform(target_frame, source_frame) -> ^target T_source
    2. 构建包含 world、base、6-DoF 机械臂关节链 (link1..link6)、gripper、wrist_cam、table_cam、mug
       的完整双相机具身操作场景树
    3. 验证 Eye-to-Hand 与 Eye-in-Hand 手眼多路径闭环一致性，并绘制机械臂动态运动前后的 3D 骨架与视线图

运行方式（仓库根目录）：
    ./venv/bin/python src/phase-1-spatial-math/06-transform-tree.py
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.transforms import (
    inv_se3,
    is_rotation_matrix,
    make_se3,
    rot_x,
    rot_y,
    rot_z,
    transform_points,
)
from src.utils.viz_3d import (
    draw_frame,
    draw_line,
    draw_point,
    save_fig,
    set_axes_equal,
)
import matplotlib.pyplot as plt


# ============================================================================
# 第二部分核心实现：迷你版 ROS 2 TF2 坐标变换树 TransformTree
# ============================================================================


@dataclass
class TransformEdge:
    """存储树中单条有向边 parent -> child 的相对位姿 ^parent T_child 及静态标志"""

    parent: str
    child: str
    T_parent_child: np.ndarray
    is_static: bool = False


class TransformTree:
    """
    迷你版 ROS 2 TF2 动态坐标变换树：
        - 每个非根节点 child 只存储唯一父节点 parent 及相对位姿 ^parent T_child ∈ SE(3)
        - O(N) 空间复杂度维护全机器人几十个坐标系的一致性
        - 遵循 ROS 2 lookup_transform(target_frame, source_frame) 语义：
          返回 ^target T_source，满足 p_target = (^target T_source) @ p_source
    """

    def __init__(self) -> None:
        self._edges: dict[str, TransformEdge] = {}     # child -> TransformEdge
        self._children: dict[str, list[str]] = {}      # parent -> [child, ...]
        self._frames: set[str] = set()

    @staticmethod
    def _validate_se3(T: np.ndarray, name: str) -> np.ndarray:
        T = np.asarray(T, dtype=float)
        if T.shape != (4, 4) or not np.allclose(T[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
            raise ValueError(f"[{name}] 非法 4x4 齐次矩阵形状或底行不为 [0, 0, 0, 1]")
        if not is_rotation_matrix(T[:3, :3], tol=1e-5):
            raise ValueError(f"[{name}] 旋转块不满足 SO(3) 正交与右手约束")
        return T.copy()

    def _is_ancestor(self, candidate_ancestor: str, node: str) -> bool:
        """沿父指针向上回溯，判断 candidate_ancestor 是否已经是 node 的祖先（用于环检测）"""
        curr: str | None = node
        visited: set[str] = set()
        while curr is not None:
            if curr == candidate_ancestor:
                return True
            if curr in visited:
                break
            visited.add(curr)
            edge = self._edges.get(curr)
            curr = edge.parent if edge is not None else None
        return False

    def set_transform(
        self,
        parent: str,
        child: str,
        T_parent_child: np.ndarray,
        is_static: bool = False,
    ) -> None:
        """
        注册或更新有向变换边 parent -> child (^parent T_child)：
            1. 拦截自环 (parent == child) 与多跳有向环 (child 已是 parent 的祖先)
            2. 保护静态外参边：已注册为 static 的边禁止被普通动态更新静默覆盖
            3. 维护单父节点树不变量（若重挂载父节点则清理旧父节点的子列表）
        """
        if not parent or not child:
            raise ValueError("坐标系名称不能为空字符串")
        if parent == child:
            raise ValueError(f"循环依赖错误：禁止坐标系自环 '{parent}' -> '{child}'")
        if self._is_ancestor(child, parent):
            raise ValueError(
                f"循环依赖错误：'{child}' 已经是 '{parent}' 的上游祖先，添加 '{parent}' -> '{child}' 会形成闭环！"
            )

        T_clean = self._validate_se3(T_parent_child, f"{parent}->{child}")

        existing = self._edges.get(child)
        if existing is not None:
            if existing.is_static and not is_static:
                raise ValueError(
                    f"静态边保护：'{existing.parent}' -> '{child}' 已注册为 STATIC 外参，禁止用动态边覆盖！"
                )
            if existing.parent != parent:
                self._children[existing.parent].remove(child)

        self._edges[child] = TransformEdge(
            parent=parent,
            child=child,
            T_parent_child=T_clean,
            is_static=is_static,
        )
        self._frames.add(parent)
        self._frames.add(child)
        self._children.setdefault(parent, [])
        if child not in self._children[parent]:
            self._children[parent].append(child)

    def get_ancestors_to_root(self, frame: str) -> list[str]:
        """返回从 frame 一直回溯到所属连通分量根节点的路径 [frame, parent, ..., root]"""
        if frame not in self._frames:
            raise KeyError(f"未知坐标系 '{frame}'（尚未在 TF 树中注册）")
        chain = [frame]
        curr = frame
        while curr in self._edges:
            curr = self._edges[curr].parent
            chain.append(curr)
        return chain

    def find_lca(self, frame_a: str, frame_b: str) -> str:
        """查找两个坐标系的最近公共祖先 (Lowest Common Ancestor, LCA)"""
        ancestors_a = self.get_ancestors_to_root(frame_a)
        ancestors_b = self.get_ancestors_to_root(frame_b)
        set_a = set(ancestors_a)
        for node in ancestors_b:
            if node in set_a:
                return node
        raise ValueError(f"坐标系 '{frame_a}' 与 '{frame_b}' 属于互不连通的两棵独立子树，无法求解相对变换！")

    def _accumulate_from_ancestor(self, ancestor: str, descendant: str) -> np.ndarray:
        """沿树边自底向上收集 descendant -> ... -> ancestor，合成 ^ancestor T_descendant"""
        T = np.eye(4, dtype=float)
        curr = descendant
        while curr != ancestor:
            edge = self._edges[curr]
            # 右侧已有 ^curr T_descendant，左乘 ^parent T_curr 得到 ^parent T_descendant
            T = edge.T_parent_child @ T
            curr = edge.parent
        return T

    def lookup_transform(self, target_frame: str, source_frame: str) -> np.ndarray:
        """
        基于最近公共祖先 LCA 查询任意两坐标系的相对变换 ^target T_source：
            1) 找到 lca = LCA(target_frame, source_frame)（局部子树查询无需多余攀爬到全局 world）
            2) 分别累积 ^lca T_target 与 ^lca T_source
            3) 利用解析求逆合成：^target T_source = (^lca T_target)^-1 · ^lca T_source
        """
        if target_frame == source_frame:
            if target_frame not in self._frames:
                raise KeyError(f"未知坐标系 '{target_frame}'")
            return np.eye(4, dtype=float)

        lca = self.find_lca(target_frame, source_frame)
        T_lca_target = self._accumulate_from_ancestor(lca, target_frame)
        T_lca_source = self._accumulate_from_ancestor(lca, source_frame)
        return inv_se3(T_lca_target) @ T_lca_source

    def transform_point(self, target_frame: str, source_frame: str, point_in_source: np.ndarray) -> np.ndarray:
        """便捷接口：将 source_frame 下的三维点(集)直接转换至 target_frame 下"""
        T_target_source = self.lookup_transform(target_frame, source_frame)
        return transform_points(T_target_source, point_in_source)

    def format_tree(self, root: str = "world") -> str:
        """生成可读的 ASCII 树状拓扑结构图（标注 [STATIC] 与 [DYNAMIC]）"""
        lines = [f"{root} (ROOT)"]

        def _dfs(node: str, prefix: str) -> None:
            kids = self._children.get(node, [])
            for idx, ch in enumerate(kids):
                is_last = idx == len(kids) - 1
                connector = "└── " if is_last else "├── "
                tag = "STATIC" if self._edges[ch].is_static else "DYNAMIC"
                t_vec = np.round(self._edges[ch].T_parent_child[:3, 3], 3)
                lines.append(f"{prefix}{connector}{ch}  [{tag}, t={t_vec.tolist()}]")
                next_prefix = prefix + ("    " if is_last else "│   ")
                _dfs(ch, next_prefix)

        _dfs(root, "")
        return "\n".join(lines)


# ============================================================================
# 辅助函数：构建 6-DoF 机械臂 + 双相机 + 目标水杯完整机器人场景树
# ============================================================================


def update_6dof_arm_joints(tf: TransformTree, q_rad: np.ndarray) -> None:
    """
    根据 6 个关节角 q = [q1..q6] (rad) 更新机械臂动态关节边 base -> link1 -> ... -> link6：
        简化类 UR5 / Franka 串联几何构型：
            - joint 1 (link1): 基座上方 0.14m，绕 Z 轴水平回转 q1
            - joint 2 (link2): 肩部上方 0.10m，绕 Y 轴俯仰大臂 q2
            - joint 3 (link3): 大臂长 0.30m (沿 +Z)，绕 Y 轴俯仰小臂 q3
            - joint 4 (link4): 小臂长 0.26m (沿 +X)，绕 Z 轴腕部回转 q4
            - joint 5 (link5): 腕部偏移 0.08m (沿 +X)，绕 Y 轴腕部俯仰 q5
            - joint 6 (link6): 法兰偏移 0.07m (沿 +Z)，绕 Z 轴末端自转 q6
    """
    q1, q2, q3, q4, q5, q6 = q_rad
    tf.set_transform("base", "link1", make_se3(rot_z(q1), [0.0, 0.0, 0.14]), is_static=False)
    tf.set_transform("link1", "link2", make_se3(rot_y(q2), [0.0, 0.0, 0.10]), is_static=False)
    tf.set_transform("link2", "link3", make_se3(rot_y(q3), [0.0, 0.0, 0.30]), is_static=False)
    tf.set_transform("link3", "link4", make_se3(rot_z(q4), [0.26, 0.0, 0.0]), is_static=False)
    tf.set_transform("link4", "link5", make_se3(rot_y(q5), [0.08, 0.0, 0.0]), is_static=False)
    tf.set_transform("link5", "link6", make_se3(rot_z(q6), [0.0, 0.0, 0.07]), is_static=False)


def build_robot_workcell_tree(q_init: np.ndarray) -> TransformTree:
    """组装包含静态标定外参与动态关节/感知边的完整具身工作站 TF 树"""
    tf = TransformTree()

    # 1) 静态安装外参：机械臂基座 {base} 与桌面第三人称相机 {table_cam}
    tf.set_transform("world", "base", make_se3(rot_z(np.radians(10.0)), [0.0, -0.12, 0.0]), is_static=True)

    cam_pos = np.array([0.88, -0.40, 0.78])
    target = np.array([0.46, 0.08, 0.18])
    z_c = (target - cam_pos) / np.linalg.norm(target - cam_pos)
    x_c = np.cross(z_c, [0.0, 0.0, 1.0])
    x_c /= np.linalg.norm(x_c)
    y_c = np.cross(z_c, x_c)
    tf.set_transform("world", "table_cam", make_se3(np.column_stack([x_c, y_c, z_c]), cam_pos), is_static=True)

    # 2) 动态关节链：base -> link1 -> link2 -> link3 -> link4 -> link5 -> link6
    update_6dof_arm_joints(tf, q_init)

    # 3) 腕部末端静态外参：夹爪中心 {gripper} 与腕部眼在手上相机 {wrist_cam} 均挂载在法兰 {link6} 下
    tf.set_transform("link6", "gripper", make_se3(rot_y(np.radians(90.0)), [0.09, 0.0, 0.0]), is_static=True)
    tf.set_transform(
        "link6",
        "wrist_cam",
        make_se3(rot_y(np.radians(75.0)) @ rot_z(np.radians(-90.0)), [0.04, 0.05, 0.05]),
        is_static=True,
    )

    # 4) 动态视觉检测边：table_cam 实时检测到的水杯位姿 ^table_cam T_mug
    T_world_mug_true = make_se3(rot_z(np.radians(25.0)), [0.48, 0.06, 0.14])
    T_tablecam_mug = inv_se3(tf.lookup_transform("world", "table_cam")) @ T_world_mug_true
    tf.set_transform("table_cam", "mug", T_tablecam_mug, is_static=False)

    return tf


def plot_workcell_state(ax, tf: TransformTree, title: str) -> None:
    """在指定 3D 子图中绘制当前 TF 树的机械臂连杆骨架、关键坐标系与双相机观测视线"""
    chain_names = ["base", "link1", "link2", "link3", "link4", "link5", "link6", "gripper"]
    chain_T = [tf.lookup_transform("world", name) for name in chain_names]
    chain_pts = np.array([T[:3, 3] for T in chain_T])

    # 绘制机械臂骨架与关节球
    ax.plot(chain_pts[:, 0], chain_pts[:, 1], chain_pts[:, 2], color="#2c3e50", lw=3.6, label="6-DoF Arm Skeleton")
    ax.scatter(chain_pts[:-1, 0], chain_pts[:-1, 1], chain_pts[:-1, 2], color="#34495e", s=38, zorder=5)

    # 绘制腕部相机连杆分支 link6 -> wrist_cam
    T_w_link6 = chain_T[-2]
    T_w_wristcam = tf.lookup_transform("world", "wrist_cam")
    T_w_tablecam = tf.lookup_transform("world", "table_cam")
    T_w_mug = tf.lookup_transform("world", "mug")
    T_w_gripper = chain_T[-1]

    draw_line(ax, T_w_link6[:3, 3], T_w_wristcam[:3, 3], color="#16a085", lw=2.2, ls="-")

    # 绘制核心坐标系三色轴
    draw_frame(ax, np.eye(4), label="{world}", length=0.09, lw=1.6)
    draw_frame(ax, chain_T[0], label="{base}", length=0.10, lw=2.2)
    draw_frame(ax, T_w_gripper, label="{gripper}", length=0.09, lw=2.2)
    draw_frame(ax, T_w_wristcam, label="{wrist_cam}", length=0.08, lw=1.9)
    draw_frame(ax, T_w_tablecam, label="{table_cam}", length=0.10, lw=2.0)
    draw_frame(ax, T_w_mug, label="{mug}", length=0.08, lw=2.0)

    # 绘制目标水杯圆柱体与双相机视线 + 夹爪剩余误差连线
    th = np.linspace(0.0, 2.0 * np.pi, 30)
    r_m, h_m = 0.038, 0.05
    ring_top = transform_points(T_w_mug, np.column_stack([r_m * np.cos(th), r_m * np.sin(th), np.full_like(th, h_m)]))
    ring_bot = transform_points(T_w_mug, np.column_stack([r_m * np.cos(th), r_m * np.sin(th), np.full_like(th, -h_m)]))
    ax.plot(ring_top[:, 0], ring_top[:, 1], ring_top[:, 2], color="#e67e22", lw=2.0, label="Target Mug")
    ax.plot(ring_bot[:, 0], ring_bot[:, 1], ring_bot[:, 2], color="#d35400", lw=1.5)
    draw_point(ax, T_w_mug[:3, 3], color="#d35400", size=35)

    # 双相机视线 (Sightlines) 与夹爪距离虚线
    ax.plot(
        [T_w_tablecam[0, 3], T_w_mug[0, 3]],
        [T_w_tablecam[1, 3], T_w_mug[1, 3]],
        [T_w_tablecam[2, 3], T_w_mug[2, 3]],
        color="#8e44ad",
        lw=1.5,
        ls="-.",
        label="Table-Cam Sightline",
    )
    ax.plot(
        [T_w_wristcam[0, 3], T_w_mug[0, 3]],
        [T_w_wristcam[1, 3], T_w_mug[1, 3]],
        [T_w_wristcam[2, 3], T_w_mug[2, 3]],
        color="#2980b9",
        lw=1.6,
        ls=":",
        label="Wrist-Cam Sightline",
    )
    ax.plot(
        [T_w_gripper[0, 3], T_w_mug[0, 3]],
        [T_w_gripper[1, 3], T_w_mug[1, 3]],
        [T_w_gripper[2, 3], T_w_mug[2, 3]],
        color="#e74c3c",
        lw=1.8,
        ls="--",
        label="Gripper -> Mug Vector",
    )

    dist_gm = np.linalg.norm(tf.lookup_transform("gripper", "mug")[:3, 3])
    ax.text2D(
        0.02,
        0.96,
        f"||^gripper t_mug|| = {dist_gm * 100:.1f} cm",
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#fef9e7", edgecolor="#f39c12"),
    )
    ax.set_title(title, fontsize=10.8)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.legend(loc="lower left", fontsize=7.6)
    all_pts = np.vstack([chain_pts, T_w_wristcam[:3, 3], T_w_tablecam[:3, 3], T_w_mug[:3, 3], np.zeros(3)])
    set_axes_equal(ax, all_pts, margin=0.08)
    ax.view_init(elev=24, azim=-48)


# ============================================================================
# 主流程：四段式教学演示
# ============================================================================


def main() -> None:
    print("=" * 72)
    print("Phase 1 - 06（实战项目 1）：迷你版 ROS 2 TF2 动态坐标变换树")
    print("=" * 72)

    # ------------------------------------------------------------------------
    # ① 概念引入
    # ------------------------------------------------------------------------
    print("\n【一、概念引入】")
    print("  真实具身机器人拥有底盘、6~7 级关节连杆、夹爪、腕部相机、第三人称相机与多个被操作物体。")
    print("  TF 树让每个模块只需维护“自身相对于父节点”的一条边，查询任意两系关系时自动寻找最近公共祖先 (LCA) 合成。")

    # ------------------------------------------------------------------------
    # ② 从零实现与数值断言验证
    # ------------------------------------------------------------------------
    print("\n【二、从零实现与数值断言验证】")

    q_home = np.radians([15.0, -20.0, 45.0, 0.0, 35.0, 0.0])
    tf = build_robot_workcell_tree(q_home)

    print("\n  当前机器人工作站 TF 树拓扑结构：")
    for line in tf.format_tree("world").splitlines():
        print(f"    {line}")

    # 2.1 LCA 最近公共祖先局部性与跨分支查询验证
    lca_local = tf.find_lca("gripper", "wrist_cam")
    lca_cross = tf.find_lca("wrist_cam", "mug")
    assert lca_local == "link6", f"gripper 与 wrist_cam 的最近公共祖先应为 link6，实际为 {lca_local}"
    assert lca_cross == "world", f"wrist_cam 与 mug 的最近公共祖先应为 world，实际为 {lca_cross}"
    print(f"\n  1) LCA 查找验证通过: LCA(gripper, wrist_cam)='{lca_local}', LCA(wrist_cam, mug)='{lca_cross}'")

    # 2.2 循环依赖检测、静态边防篡改保护与非连通树异常拦截
    # (a) 自环检测
    caught_self_loop = False
    try:
        tf.set_transform("link3", "link3", np.eye(4))
    except ValueError:
        caught_self_loop = True
    assert caught_self_loop, "自环 link3 -> link3 必须被拦截！"

    # (b) 跨多层长环检测：试图把祖先 base 挂到后代 gripper 下面 (base -> ... -> gripper -> base)
    caught_deep_cycle = False
    try:
        tf.set_transform("gripper", "base", np.eye(4), is_static=True)
    except ValueError:
        caught_deep_cycle = True
    assert caught_deep_cycle, "深层循环依赖 gripper -> base 必须被拦截！"

    # (c) 静态外参防误覆盖检测
    caught_static_overwrite = False
    try:
        tf.set_transform("link6", "wrist_cam", np.eye(4), is_static=False)
    except ValueError:
        caught_static_overwrite = True
    assert caught_static_overwrite, "STATIC 外参边被动态覆盖必须抛出异常！"

    # (d) 独立未连通孤岛坐标系查询拦截
    tf.set_transform("island_a", "island_b", np.eye(4), is_static=True)
    caught_disconnected = False
    try:
        tf.lookup_transform("gripper", "island_b")
    except ValueError:
        caught_disconnected = True
    assert caught_disconnected, "互不连通的子树查询必须抛出异常！"
    print("  2) 异常防呆验证通过：自环、深层闭环、静态外参篡改、断连孤岛子树均被精准拦截")

    # 2.3 手眼闭环一致性验证（多路径环形连乘必须精确等于单位阵 I_4）
    T_base_gripper = tf.lookup_transform("base", "gripper")
    T_gripper_wristcam = tf.lookup_transform("gripper", "wrist_cam")
    T_wristcam_mug = tf.lookup_transform("wrist_cam", "mug")
    T_mug_tablecam = tf.lookup_transform("mug", "table_cam")
    T_tablecam_base = tf.lookup_transform("table_cam", "base")

    T_closed_loop = T_base_gripper @ T_gripper_wristcam @ T_wristcam_mug @ T_mug_tablecam @ T_tablecam_base
    loop_err = float(np.linalg.norm(T_closed_loop - np.eye(4), ord="fro"))
    assert np.allclose(T_closed_loop, np.eye(4), atol=1e-12), f"五节点手眼闭环残差过大: {loop_err}"

    # 验证 transform_point：水杯杯口中心 [0, 0, 0.05] 经 wrist_cam 中转到 base 与直接查 base->mug 完全一致
    rim_in_mug = np.array([0.0, 0.0, 0.05])
    rim_in_wristcam = tf.transform_point("wrist_cam", "mug", rim_in_mug)
    rim_in_base_via_wrist = tf.transform_point("base", "wrist_cam", rim_in_wristcam)
    rim_in_base_direct = tf.transform_point("base", "mug", rim_in_mug)
    assert np.allclose(rim_in_base_via_wrist, rim_in_base_direct, atol=1e-12)

    dist_home = float(np.linalg.norm(tf.lookup_transform("gripper", "mug")[:3, 3]))
    print(f"  3) 手眼五节点闭环一致性验证通过：||T_loop - I_4||_F = {loop_err:.2e}")
    print(f"     • Home 构型下腕部相机看水杯 ^wrist_cam t_mug = {np.round(T_wristcam_mug[:3, 3], 4)} m")
    print(f"     • Home 构型下夹爪距水杯中心距离              = {dist_home * 100:.2f} cm")

    # 2.4 动态关节更新模拟：机械臂向水杯方向伸展靠近，实时重查相对位姿
    fig = plt.figure(figsize=(15.0, 6.4))
    ax_home = fig.add_subplot(121, projection="3d")
    plot_workcell_state(ax_home, tf, "Step A: Home Configuration (q_home)")

    # 更新 6 个动态关节角至伸展构型 q_reach（静态外参和桌面水杯世界坐标保持不变！）
    T_w_mug_before = tf.lookup_transform("world", "mug")
    q_reach = np.radians([22.0, 32.0, 38.0, -10.0, 20.0, 15.0])
    update_6dof_arm_joints(tf, q_reach)
    T_w_mug_after = tf.lookup_transform("world", "mug")

    assert np.allclose(T_w_mug_before, T_w_mug_after, atol=1e-12), "机械臂运动不应影响桌面水杯的世界坐标！"
    T_wristcam_mug_reach = tf.lookup_transform("wrist_cam", "mug")
    dist_reach = float(np.linalg.norm(tf.lookup_transform("gripper", "mug")[:3, 3]))
    assert dist_reach < dist_home, "伸展构型下夹爪应更接近目标水杯！"

    print(
        f"  4) 动态关节更新验证通过 (q_home -> q_reach)："
        f"夹爪至水杯距离从 {dist_home * 100:.2f} cm 缩短至 {dist_reach * 100:.2f} cm，"
        f"腕部相机新观测 ^wrist_cam t_mug = {np.round(T_wristcam_mug_reach[:3, 3], 4)} m"
    )

    # ------------------------------------------------------------------------
    # ③ 无头可视化保存至 outputs/phase-1/
    # ------------------------------------------------------------------------
    print("\n【三、生成 3D 骨架与双相机视线可视化图像】")
    ax_reach = fig.add_subplot(122, projection="3d")
    plot_workcell_state(ax_reach, tf, "Step B: Dynamic Joint Update Reaching Toward Mug (q_reach)")

    fig.suptitle("Phase 1 - 06: Mini-TF2 TransformTree (6-DoF Skeleton & Dual-Camera Sightlines)", fontsize=13, fontweight="bold")
    save_fig(fig, 1, "06_tf_tree_robot_scene.png")

    # ------------------------------------------------------------------------
    # ④ 练习与思考题（含详细参考答案）
    # ------------------------------------------------------------------------
    print("\n【四、练习与思考题（见源码末尾详细解答）】")
    print("  思考题 1：为什么 TF2 强制要求拓扑结构必须是“树（每个子节点至多一个父节点）”，而不能是一般有向图？")
    print("  思考题 2：在机械臂高速运动时，腕部相机拍照推理耗时 50ms，若用“当前最新关节角”去算水杯世界坐标会发生什么？")
    print("  思考题 3：当夹爪成功闭合抓起水杯后，水杯在 TF 树中的父节点应该发生怎样的动态切换（Re-parenting）？")
    print("=" * 72)


# ============================================================================
# 练习与思考题参考答案
# ============================================================================
#
# 【思考题 1 参考答案】
#   如果允许一个节点同时拥有两个父节点（例如 {mug} 同时挂在 {table_cam} 和 {wrist_cam} 下面），
#   由于视觉检测与手眼标定不可避免存在毫米/毫弧度级传感器噪声，沿两条不同路径算出的 ^world T_mug
#   将出现不一致（树变成带环图，闭环积不再严格等于 I_4），导致下游规划器查询结果取决于遍历顺序！
#   因此 TF2 严格维持单父节点树结构；当确实需要融合多相机观测时，应由上游状态估计器（如 EKF / 因子图）
#   先融合出唯一最优位姿估计，再作为单条边发布到 TF 树中。
#
# 【思考题 2 参考答案】
#   如果相机在 t_capture 时刻曝光拍照，经过 50ms 模型推理在 t_now = t_capture + 0.05s 输出 ^wrist_cam T_mug，
#   而这 50ms 内机械臂以 1 rad/s 转动了约 2.9°（末端位移可达数厘米），直接用 t_now 的关节角合成会导致水杯定位出现
#   严重的“运动拖影偏差”！
#   ROS 2 TF2 的标准解法：为每条动态边维护一个带时间戳的环形缓冲区（Ring Buffer，默认缓存 10s），
#   调用 `lookup_transform("world", "wrist_cam", time=t_capture)`，对前后相邻两帧关节变换做平移 LERP + 旋转 SLERP
#   时间插值，精确还原曝光瞬间的相机位姿（将在本课程 Phase 4 动手实现）。
#
# 【思考题 3 参考答案】
#   抓取前，水杯静止在桌面上，由 `table_cam -> mug`（或 `world -> mug`）维护；
#   当夹爪闭合稳固抓住水杯并开始抬起时，若不更新拓扑或固定相对关系，一旦被手爪遮挡导致视觉丢失，水杯位姿就会冻结在半空。
#   工程中的标准做法（MoveIt PlanningScene `attachObject` / 场景图重挂载）：在夹爪闭合瞬间查询当时的相对位姿
#   `T_grip_mug = tf.lookup_transform("gripper", "mug")`，然后将 `mug` 重挂载到 `gripper` 名下（`gripper -> mug`），
#   此后水杯随机械臂关节运动自动同步更新世界位姿；放下松开夹爪后再 `detach` 回桌面/世界系下。
# ============================================================================


if __name__ == "__main__":
    main()
