"""
01 - URDF 与 MuJoCo MJCF 运动学树解析器 (Kinematic Tree Parser & Generic FK)
================================================================================

概念引入：
    在软件工程师眼中，一台串联/分支机器人（机械臂 + 夹爪 + 多相机）就是一棵有向树 (DOM / Scene Graph)：
    - 节点 (Node) = 刚体连杆 (Link / Body)
    - 有向边 (Edge) = 关节 (Joint)，存储「父连杆到子连杆的静态安装位姿 T_origin」与「单自由度运动轴 axis」

    工业界两大主流 XML 描述格式采用了截然不同的组织哲学：
    1. URDF (ROS 生态)：扁平罗列所有 <link> 与 <joint>，靠 parent/child 名字引用拼出树，姿态用 RPY 欧拉角；
    2. MJCF (MuJoCo 生态)：直接利用 XML 嵌套 <body> 层级表达树结构，姿态默认使用 wxyz 单位四元数。

    本脚本仅用 Python 标准库 `xml.etree.ElementTree` 从零实现兼容 URDF 与 MJCF 的统一运动学树引擎，
    完成拓扑打印、100% 机器精度对齐校验与多姿态三维骨架可视化。
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.transforms import (
    axis_angle_to_matrix,
    euler_to_matrix,
    is_rotation_matrix,
    make_se3,
    quat_to_matrix,
    vee,
)
from src.utils.viz_3d import draw_frame, save_fig, set_axes_equal

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：统一运动学树数据结构与通用正运动学引擎
# ============================================================================


@dataclass
class JointSpec:
    """连接父子连杆的有向边定义"""

    name: str
    joint_type: str  # 'revolute' | 'continuous' | 'prismatic' | 'fixed'
    parent: str
    child: str
    origin_se3: np.ndarray = field(default_factory=lambda: np.eye(4))
    axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    limits: tuple[float, float] | None = None

    @property
    def is_actuated(self) -> bool:
        return self.joint_type in ("revolute", "continuous", "prismatic")

    def motion_transform(self, q_val: float = 0.0) -> np.ndarray:
        """根据关节类型与标量关节值 q_val 计算局部运动变换 T_motion(q)"""
        if self.joint_type in ("revolute", "continuous"):
            return make_se3(axis_angle_to_matrix(self.axis, float(q_val)), np.zeros(3))
        if self.joint_type == "prismatic":
            unit_axis = self.axis / np.linalg.norm(self.axis)
            return make_se3(np.eye(3), unit_axis * float(q_val))
        if self.joint_type == "fixed":
            return np.eye(4)
        raise ValueError(f"Unsupported joint type: {self.joint_type}")


class KinematicTree:
    """轻量级通用机器人运动学树（同时支持从 URDF 与 MuJoCo MJCF 构建）"""

    def __init__(self, name: str, links: list[str], joints: list[JointSpec]):
        self.name = name
        self.links = list(links)
        self.joints = list(joints)
        self.children_map: dict[str, list[JointSpec]] = {lnk: [] for lnk in self.links}
        in_degree: dict[str, int] = {lnk: 0 for lnk in self.links}

        for j in self.joints:
            self.children_map[j.parent].append(j)
            in_degree[j.child] += 1

        roots = [lnk for lnk, deg in in_degree.items() if deg == 0]
        if len(roots) != 1:
            raise ValueError(f"Kinematic tree must have exactly 1 root, got: {roots}")
        self.root: str = roots[0]
        self.actuated_joints: list[JointSpec] = [j for j in self.joints if j.is_actuated]

    @property
    def dof(self) -> int:
        return len(self.actuated_joints)

    @property
    def joint_names(self) -> list[str]:
        return [j.name for j in self.actuated_joints]

    def forward_kinematics(self, q: dict[str, float] | np.ndarray | list[float] | None = None) -> dict[str, np.ndarray]:
        """
        沿运动学树做前向 DFS 遍历，计算所有连杆在根坐标系下的位姿 T_root_link ∈ SE(3)。
        支持传入关节字典 {joint_name: val} 或按 actuated_joints 顺序排列的向量。
        """
        if q is None:
            q_map: dict[str, float] = {}
        elif isinstance(q, dict):
            q_map = q
        else:
            q_arr = np.asarray(q, dtype=float)
            if len(q_arr) != self.dof:
                raise ValueError(f"Expected {self.dof} joint values, got {len(q_arr)}")
            q_map = {j.name: float(val) for j, val in zip(self.actuated_joints, q_arr)}

        poses: dict[str, np.ndarray] = {self.root: np.eye(4)}

        def _dfs(link_name: str) -> None:
            T_parent = poses[link_name]
            for joint in self.children_map[link_name]:
                q_val = q_map.get(joint.name, 0.0)
                poses[joint.child] = T_parent @ joint.origin_se3 @ joint.motion_transform(q_val)
                _dfs(joint.child)

        _dfs(self.root)
        return poses

    def format_ascii_tree(self) -> str:
        """生成人类可读的 ASCII 运动学拓扑树字符串"""
        lines = [f"Robot '{self.name}' (Links={len(self.links)}, Total Joints={len(self.joints)}, DoF={self.dof})"]
        dof_idx = {j.name: idx for idx, j in enumerate(self.actuated_joints)}

        def _render(link_name: str, prefix: str = "", is_last: bool = True, edge_info: str = "") -> None:
            connector = "└── " if is_last else "├── "
            if edge_info:
                lines.append(f"{prefix}{connector}[{link_name}]  <-- {edge_info}")
            else:
                lines.append(f"[{link_name}] (Root Frame)")

            children = self.children_map[link_name]
            next_prefix = prefix + ("    " if is_last else "│   ") if edge_info else ""
            for i, j in enumerate(children):
                tag = f"q[{dof_idx[j.name]}] {j.joint_type}" if j.is_actuated else "fixed"
                ax_str = np.array2string(j.axis, precision=2, suppress_small=True)
                info = f"{j.name} ({tag}, axis={ax_str})" if j.is_actuated else f"{j.name} (fixed)"
                _render(j.child, next_prefix, i == len(children) - 1, info)

        _render(self.root)
        return "\n".join(lines)


# ============================================================================
# 第二部分：URDF 与 MuJoCo MJCF 解析器从零实现
# ============================================================================


def _parse_vec(attr: str | None, default: tuple[float, ...]) -> np.ndarray:
    if not attr:
        return np.array(default, dtype=float)
    return np.array([float(x) for x in attr.strip().split()], dtype=float)


def parse_urdf(xml_source: str | Path) -> KinematicTree:
    """解析 URDF 文件或 XML 字符串为统一 KinematicTree"""
    root_el = ET.parse(xml_source).getroot() if isinstance(xml_source, Path) else ET.fromstring(xml_source)
    robot_name = root_el.attrib.get("name", "urdf_robot")

    links = [el.attrib["name"] for el in root_el.findall("link")]
    joints: list[JointSpec] = []

    for j_el in root_el.findall("joint"):
        j_name = j_el.attrib["name"]
        j_type = j_el.attrib["type"]
        parent = j_el.find("parent").attrib["link"]  # type: ignore[union-attr]
        child = j_el.find("child").attrib["link"]  # type: ignore[union-attr]

        orig_el = j_el.find("origin")
        xyz = _parse_vec(orig_el.attrib.get("xyz") if orig_el is not None else None, (0.0, 0.0, 0.0))
        rpy = _parse_vec(orig_el.attrib.get("rpy") if orig_el is not None else None, (0.0, 0.0, 0.0))
        T_origin = make_se3(euler_to_matrix(rpy), xyz)

        axis_el = j_el.find("axis")
        axis = _parse_vec(axis_el.attrib.get("axis" if axis_el is not None and "axis" in axis_el.attrib else "xyz") if axis_el is not None else None, (1.0, 0.0, 0.0))

        lim_el = j_el.find("limit")
        limits = None
        if lim_el is not None and "lower" in lim_el.attrib and "upper" in lim_el.attrib:
            limits = (float(lim_el.attrib["lower"]), float(lim_el.attrib["upper"]))

        joints.append(JointSpec(j_name, j_type, parent, child, T_origin, axis, limits))

    return KinematicTree(robot_name, links, joints)


def parse_mjcf(xml_source: str | Path) -> KinematicTree:
    """解析 MuJoCo MJCF 嵌套 <body> 层级为统一 KinematicTree（遵循 wxyz 四元数约定）"""
    root_el = ET.parse(xml_source).getroot() if isinstance(xml_source, Path) else ET.fromstring(xml_source)
    model_name = root_el.attrib.get("model", "mjcf_robot")
    worldbody = root_el.find("worldbody")
    if worldbody is None:
        raise ValueError("MJCF missing <worldbody> element")

    top_bodies = worldbody.findall("body")
    if len(top_bodies) != 1:
        raise ValueError("Expected single root <body> inside <worldbody> for robot parser")

    links: list[str] = []
    joints: list[JointSpec] = []
    mj_type_map = {"hinge": "revolute", "slide": "prismatic"}

    def _walk_body(body_el: ET.Element, parent_name: str | None) -> None:
        b_name = body_el.attrib["name"]
        links.append(b_name)

        if parent_name is not None:
            pos = _parse_vec(body_el.attrib.get("pos"), (0.0, 0.0, 0.0))
            if "quat" in body_el.attrib:
                quat_wxyz = _parse_vec(body_el.attrib["quat"], (1.0, 0.0, 0.0, 0.0))
                R_origin = quat_to_matrix(quat_wxyz)
            elif "euler" in body_el.attrib:
                R_origin = euler_to_matrix(_parse_vec(body_el.attrib["euler"], (0.0, 0.0, 0.0)))
            else:
                R_origin = np.eye(3)
            T_origin = make_se3(R_origin, pos)

            j_els = body_el.findall("joint")
            if not j_els:
                joints.append(JointSpec(f"{b_name}_fixed", "fixed", parent_name, b_name, T_origin))
            else:
                j_el = j_els[0]
                j_name = j_el.attrib.get("name", f"{b_name}_joint")
                j_type = mj_type_map[j_el.attrib.get("type", "hinge")]
                axis = _parse_vec(j_el.attrib.get("axis"), (0.0, 0.0, 1.0))
                limits = None
                if "range" in j_el.attrib:
                    r = _parse_vec(j_el.attrib["range"], (0.0, 0.0))
                    limits = (float(r[0]), float(r[1]))
                joints.append(JointSpec(j_name, j_type, parent_name, b_name, T_origin, axis, limits))

        for child_body in body_el.findall("body"):
            _walk_body(child_body, b_name)

    _walk_body(top_bodies[0], None)
    return KinematicTree(model_name, links, joints)


# ============================================================================
# 第三部分：可视化辅助函数
# ============================================================================


def draw_robot_tree(ax, tree: KinematicTree, poses: dict[str, np.ndarray], color: str = "#2c3e50") -> None:
    """在 3D 坐标轴上绘制运动学树连杆骨架、关节球与关键局部坐标系"""
    for joint in tree.joints:
        p0 = poses[joint.parent][:3, 3]
        p1 = poses[joint.child][:3, 3]
        lw = 3.2 if "finger" not in joint.child and "cam" not in joint.child else 2.0
        col = "#e67e22" if "finger" in joint.child else ("#8e44ad" if "cam" in joint.child else color)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=col, lw=lw, solid_capstyle="round")

    arm_chain = ["base_link", "shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link"]
    pts = np.array([poses[name][:3, 3] for name in arm_chain])
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color="#2980b9", s=38, zorder=5)

    draw_frame(ax, poses["base_link"], label="base", length=0.11, lw=2.0)
    draw_frame(ax, poses["ee_flange"], label="ee", length=0.09, lw=2.0)
    draw_frame(ax, poses["wrist_cam_link"], label="cam", length=0.06, lw=1.5)


# ============================================================================
# 主流程：解析打印 → 数值对齐校验 → 多姿态 3D 可视化 → 练习题
# ============================================================================


def main() -> None:
    print("=" * 74)
    print("Phase 2 - 01: URDF & MuJoCo MJCF 运动学树解析器与通用正运动学")
    print("=" * 74)

    here = Path(__file__).resolve().parent
    urdf_tree = parse_urdf(here / "mini_ur5e.urdf")
    mjcf_tree = parse_mjcf(here / "mini_ur5e.xml")

    print("\n[1] 解析得到的运动学拓扑树 (URDF):")
    print(urdf_tree.format_ascii_tree())

    # 严格拓扑与数值一致性断言校验
    assert urdf_tree.root == mjcf_tree.root == "base_link"
    assert set(urdf_tree.links) == set(mjcf_tree.links)
    assert urdf_tree.joint_names == mjcf_tree.joint_names
    assert urdf_tree.dof == 8, f"Expected 8 DoF (6 arm + 2 fingers), got {urdf_tree.dof}"

    rng = np.random.default_rng(42)
    max_pos_diff = 0.0
    max_rot_diff = 0.0
    for _ in range(50):
        q_arm = rng.uniform(-np.pi, np.pi, size=6)
        q_grip = rng.uniform(0.0, 0.04, size=2)
        q_rand = np.concatenate([q_arm, q_grip])

        poses_u = urdf_tree.forward_kinematics(q_rand)
        poses_m = mjcf_tree.forward_kinematics(q_rand)
        for lnk in urdf_tree.links:
            Tu, Tm = poses_u[lnk], poses_m[lnk]
            assert is_rotation_matrix(Tu[:3, :3])
            dR = Tu[:3, :3].T @ Tm[:3, :3]
            rot_err = float(np.arctan2(0.5 * np.linalg.norm(vee(dR - dR.T)), 0.5 * (np.trace(dR) - 1.0)))
            max_pos_diff = max(max_pos_diff, float(np.linalg.norm(Tu[:3, 3] - Tm[:3, 3])))
            max_rot_diff = max(max_rot_diff, rot_err)

    assert max_pos_diff < 1e-12 and max_rot_diff < 1e-12
    print("\n[2] URDF vs MJCF 50 组随机 8-DoF 构型交叉验证:")
    print(f"  ✓ 最大全连杆位置偏差: {max_pos_diff:.3e} m (< 1e-12)")
    print(f"  ✓ 最大全连杆姿态偏差: {max_rot_diff:.3e} rad (< 1e-12)")

    # 多组典型构型 3D 可视化
    configs = [
        ("Zero Configuration (q = 0)", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.035, 0.035]),
        ("Home / Ready Pose", [0.0, -np.pi / 2, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0, 0.03, 0.03]),
        ("High Reach Pose", [np.pi / 4, -1.9, 0.7, -0.4, -np.pi / 2, 0.5, 0.04, 0.04]),
        ("Table Top Grasp Pose", [-np.pi / 3, -0.85, 1.55, 0.87, np.pi / 2, -0.3, 0.005, 0.005]),
    ]

    fig = plt.figure(figsize=(13, 11))
    all_pts = np.array([[-0.75, -0.75, -0.1], [0.75, 0.75, 0.95]])
    for idx, (title, q_cfg) in enumerate(configs, start=1):
        ax = fig.add_subplot(2, 2, idx, projection="3d")
        poses = urdf_tree.forward_kinematics(q_cfg)
        draw_robot_tree(ax, urdf_tree, poses)
        ee_p = poses["ee_flange"][:3, 3]
        ax.set_title(f"{title}\nEE = [{ee_p[0]:.2f}, {ee_p[1]:.2f}, {ee_p[2]:.2f}] m", fontsize=10)
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.view_init(elev=24, azim=38)
        set_axes_equal(ax, all_pts, margin=0.05)

    fig.suptitle("URDF / MJCF Kinematic Tree Forward Kinematics (6-DoF Arm + Gripper + Wrist Cam)", fontsize=13)
    fig.tight_layout()
    print("\n[3] 生成多构型 3D 骨架图:")
    save_fig(fig, phase=2, filename="01_urdf_mjcf_skeletons.png")

    print("\n" + "=" * 74)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 74)
    print("Q1: 为什么二指平行夹爪的左右两个手指通常共享同一个控制信号（1 个独立动作维度），但在 URDF 中却声明了 2 个 prismatic 关节？")
    print("A1: 物理上两个滑块通过齿轮齿条同步反向联动。URDF 用 `<mimic joint='left_finger_joint' multiplier='1'/>`")
    print("    标记从动关节，MJCF 则通过 `<equality><joint .../>` 或 `<tendon>` 耦合，使控制动作空间仍保持 1-DoF。")
    print("\nQ2: 如果机械臂需要安装在一个移动底盘 (AGV) 上，运动学树该如何扩展？")
    print("A2: 只需新增虚拟世界根节点 `odom/world`，通过平面 3-DoF 关节（X 平移 + Y 平移 + Yaw 旋转）或 6-DoF")
    print("    `floating` 关节连接到 `agv_base_link`，再以 `fixed` 关节挂载机械臂 `base_link`，DFS 求值代码无需改动一行！")
    print("\nQ3: 为什么 URDF 无法直接描述四连杆并联机械腿（如宇树四足/人形膝关节连杆），而 MJCF 可以？")
    print("A3: URDF 强制每个连杆最多只有一个父关节（纯有向树，入度 <= 1），遇到闭环会产生循环依赖报错；")
    print("    MJCF 先按生成树切开闭环建 `<body>` 树，再用 `<equality><connect>` 在仿真求解器层面施加闭环约束。")


if __name__ == "__main__":
    main()
