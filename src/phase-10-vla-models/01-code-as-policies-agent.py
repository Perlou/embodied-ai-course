"""
01 - 第一代具身规划基线：SayCan 可供性乘积决策与 Code as Policies AST 安全沙箱执行
====================================================================================================

概念引入（在烧显卡训端到端 VLA 之前，哪些桌面任务仅靠“现成大模型 + 安全沙箱代码生成”就能零样本通关？）：
    第一代具身大模型开创了两条极具工程实用价值的零训练冷启动路线：
      1. **SayCan (Ahn et al., 2022) 语义×物理可供性乘积决策**：
         大语言模型懂常识 (`p_LLM("拿海绵擦水") = 0.92`)，但看不见当前桌上根本没有海绵或距离超出了机械臂臂展！
         将语言先验概率乘上底层视觉/几何价值函数 `Score(s) = p_LLM(s | l) * V_affordance(s | o_t)`，杜绝“纸上谈兵”幻觉！
      2. **Code as Policies (Liang et al., ICRA 2023) 代码即策略 + AST 语法树安全沙箱**：
         让 VLM 将复杂空间逻辑指令（如*“把所有红色积木按从左到右顺序依次叠到最靠近中心的蓝色托盘上”*）
         直接编译为调用受限感知与控制 API 的 Python 脚本；
         ⚠️ **真机安全铁律**：严禁裸调 `exec(llm_code)`！必须先过 `ast.parse` 白名单静态审计（封杀 `import / open / eval / __` 属性逃逸），
         仅注入受限几何与原语命名空间！
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：SayCan 语义概率 × 物理几何可供性 (Affordance) 联合打分器
# ============================================================================


@dataclass
class SceneObject:
    name: str
    color: str
    category: str
    pos_xyz: np.ndarray  # 基座 FLU 坐标系 [x, y, z] (m)


def compute_reach_affordance(obj_pos: np.ndarray, max_reach: float = 0.68) -> float:
    """基于机械臂球形工作空间半径与碰撞裕度计算物理可执行度 V_affordance ∈ [0, 1]"""
    dist = float(np.linalg.norm(obj_pos[:2]))
    if dist > max_reach:
        return 0.02  # 超出物理最大臂展，绝对够不着！
    margin = (max_reach - dist) / max_reach
    return float(np.clip(0.55 + 0.45 * margin, 0.0, 1.0))


def run_saycan_grounding_demo() -> dict[str, list[float] | list[str]]:
    # 场景：水洒在了桌上！候选清洁工具：
    # 1) 海绵 (sponge)：语义最完美 (p_LLM=0.88)，但远在 1.15m 外的隔壁桌（机械臂够不着！V_aff=0.02）
    # 2) 纸巾卷 (paper_towel)：语义次优 (p_LLM=0.72)，且就在手边 0.38m 处！（V_aff=0.88）
    # 3) 金属扳手 (wrench)：在手边 0.30m (V_aff=0.92)，但不能吸水 (p_LLM=0.03)
    candidates = ["pick(sponge)", "pick(paper_towel)", "pick(metal_wrench)"]
    p_llm = [0.88, 0.72, 0.03]
    positions = [np.array([1.05, 0.45, 0.05]), np.array([0.35, 0.15, 0.05]), np.array([0.28, -0.10, 0.03])]
    v_aff = [compute_reach_affordance(p) for p in positions]
    saycan_score = [l * a for l, a in zip(p_llm, v_aff)]
    return {"skills": candidates, "p_llm": p_llm, "v_aff": v_aff, "saycan": saycan_score}


# ============================================================================
# 第二部分：Code as Policies 受限 AST 安全审计沙箱与桌面堆叠任务闭环执行
# ============================================================================


class UnsafePolicyCodeError(RuntimeError):
    """当 LLM 生成的代码试图越权导入系统模块、读写文件或反射私有属性时立即拦截！"""


class ASTPolicySandbox:
    """工业级 Code-as-Policies 静态语法树白名单校验器"""

    FORBIDDEN_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.Try, ast.With, ast.AsyncFunctionDef)
    FORBIDDEN_CALLS = {"eval", "exec", "open", "compile", "__import__", "getattr", "setattr", "globals", "locals"}

    @classmethod
    def validate_ast(cls, source_code: str) -> ast.AST:
        tree = ast.parse(source_code, mode="exec")
        for node in ast.walk(tree):
            if isinstance(node, cls.FORBIDDEN_NODES):
                raise UnsafePolicyCodeError(f"Blocked forbidden AST syntax node: {type(node).__name__}")
            if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
                raise UnsafePolicyCodeError(f"Blocked dunder attribute escape attempt: .{node.attr}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in cls.FORBIDDEN_CALLS:
                    raise UnsafePolicyCodeError(f"Blocked dangerous builtin call: {node.func.id}()")
        return tree


class TabletopPrimitivesRuntime:
    """向沙箱暴露的受限感知与几何控制原语 API（记录完整三维末端轨迹与物体状态更新）"""

    def __init__(self, objects: list[SceneObject]) -> None:
        self.objects = [SceneObject(o.name, o.color, o.category, o.pos_xyz.copy()) for o in objects]
        self.ee_pos = np.array([0.25, 0.0, 0.26], dtype=np.float64)
        self.holding: SceneObject | None = None
        self.ee_traj: list[np.ndarray] = [self.ee_pos.copy()]
        self.action_log: list[str] = []

    def detect_objects(self, color: str | None = None, category: str | None = None) -> list[SceneObject]:
        res = []
        for o in self.objects:
            if (color is None or o.color == color) and (category is None or o.category == category):
                res.append(o)
        return res

    def _interp_move(self, target_xyz: np.ndarray, steps: int = 12) -> None:
        for alpha in np.linspace(0.0, 1.0, steps)[1:]:
            p = (1.0 - alpha) * self.ee_pos + alpha * target_xyz
            self.ee_traj.append(p.copy())
            if self.holding is not None:
                self.holding.pos_xyz = p.copy()
        self.ee_pos = target_xyz.copy()

    def pick_object(self, obj: SceneObject, clearance_z: float = 0.18) -> None:
        above = np.array([obj.pos_xyz[0], obj.pos_xyz[1], clearance_z])
        self._interp_move(above, steps=10)
        self._interp_move(obj.pos_xyz + np.array([0.0, 0.0, 0.01]), steps=8)
        self.holding = obj
        self.action_log.append(f"PICK({obj.name})")
        self._interp_move(above, steps=8)

    def place_at(self, target_xyz: np.ndarray, clearance_z: float = 0.20) -> None:
        above = np.array([target_xyz[0], target_xyz[1], clearance_z])
        self._interp_move(above, steps=12)
        self._interp_move(target_xyz, steps=8)
        if self.holding is not None:
            self.holding.pos_xyz = target_xyz.copy()
            self.action_log.append(f"PLACE({self.holding.name} -> {np.round(target_xyz, 3)})")
            self.holding = None
        self._interp_move(above, steps=8)

    def execute_policy_code(self, code_str: str) -> None:
        compiled = compile(ASTPolicySandbox.validate_ast(code_str), "<vlm_policy>", "exec")
        safe_builtins = {
            "len": len,
            "range": range,
            "enumerate": enumerate,
            "sorted": sorted,
            "min": min,
            "max": max,
            "abs": abs,
            "float": float,
        }
        sandbox_globals = {
            "__builtins__": safe_builtins,
            "np": np,
            "detect_objects": self.detect_objects,
            "pick_object": self.pick_object,
            "place_at": self.place_at,
        }
        exec(compiled, sandbox_globals, {})


# 模拟 VLM 针对复杂空间关系指令生成的结构化策略代码：
# 指令："将桌上所有红色积木按从左到右顺序 (+Y 到 -Y，FLU 坐标系) 依次向上叠放在最靠近原点的蓝色托盘中心！"
VLM_GENERATED_POLICY = """
red_blocks = sorted(detect_objects(color="red", category="block"), key=lambda b: b.pos_xyz[1], reverse=True)
blue_trays = sorted(detect_objects(color="blue", category="tray"), key=lambda t: float(np.linalg.norm(t.pos_xyz[:2])))
target_tray = blue_trays[0]

for level_idx, blk in enumerate(red_blocks):
    stack_pos = target_tray.pos_xyz + np.array([0.0, 0.0, 0.025 + 0.04 * level_idx])
    pick_object(blk, clearance_z=0.22)
    place_at(stack_pos, clearance_z=0.24)
"""

MALICIOUS_HALLUCINATED_CODE = """
import os
os.system("rm -rf /tmp/robot_calib")
"""


def main() -> None:
    print("=" * 78)
    print("Phase 10 - 01: SayCan 物理可供性决策与 Code as Policies AST 安全沙箱执行")
    print("=" * 78)

    # 1. 验证 SayCan 拦截“远在天边的海绵”幻觉，正确选择手边够得着的纸巾卷！
    sc = run_saycan_grounding_demo()
    llm_only_choice = sc["skills"][int(np.argmax(sc["p_llm"]))]
    saycan_choice = sc["skills"][int(np.argmax(sc["saycan"]))]
    assert llm_only_choice == "pick(sponge)" and saycan_choice == "pick(paper_towel)"

    print("\n[1] SayCan (`p_LLM × V_affordance`) 桌面擦水工具决策对比:")
    for sk, pl, va, tot in zip(sc["skills"], sc["p_llm"], sc["v_aff"], sc["saycan"]):
        print(f"  • {str(sk):<20} : p_LLM = {float(pl):.2f} | V_affordance = {float(va):.2f}  =>  联合得分 = **{float(tot):.3f}**")
    print(f"  ✓ 纯 LLM 盲选 `{llm_only_choice}` (1.15m 外够不着抓空！)  ->  SayCan 具身落地选 `{saycan_choice}`！")

    # 2. 验证 AST 安全沙箱 100% 拦截恶意系统调用与属性逃逸！
    blocked_import = False
    blocked_dunder = False
    try:
        ASTPolicySandbox.validate_ast(MALICIOUS_HALLUCINATED_CODE)
    except UnsafePolicyCodeError:
        blocked_import = True

    try:
        ASTPolicySandbox.validate_ast("x = ().__class__.__bases__[0]")
    except UnsafePolicyCodeError:
        blocked_dunder = True
    assert blocked_import and blocked_dunder

    # 3. 执行结构化排序堆叠任务并校验从左到右 (+Y -> -Y) 堆叠顺序与三维码垛高度！
    scene = [
        SceneObject("red_blk_right", "red", "block", np.array([0.42, -0.18, 0.02])),
        SceneObject("red_blk_left", "red", "block", np.array([0.36, 0.22, 0.02])),
        SceneObject("red_blk_mid", "red", "block", np.array([0.46, 0.04, 0.02])),
        SceneObject("blue_tray_near", "blue", "tray", np.array([0.32, -0.02, 0.01])),
        SceneObject("blue_tray_far", "blue", "tray", np.array([0.58, 0.25, 0.01])),
    ]
    init_positions = {o.name: o.pos_xyz.copy() for o in scene}
    rt = TabletopPrimitivesRuntime(scene)
    rt.execute_policy_code(VLM_GENERATED_POLICY)

    # 校验执行日志：必须严格按从左 (+0.22) -> 中 (+0.04) -> 右 (-0.18) 依次抓放至近处托盘 `blue_tray_near`！
    assert rt.action_log[0] == "PICK(red_blk_left)"
    assert rt.action_log[2] == "PICK(red_blk_mid)"
    assert rt.action_log[4] == "PICK(red_blk_right)"
    final_map = {o.name: o.pos_xyz for o in rt.objects}
    assert np.allclose(final_map["red_blk_left"], [0.32, -0.02, 0.035], atol=1e-6)
    assert np.allclose(final_map["red_blk_mid"], [0.32, -0.02, 0.075], atol=1e-6)
    assert np.allclose(final_map["red_blk_right"], [0.32, -0.02, 0.115], atol=1e-6)

    print("\n[2] Code as Policies AST 安全审计与空间推理码垛验证:")
    print("  ✓ AST 白名单审计 : 成功拦截 `import os` 与 `__class__` 沙箱逃逸代码！")
    print(f"  ✓ 空间排序执行流 : {' -> '.join(rt.action_log[:5])} ...")
    print("  ✓ 三层积木精准叠放至近端蓝盘 (0.32, -0.02)，Z 轴高度依次为 3.5cm / 7.5cm / 11.5cm！")

    # 三合一可视化
    fig = plt.figure(figsize=(15.8, 4.9))

    ax1 = fig.add_subplot(1, 3, 1)
    x_i = np.arange(3)
    ax1.bar(x_i - 0.22, sc["p_llm"], width=0.22, color="#3498db", label="LLM Semantic Prior")
    ax1.bar(x_i, sc["v_aff"], width=0.22, color="#f39c12", label="Physical Affordance V(s)")
    ax1.bar(x_i + 0.22, sc["saycan"], width=0.22, color="#27ae60", label="SayCan Product Score")
    ax1.set_xticks(x_i, ["Sponge\n(1.15m Out-of-Reach)", "Paper Towel\n(0.38m Reachable!)", "Wrench\n(Wrong Tool)"], fontsize=8.3)
    ax1.set_title("SayCan: Semantic Prior x Physical Affordance", fontsize=10.2)
    ax1.set_ylabel("Score [0, 1]")
    ax1.grid(True, axis="y", ls="--", alpha=0.35)
    ax1.legend(fontsize=8.0)

    ax2 = fig.add_subplot(1, 3, 2)
    ee_arr = np.array(rt.ee_traj)
    ax2.plot(ee_arr[:, 0], ee_arr[:, 1], "-", color="#2c3e50", lw=1.6, alpha=0.8, label="Executed EEF XY Path")
    for name, pos in init_positions.items():
        if "red" in name:
            ax2.scatter([pos[0]], [pos[1]], marker="s", s=130, color="#e74c3c", edgecolors="black", zorder=5)
            ax2.annotate(name.replace("red_blk_", "Red-"), (pos[0], pos[1]), xytext=(5, 5), textcoords="offset points", fontsize=8.5)
        else:
            ax2.scatter([pos[0]], [pos[1]], marker="o", s=240, color="#3498db", alpha=0.55, edgecolors="black", zorder=4)
            ax2.annotate(name.replace("blue_", ""), (pos[0], pos[1]), xytext=(5, -12), textcoords="offset points", fontsize=8.5)
    ax2.set_title("Code as Policies Top-Down Execution (FLU +Y=Left)", fontsize=10.0)
    ax2.set_xlabel("Robot X Forward (m)")
    ax2.set_ylabel("Robot Y Left (m)")
    ax2.set_aspect("equal")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.0)

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    ax3.plot(ee_arr[:, 0], ee_arr[:, 1], ee_arr[:, 2], "-", color="#2980b9", lw=2.0, label="3D Pick-and-Stack Trajectory")
    for idx_b, bname in enumerate(["red_blk_left", "red_blk_mid", "red_blk_right"]):
        fp = final_map[bname]
        ax3.scatter([fp[0]], [fp[1]], [fp[2]], marker="s", s=120, color="#e74c3c", edgecolors="black", label="Stacked Red Tower" if idx_b == 0 else None)
    ax3.set_title("3D Multi-Stage Stacking Tower", fontsize=10.2)
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Y (m)")
    ax3.set_zlabel("Z (m)")
    ax3.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout()
    print("\n[3] 保存 SayCan 与 Code as Policies 沙箱执行三联图:")
    save_fig(fig, phase=10, filename="01_saycan_code_as_policies.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么 Code as Policies 对“把所有红积木按从左到右叠起来”极其擅长，却对“把T恤衫叠整齐”束手无策？")
    print("A1: 积木码垛的状态空间可被 3D 边界框 `[x, y, z]` 完备参数化，动作可拆解为离散几何原语；")
    print("    而柔性布料拥有无穷维形变自由度，人类根本写不出 `fold_wrinkled_sleeve_without_slipping()` 这种解析 API（所谓“API 语义窄门”）！")
    print("\nQ2: 在 FLU（前左上）机器人基座坐标系下，“从左到右”排序为什么对应 `key=lambda b: b.pos_xyz[1], reverse=True`？")
    print("A2: 因为右手系 FLU 中 `+X` 朝正前方、`+Y` 朝正左方！因此最左边的物体 `y` 坐标最大，必须从大到小降序排列！这也是")
    print("    给 VLM 写 System Prompt 时必须显式声明坐标系朝向的原因！")


if __name__ == "__main__":
    main()
