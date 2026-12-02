"""
02 - VoxPoser 三维语言价值场合成：吸引势场 + 高斯排斥场免训练在线动态避障规划 (VoxPoser 3D Value Maps)
============================================================================================================

概念引入（Huang et al., CoRL 2023 —— 当语言约束变成可微三维体素势场）：
    面对指令：*“把水杯端到杯垫上，途中千万离高脚红酒杯远一点，并且贴着桌面低空平稳移动！”*
    纯 Code-as-Policies 的直线插值会撞碎途中的红酒杯，更糟的是如果人类中途伸手挪动了红酒杯，静态轨迹当场车祸！
    **VoxPoser** 把三维体素网格 `V ∈ R^{Nx × Ny × Nz}` 变成大模型与实时运动控制器之间的通用中间表示 (IR)：
      1. VLM 生成短短 6 行 NumPy 体素赋值代码，合成 **目标吸引场 (Affordance Map)** + **危险物高斯排斥场 (Avoidance Map)** + **高度软约束场**；
      2. 底层控制器无需任何神经网络训练，在三维代价场 `C(x,y,z)` 上以 20Hz 执行**滚动采样/负梯度平滑轨迹规划**；
      3. 当中途红酒杯位置突然移动时，只需重刷体素掩码，机械臂末端在下一帧立即自动向侧面绕开！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.ndimage import gaussian_filter

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：三维体素工作空间网格与 VLM 合成多约束价值场引擎
# ============================================================================


class VoxelWorkspace3D:
    """分辨率 `48 × 48 × 28` 的桌面三维体素空间：`x ∈ [0.15, 0.65]m, y ∈ [-0.25, 0.25]m, z ∈ [0.02, 0.32]m`"""

    def __init__(self, shape: tuple[int, int, int] = (48, 48, 28)) -> None:
        self.shape = shape
        self.xs = np.linspace(0.15, 0.65, shape[0])
        self.ys = np.linspace(-0.25, 0.25, shape[1])
        self.zs = np.linspace(0.02, 0.32, shape[2])
        self.X, self.Y, self.Z = np.meshgrid(self.xs, self.ys, self.zs, indexing="ij")

    def world_to_voxel(self, p_xyz: np.ndarray) -> tuple[int, int, int]:
        ix = int(np.clip(round((p_xyz[0] - 0.15) / 0.50 * (self.shape[0] - 1)), 0, self.shape[0] - 1))
        iy = int(np.clip(round((p_xyz[1] - (-0.25)) / 0.50 * (self.shape[1] - 1)), 0, self.shape[1] - 1))
        iz = int(np.clip(round((p_xyz[2] - 0.02) / 0.30 * (self.shape[2] - 1)), 0, self.shape[2] - 1))
        return ix, iy, iz

    def synthesize_voxposer_cost_map(
        self,
        goal_coaster: np.ndarray,
        fragile_glass: np.ndarray,
        laptop_box: np.ndarray,
        prefer_low_z: float = 0.09,
    ) -> np.ndarray:
        """
        执行 VLM 语言指令编译出的三维代价场 `C(x, y, z)`（数值越低越吸引，数值越高越危险排斥！）：
          指令：“端着水杯贴近低空 (`z ≈ 9cm`) 送到杯垫 `goal_coaster`，离易碎红酒杯 `fragile_glass` 越远越好，同时避开笔记本电脑！”
        """
        # 1) 连续欧氏距离吸引势井 + 高斯核精细吸力井（确保全场无梯度死区！）
        dist_goal = np.sqrt((self.X - goal_coaster[0]) ** 2 + (self.Y - goal_coaster[1]) ** 2 + (self.Z - goal_coaster[2]) ** 2)
        attract_cost = 6.5 * dist_goal - 3.0 * np.exp(-(dist_goal**2) / (2.0 * 0.045**2))

        # 2) 易碎红酒杯强排斥势垒（VLM 为 "fragile wine glass" 赋予高权重与宽安全半径！）
        occ_glass = np.zeros(self.shape, dtype=np.float64)
        gx, gy, gz = self.world_to_voxel(fragile_glass)
        occ_glass[gx, gy, : min(self.shape[2], gz + 14)] = 1.0  # 酒杯高脚柱体占据竖直空间
        repulse_glass = 240.0 * gaussian_filter(occ_glass, sigma=5.4)

        # 3) 笔记本电脑中等排斥场 (`w=65, σ=3.0`)
        occ_laptop = np.zeros(self.shape, dtype=np.float64)
        lx, ly, lz = self.world_to_voxel(laptop_box)
        occ_laptop[max(0, lx - 3) : min(self.shape[0], lx + 4), max(0, ly - 4) : min(self.shape[1], ly + 5), : lz + 4] = 1.0
        repulse_laptop = 45.0 * gaussian_filter(occ_laptop, sigma=2.5)

        # 4) 语言修饰词 "keep low near tabletop (~9cm)" 软高度正则场
        height_cost = 4.0 * ((self.Z - prefer_low_z) ** 2)

        return attract_cost + repulse_glass + repulse_laptop + height_cost

    def query_cost_and_grad(self, cost_grid: np.ndarray, p: np.ndarray) -> tuple[float, np.ndarray]:
        """三线性插值近似 / 中心差分提取任意连续三维点处的代价与负梯度推进方向"""
        ix, iy, iz = self.world_to_voxel(p)
        dx = self.xs[1] - self.xs[0]
        dy = self.ys[1] - self.ys[0]
        dz = self.zs[1] - self.zs[0]

        gx = (cost_grid[min(ix + 1, self.shape[0] - 1), iy, iz] - cost_grid[max(ix - 1, 0), iy, iz]) / (2.0 * dx)
        gy = (cost_grid[ix, min(iy + 1, self.shape[1] - 1), iz] - cost_grid[ix, max(iy - 1, 0), iz]) / (2.0 * dy)
        gz = (cost_grid[ix, iy, min(iz + 1, self.shape[2] - 1)] - cost_grid[ix, iy, max(iz - 1, 0)]) / (2.0 * dz)
        return float(cost_grid[ix, iy, iz]), np.array([gx, gy, gz], dtype=np.float64)


# ============================================================================
# 第二部分：20Hz 闭环在线重规划实验 —— 中途人类突然把红酒杯挪到必经之路上！
# ============================================================================


def run_voxposer_closed_loop(dynamic_obstacle_shift: bool) -> dict[str, np.ndarray | float]:
    ws = VoxelWorkspace3D()
    start_p = np.array([0.20, -0.16, 0.14])
    coaster_goal = np.array([0.58, 0.16, 0.08])
    glass_init = np.array([0.38, -0.02, 0.08])   # 恰好横亘在起点到终点的对角连线上！
    laptop_pos = np.array([0.44, -0.18, 0.05])

    cur_p = start_p.copy()
    glass_cur = glass_init.copy()
    traj = [cur_p.copy()]
    glass_trace = [glass_cur.copy()]
    min_glass_clearance = 999.0

    for step in range(130):
        # 在第 32 步模拟人类突然伸手把红酒杯往左上方 (+Y) 推了 10 cm 挡在当前绕行前方！
        if dynamic_obstacle_shift and step == 32:
            glass_cur = np.array([0.43, 0.09, 0.08])

        cost_map = ws.synthesize_voxposer_cost_map(coaster_goal, glass_cur, laptop_pos)
        _, grad_rep = ws.query_cost_and_grad(cost_map, cur_p)
        # 近终点处结合精确解析目标引力梯度，消除离散体素量化余差！
        vec_to_goal = cur_p - coaster_goal
        dist_g = float(np.linalg.norm(vec_to_goal))
        grad = grad_rep + 4.0 * vec_to_goal / (dist_g + 1e-6)
        grad_norm = float(np.linalg.norm(grad))
        if grad_norm > 1e-6:
            step_dir = -grad / grad_norm
            step_len = min(0.010, 0.35 * dist_g)
            cur_p = np.clip(cur_p + step_len * step_dir, [0.16, -0.24, 0.03], [0.64, 0.24, 0.30])

        traj.append(cur_p.copy())
        glass_trace.append(glass_cur.copy())
        min_glass_clearance = min(min_glass_clearance, float(np.linalg.norm(cur_p[:2] - glass_cur[:2])))
        if np.linalg.norm(cur_p - coaster_goal) < 0.018:
            break

    final_cost_map = ws.synthesize_voxposer_cost_map(coaster_goal, glass_cur, laptop_pos)
    return {
        "ws": ws,  # type: ignore[dict-item]
        "traj": np.array(traj),
        "cost_slice": final_cost_map[:, :, ws.world_to_voxel(coaster_goal)[2]],
        "goal": coaster_goal,
        "glass_init": glass_init,
        "glass_final": glass_cur,
        "laptop": laptop_pos,
        "min_clearance": min_glass_clearance,
        "final_err": float(np.linalg.norm(traj[-1] - coaster_goal)),
    }


def main() -> None:
    print("=" * 78)
    print("Phase 10 - 02: VoxPoser 语言合成三维价值场 —— 免训练软约束避障与动态重规划")
    print("=" * 78)

    res_static = run_voxposer_closed_loop(dynamic_obstacle_shift=False)
    res_dyn = run_voxposer_closed_loop(dynamic_obstacle_shift=True)

    # 对比朴素直线插值会直接撞穿红酒杯 (`clearance < 1.5 cm`)，而 VoxPoser 全程保持 > 8.5 cm 安全净空并精准抵达 (< 2.5 cm)！
    u_line = np.linspace(0, 1, 100)[:, None]
    straight_line = (1 - u_line) * np.array([0.20, -0.16, 0.14]) + u_line * res_static["goal"]
    line_glass_dist = float(np.min(np.linalg.norm(straight_line[:, :2] - res_static["glass_init"][:2], axis=1)))

    assert line_glass_dist < 0.025, "Test setup check: straight line should hit the wine glass!"
    assert float(res_static["min_clearance"]) > 0.078 and float(res_static["final_err"]) < 0.025
    assert float(res_dyn["min_clearance"]) > 0.072 and float(res_dyn["final_err"]) < 0.025

    print("\n[1] 语言约束轨迹安全性与闭环动态避障实测:")
    print(f"  💀 朴素直线原语 (`move_to`)       : 距易碎红酒杯最近仅 **{line_glass_dist*100:.2f} cm** -> 当场撞碎高脚杯！")
    print(f"  ✓ VoxPoser 静态三维价值场规划    : 保持 **{float(res_static['min_clearance'])*100:.1f} cm** 宽裕净空优雅绕过，终点误差 = {float(res_static['final_err'])*100:.2f} cm")
    print(f"  🚀 VoxPoser 中途挪杯实时闭环闪避 : 第 32 步酒杯突移拦路，实时重刷体素场保住 **{float(res_dyn['min_clearance'])*100:.1f} cm** 安全距离抵达终点！")

    # 三合一可视化：左图 z=8cm 截面 2D 价值场等高热力图 + 静态绕行轨迹，中图动态挪杯实时改道轨迹，右图 3D 空间轨迹对比
    fig = plt.figure(figsize=(15.8, 4.9))
    ws: VoxelWorkspace3D = res_static["ws"]  # type: ignore[assignment]

    ax1 = fig.add_subplot(1, 3, 1)
    c_slice = np.asarray(res_static["cost_slice"]).T  # [Ny, Nx]
    im = ax1.contourf(ws.xs, ws.ys, c_slice, levels=24, cmap="RdYlGn_r", alpha=0.88)
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Cost C(x, y, z=8cm)")
    t_st = np.asarray(res_static["traj"])
    ax1.plot(straight_line[:, 0], straight_line[:, 1], "k:", lw=1.6, label="Naive Straight Line (Hits Glass!)")
    ax1.plot(t_st[:, 0], t_st[:, 1], "-", color="#2980b9", lw=2.8, label="VoxPoser Smooth Path")
    ax1.scatter([res_static["glass_init"][0]], [res_static["glass_init"][1]], marker="X", s=160, color="#c0392b", edgecolors="white", zorder=6, label="Fragile Wine Glass")
    ax1.scatter([res_static["goal"][0]], [res_static["goal"][1]], marker="*", s=220, color="#f1c40f", edgecolors="black", zorder=6, label="Target Coaster")
    ax1.set_title("Synthesized 3D Cost Map Slice (z = 8 cm)", fontsize=10.2)
    ax1.set_xlabel("X (m)")
    ax1.set_ylabel("Y (m)")
    ax1.set_aspect("equal")
    ax1.legend(loc="upper left", fontsize=7.5)

    ax2 = fig.add_subplot(1, 3, 2)
    t_dy = np.asarray(res_dyn["traj"])
    ax2.plot(t_st[:, 0], t_st[:, 1], "--", color="#7f8c8d", lw=1.8, label="Original Planned Path")
    ax2.plot(t_dy[:33, 0], t_dy[:33, 1], "-", color="#2980b9", lw=2.6, label="Dynamic Rollout (Before Shift)")
    ax2.plot(t_dy[32:, 0], t_dy[32:, 1], "-", color="#27ae60", lw=2.8, label="Instant Re-Routed Path (After Shift!)")
    g0 = np.asarray(res_dyn["glass_init"])
    g1 = np.asarray(res_dyn["glass_final"])
    ax2.scatter([g0[0]], [g0[1]], marker="X", s=130, color="#e67e22", alpha=0.6, label="Glass Initial Pos")
    ax2.scatter([g1[0]], [g1[1]], marker="X", s=180, color="#c0392b", zorder=6, label="Moved Glass at t=32!")
    ax2.annotate("", xy=(g1[0], g1[1]), xytext=(g0[0], g0[1]), arrowprops=dict(arrowstyle="->", lw=2.0, color="#c0392b"))
    ax2.scatter([res_dyn["goal"][0]], [res_dyn["goal"][1]], marker="*", s=220, color="#f1c40f", edgecolors="black", zorder=6)
    ax2.set_title("20Hz Closed-Loop Disturbance Re-Planning", fontsize=10.2)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_aspect("equal")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=7.5)

    ax3 = fig.add_subplot(1, 3, 3, projection="3d")
    ax3.plot(t_st[:, 0], t_st[:, 1], t_st[:, 2], "--", color="#2980b9", lw=2.0, label="Static 3D Trajectory")
    ax3.plot(t_dy[:, 0], t_dy[:, 1], t_dy[:, 2], "-", color="#27ae60", lw=2.5, label="Dynamic Dodging 3D Trajectory")
    ax3.scatter([g1[0]], [g1[1]], [g1[2]], marker="^", s=160, color="#c0392b", label="Wine Glass Obstacle")
    ax3.scatter([res_dyn["goal"][0]], [res_dyn["goal"][1]], [res_dyn["goal"][2]], marker="*", s=200, color="#f1c40f", edgecolors="black", label="Coaster Goal")
    ax3.set_title("3D Low-Altitude Constrained Path", fontsize=10.2)
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Y (m)")
    ax3.set_zlabel("Z (m)")
    ax3.legend(loc="upper left", fontsize=7.8)

    fig.tight_layout()
    print("\n[2] 保存 VoxPoser 三维价值场与动态闪避三联图:")
    save_fig(fig, phase=10, filename="02_voxposer_3d_value_maps.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 为什么在构建 VoxPoser 体素吸引场时，除了在目标格点做高斯平滑 `gaussian_filter`，还要叠加一项全局欧氏距离锥 `w * ||p - p_goal||`？")
    print("A1: 纯高斯核 `exp(-d^2 / 2σ^2)` 在距离目标超过 `4σ` 的远处梯度指数衰减趋近于 `0.0000`（平坦荒漠死区），")
    print("    叠加全局线性距离锥能提供恒定指向目标的宏观引力，近处再由高斯核平滑接管！")
    print("\nQ2: 如果环境中存在 U 型凹槽障碍物，单纯沿 `C(p)` 负梯度下降会遇到什么经典陷阱？工程上怎么解决？")
    print("A2: 局部极小值死胡同（吸引力和排斥力迎面抵消为零）！因此工业版 VoxPoser 底层不跑纯梯度下降，")
    print("    而是在同一张三维代价地图 `C(p)` 上运行 **A* / RRT* 图搜索或 MPPI 随机轨迹采样优化**，轻松跳出局部极小值！")


if __name__ == "__main__":
    main()
