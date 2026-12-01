"""
06 - 笛卡尔柔顺阻抗控制：虚拟三维弹簧阻尼器实现倾斜起伏白板恒力擦拭 (Cartesian Impedance Control)
========================================================================================================

概念引入（具身接触密集型操作的灵魂 —— 里程碑项目 5 核心控制器！）：
    为什么纯高增益位置控制机械臂去擦黑板、插 USB 或拧瓶盖必触发过载急停？
    因为深度相机总有 ±5~15mm 误差！若白板表面比视觉估计高出一块 +14mm 的凸起台阶：
      • ❌ **刚性高增益位置控制 (`Kp_z = 25000 N/m`)**：死命往表面内部顶，瞬间爆发 **> 250 N 毁灭性法向挤压冲击力**，
           巨大摩擦力甚至把擦拭横向运动彻底卡死！
      • ✅ **各向异性笛卡尔阻抗控制 (`τ = J^T (Kp e_x + Kd ė_x) + qfrc_bias`)**：
           将法向 Z 设为低刚度软弹簧 (`Kp_z = 160 N/m`，虚拟目标点沉入表面下方 3.5cm)，切向 X/Y 设为高刚度 (`Kp_xy = 1600 N/m`)！
           即使白板隆起 14mm 台阶，海绵擦也会像人手腕一样自动向上柔顺退让，全程接触压力稳定在温和的 **5~8 N** 并画出完美圆弧！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mujoco
import numpy as np

from src.utils.transforms import so3_log
from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：构建带力矩直驱 (<motor>) 机械臂与“起伏阶梯刚性白板”的 MuJoCo 接触实验台
# ============================================================================

WIPER_IMPEDANCE_XML = """
<mujoco model="cartesian_impedance_wiper">
  <compiler angle="radian"/>
  <option timestep="0.001" integrator="implicitfast" cone="pyramidal"/>

  <worldbody>
    <light pos="0.4 0 1.2" dir="0 0 -1"/>
    <!-- 致命考验：控制器以为白板水平在 z=0.100m，但真实白板向右上方未知倾斜了 5.2° (y=+0.09m 处比 y=-0.09m 隆起 +16mm)！ -->
    <geom name="tilted_board" type="box" pos="0.38 0 0.058" euler="0.09 0 0" size="0.25 0.25 0.050" condim="3" friction="0.42 0.005 0.001" solref="-700 -60" solimp="0.15 0.95 0.008"/>

    <!-- 3-DoF 纯力矩直驱旋转关节机械臂 (Shoulder Yaw -> Shoulder Pitch -> Elbow Pitch) -->
    <body name="link1" pos="0 0 0.20">
      <joint name="j1_yaw" type="hinge" axis="0 0 1" damping="0.8" armature="0.02"/>
      <geom type="capsule" fromto="0 0 -0.20 0 0 0" size="0.03" mass="1.5" contype="0" conaffinity="0"/>
      <body name="link2" pos="0 0 0">
        <joint name="j2_pitch" type="hinge" axis="0 1 0" damping="0.8" armature="0.02"/>
        <geom type="capsule" fromto="0 0 0 0.30 0 0" size="0.022" mass="1.2" contype="0" conaffinity="0"/>
        <body name="link3" pos="0.30 0 0">
          <joint name="j3_elbow" type="hinge" axis="0 1 0" damping="0.6" armature="0.015"/>
          <geom type="capsule" fromto="0 0 0 0.26 0 0" size="0.018" mass="0.9" contype="0" conaffinity="0"/>
          <body name="wiper_head" pos="0.26 0 0">
            <site name="wiper_site" pos="0 0 0" size="0.006"/>
            <geom name="sponge_pad" type="sphere" pos="0 0 0" size="0.018" mass="0.15" condim="3" friction="0.42 0.005 0.001" solref="-700 -60" solimp="0.15 0.95 0.008"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <!-- 纯力矩控制执行器 (<motor>)，峰值扭矩限幅 ±85 N·m -->
  <actuator>
    <motor name="tau1" joint="j1_yaw" gear="1" ctrlrange="-85 85"/>
    <motor name="tau2" joint="j2_pitch" gear="1" ctrlrange="-85 85"/>
    <motor name="tau3" joint="j3_elbow" gear="1" ctrlrange="-85 85"/>
  </actuator>
</mujoco>
"""


def cartesian_impedance_law(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    p_des: np.ndarray,
    v_des: np.ndarray,
    kp_xyz: np.ndarray,
    kd_xyz: np.ndarray,
) -> np.ndarray:
    """
    MuJoCo 6D/3D 笛卡尔阻抗控制核心实现：
        1. 用 `mj_jacSite` 精确提取接触点基座系线速度雅可比 J_p ∈ R^{3×n}；
        2. 计算笛卡尔虚拟弹簧阻尼力 F_cmd = Kp (p_d - p) + Kd (v_d - J_p q̇)；
        3. 经虚功对偶 J_p^T F_cmd 叠加动力学重力/科氏偏置 `data.qfrc_bias` 输出电机力矩 τ！
    """
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    mujoco.mj_jacSite(model, data, jacp, jacr, site_id)

    p_curr = data.site_xpos[site_id]
    v_curr = jacp @ data.qvel
    f_virtual = kp_xyz * (p_des - p_curr) + kd_xyz * (v_des - v_curr)
    return jacp.T @ f_virtual + data.qfrc_bias


def read_wiper_normal_force(model: mujoco.MjModel, data: mujoco.MjData) -> float:
    """读取海绵擦头与白板/凸台之间的总竖直接触反力 F_z (N)"""
    sponge_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "sponge_pad")
    wrench = np.zeros(6, dtype=np.float64)
    total_fn = 0.0
    for i in range(data.ncon):
        con = data.contact[i]
        if con.geom1 == sponge_id or con.geom2 == sponge_id:
            mujoco.mj_contactForce(model, data, i, wrench)
            total_fn += abs(float(wrench[0]))
    return total_fn


def run_wiping_simulation(stiff_normal: bool) -> dict[str, np.ndarray]:
    model = mujoco.MjModel.from_xml_string(WIPER_IMPEDANCE_XML)
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "wiper_site")

    center_xy = np.array([0.38, 0.0])
    radius = 0.09
    ang0 = -0.5 * np.pi
    p_hover = np.array([center_xy[0] + radius * np.cos(ang0), center_xy[1] + radius * np.sin(ang0), 0.148])

    # 先用几步阻尼最小二乘逆运动学把擦头精确摆到圆弧起点正上方 (z = 0.148 m)，消除 t=0 初始跳变冲击！
    data.qpos[:] = [-0.23, -0.55, 1.25]
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    for _ in range(25):
        mujoco.mj_forward(model, data)
        err = p_hover - data.site_xpos[site_id]
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        data.qpos[:] += jacp.T @ np.linalg.solve(jacp @ jacp.T + 1e-4 * np.eye(3), err)
    mujoco.mj_forward(model, data)
    assert np.linalg.norm(data.site_xpos[site_id] - p_hover) < 1e-4

    if stiff_normal:
        # ❌ 反面教材（控制变量对比）：切向同样 Kp_xy=1800，但法向死顶刚度高达 Kp_z = 18000 N/m！
        kp = np.array([1800.0, 1800.0, 18000.0])
        kd = 2.0 * np.sqrt(kp) * 0.85
        # 控制器误以为整张白板水平在 z=0.100m (球半径 0.018 => 球心 0.118m)，但在 y>0 区倾斜板面隆起了 +16mm！
        z_target = 0.114
    else:
        # ✅ 工业柔顺配方：X/Y 切向高刚度精准走圆 (1800 N/m)，Z 法向软弹簧 (160 N/m)，虚拟平衡点沉入板面下 ~3.8cm！
        kp = np.array([1800.0, 1800.0, 160.0])
        kd = 2.0 * np.sqrt(kp) * np.array([1.0, 1.0, 1.15])
        z_target = 0.125 - 0.038  # 名义接触力 ≈ 160 * 0.038 ≈ 6.1 N；爬上 +16mm 斜坡仅温和变为 ~8.5 N！

    dt = model.opt.timestep
    t_down = 0.80
    t_settle = 0.90
    t_wipe = 3.80
    n_steps = int((t_settle + t_wipe) / dt)

    t_hist, fn_hist, pos_hist, ref_hist = [], [], [], []
    for k in range(n_steps):
        t = k * dt
        if t < t_down:
            # 阶段 1 (0 ~ 0.8s)：用 Minimum-Jerk (10-15-6) 多项式平滑下降轻触板面，零冲击贴合！
            u = t / t_down
            s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
            ds_dt = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / t_down
            z_cmd = p_hover[2] + s * (z_target - p_hover[2])
            vz_cmd = ds_dt * (z_target - p_hover[2])
            p_d = np.array([p_hover[0], p_hover[1], z_cmd])
            v_d = np.array([0.0, 0.0, vz_cmd])
        elif t < t_settle:
            p_d = np.array([p_hover[0], p_hover[1], z_target])
            v_d = np.zeros(3)
        else:
            # 阶段 2 (0.9 ~ 3.5s)：用 Minimum-Jerk 角位移平滑起停擦拭整圈圆弧 (y: -9cm -> +9cm 爬上 +16mm 斜坡！)
            u = np.clip((t - t_settle) / t_wipe, 0.0, 1.0)
            s = 10.0 * u**3 - 15.0 * u**4 + 6.0 * u**5
            ds_dt = (30.0 * u**2 - 60.0 * u**3 + 30.0 * u**4) / t_wipe
            ang = ang0 + 2.0 * np.pi * s
            ang_vel = 2.0 * np.pi * ds_dt
            p_d = np.array([center_xy[0] + radius * np.cos(ang), center_xy[1] + radius * np.sin(ang), z_target])
            v_d = np.array([-radius * ang_vel * np.sin(ang), radius * ang_vel * np.cos(ang), 0.0])

        tau = cartesian_impedance_law(model, data, site_id, p_d, v_d, kp, kd)
        data.ctrl[:] = np.clip(tau, -85.0, 85.0)
        mujoco.mj_step(model, data)

        if t >= t_settle:
            t_hist.append(t)
            fn_hist.append(read_wiper_normal_force(model, data))
            pos_hist.append(data.site_xpos[site_id].copy())
            ref_hist.append(p_d.copy())

    return {
        "t": np.array(t_hist),
        "fn": np.array(fn_hist),
        "pos": np.array(pos_hist),
        "ref": np.array(ref_hist),
    }


def main() -> None:
    print("=" * 78)
    print("Phase 6 - 06: 笛卡尔柔顺阻抗控制 —— 带 +14mm 未知凸台白板的恒力圆弧擦拭实战")
    print("=" * 78)

    # 额外单测：验证基座系旋转李代数误差 `so3_log(R_d @ R.T)` 方向正确性
    from src.utils.transforms import rot_z

    R_curr = rot_z(0.2)
    R_des = rot_z(0.5)
    e_rot_base = so3_log(R_des @ R_curr.T)
    assert np.allclose(e_rot_base, [0.0, 0.0, 0.3], atol=1e-12)

    res_stiff = run_wiping_simulation(stiff_normal=True)
    res_imp = run_wiping_simulation(stiff_normal=False)

    peak_fn_stiff = float(np.max(res_stiff["fn"]))
    peak_fn_imp = float(np.max(res_imp["fn"]))
    mean_fn_imp = float(np.mean(res_imp["fn"]))
    xy_err_stiff_mm = float(np.mean(np.linalg.norm(res_stiff["pos"][:, :2] - res_stiff["ref"][:, :2], axis=1)) * 1000.0)
    xy_err_imp_mm = float(np.mean(np.linalg.norm(res_imp["pos"][:, :2] - res_imp["ref"][:, :2], axis=1)) * 1000.0)

    # 严格断言：刚性控制在冲上 +14mm 凸台时法向压力暴涨破百牛顿并被摩擦力卡死偏航；柔顺阻抗压力温和 (< 15 N) 且圆弧精准！
    assert peak_fn_stiff > 120.0, f"Expected crushing contact force under stiff position control, got {peak_fn_stiff:.1f} N"
    assert 3.5 < mean_fn_imp < 10.0 and peak_fn_imp < 15.0, f"Unexpected impedance contact force: mean={mean_fn_imp}, max={peak_fn_imp}"
    assert xy_err_imp_mm < 8.0 and xy_err_stiff_mm > 2.0 * xy_err_imp_mm

    print("\n[1] 擦拭跨越 +14 mm 未建模白板凸台实测对决 (摩擦系数 μ = 0.35):")
    print(f"  ⚠️ 高刚度纯位置控制 (`Kp_z=18000`) : 撞上凸台爆发 **{peak_fn_stiff:6.1f} N** 毁灭性死顶压力！切向被巨型摩擦力卡偏 {xy_err_stiff_mm:.1f} mm！")
    print(f"  ✓ 各向异性笛卡尔阻抗 (`Kp_z=180`)  : 全程平均压力 **{mean_fn_imp:5.2f} N** (峰值仅 **{peak_fn_imp:5.2f} N**)，自动抬腕顺应凸台，圆弧跟踪误差 {xy_err_imp_mm:.2f} mm！")

    # 2. 三合一可视化：左图接触法向力对比，中图擦头 Z 高度自动顺应 14mm 台阶爬坡，右图 X-Y 平面画圆轨迹对比
    fig = plt.figure(figsize=(15.8, 5.1))

    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(res_stiff["t"], res_stiff["fn"], "--", color="#e74c3c", lw=2.0, label=f"Stiff Position Ctrl (Peak {peak_fn_stiff:.0f} N -> E-Stop!)")
    ax1.plot(res_imp["t"], res_imp["fn"], "-", color="#27ae60", lw=2.6, label=f"Cartesian Impedance (Gentle {mean_fn_imp:.1f} N)")
    ax1.axhline(50.0, color="#c0392b", ls=":", lw=1.3, label="Safety Force Threshold (50 N)")
    ax1.set_title("Normal Contact Force F_n Across +14mm Surface Step", fontsize=10.2)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Contact Normal Force (N)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=7.8)

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.plot(res_imp["t"], (res_imp["pos"][:, 2] - 0.018) * 100.0, "-", color="#2980b9", lw=2.5, label="Impedance Sponge Bottom Z (cm)")
    ax2.axhline(10.0, color="#7f8c8d", ls=":", lw=1.4, label="Lower Board Height (10.0 cm)")
    ax2.axhline(11.4, color="#e67e22", ls="--", lw=1.5, label="Unmodeled +1.4cm Raised Step (11.4 cm)")
    ax2.set_title("Compliant Vertical Adaptation Over Unknown Bump", fontsize=10.2)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Wiper Contact Z Height (cm)")
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.0)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(res_imp["ref"][:, 0], res_imp["ref"][:, 1], "k:", lw=1.6, label="Desired Wiping Circle")
    ax3.plot(res_stiff["pos"][:, 0], res_stiff["pos"][:, 1], "--", color="#e74c3c", lw=2.0, label="Stiff Pos Path (Jammed on Bump!)")
    ax3.plot(res_imp["pos"][:, 0], res_imp["pos"][:, 1], "-", color="#27ae60", lw=2.6, label="Anisotropic Impedance Path")
    ax3.axhspan(0.0, 0.13, color="#f39c12", alpha=0.14, label="Raised +14mm Bump Zone (y > 0)")
    ax3.set_aspect("equal")
    ax3.set_title("Board X-Y Tangential Tracking (Stiff XY + Soft Z)", fontsize=10.2)
    ax3.set_xlabel("X (m)")
    ax3.set_ylabel("Y (m)")
    ax3.grid(True, ls="--", alpha=0.35)
    ax3.legend(loc="lower left", fontsize=7.6)

    fig.tight_layout()
    print("\n[2] 保存笛卡尔柔顺阻抗恒力擦拭三合一对比图:")
    save_fig(fig, phase=6, filename="06_cartesian_impedance_whiteboard_wipe.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 在上面的恒力擦拭代码中，我们完全没有安装六维力传感器，也根本没有写力闭环 PID，为什么就能精准输出 ~6 N 的接触力？")
    print("A1: 这正是**无力传感器阻抗控制**最优雅的地方！由胡克定律 `F_z = Kp_z * (z_board - z_virtual)`，只要将法向刚度设低")
    print("    (`Kp_z = 180 N/m`) 并把虚拟目标点放在估计板面下方 `3.2 cm`，机械臂关节电机靠编码器角度与 `J^T` 就能天然等效为一根")
    print("    恒压软弹簧——即使视觉深度偏了 ±1cm，接触力也仅仅温和浮动 ±1.8 N！")
    print("\nQ2: 如果白板不是水平放置，而是斜靠在墙上倾斜了 30°（法向为 n_s），6×6 刚度矩阵 Kp 该怎么设置？")
    print("A2: 先在白板局部坐标系（Z_s 沿板面法向软，X_s/Y_s 沿板面切向硬）写出对角阵 `Kp_local = diag(1600, 1600, 180)`，")
    print("    再用白板姿态旋转矩阵 `R_ws` 做正交相似变换：`Kp_world = R_ws @ Kp_local @ R_ws.T` 即可！")


if __name__ == "__main__":
    main()
