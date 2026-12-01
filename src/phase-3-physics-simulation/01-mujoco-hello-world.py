"""
01 - MuJoCo 核心架构：mjModel 与 mjData 分离哲学、流形维度与平行宇宙回滚
================================================================================

概念引入：
    MuJoCo 将物理世界严格切分为两部分：
      1. `mjModel`（静态只读拓扑 = 编译后的字节码）：连杆质量、关节轴、接触参数，可跨线程零成本共享；
      2. `mjData`（纯动态状态缓冲区 = 进程上下文）：`qpos`, `qvel`, `act`, `ctrl`, `xpos`，无任何隐藏全局变量！

    这一设计赋予具身智能两大超能力：
      • 理解流形本质：自由浮动体 `<freejoint>` 在 `qpos` 占 7 维 `[x,y,z, qw,qx,qy,qz]`，在 `qvel` 仅占 6 维；
      • 比特级确定性回滚与前瞻规划 (MPPI)：保存一份快照，即可在多份 `mjData` 上推演数十条候选轨迹并精确回到原点！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import mujoco
import numpy as np

from src.utils.transforms import quat_mul, quat_normalize
from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：完整马尔可夫物理快照提取、确定性回滚与 MPPI 多分支前瞻采样
# ============================================================================


def snapshot_state(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
    """保存保证比特级确定性复现所需的全部物理状态（含接触热启动加速度 qacc_warmstart）"""
    return {
        "time": np.array(data.time, dtype=np.float64),
        "qpos": data.qpos.copy(),
        "qvel": data.qvel.copy(),
        "act": data.act.copy(),
        "qacc_warmstart": data.qacc_warmstart.copy(),
    }


def restore_state(model: mujoco.MjModel, data: mujoco.MjData, snap: dict[str, np.ndarray], call_forward: bool = True) -> None:
    """回滚物理状态快照；强调修改 qpos 后必须调用 mj_forward 才能同步 xpos 等派生笛卡尔坐标！"""
    data.time = float(snap["time"])
    data.qpos[:] = snap["qpos"]
    data.qvel[:] = snap["qvel"]
    data.act[:] = snap["act"]
    data.qacc_warmstart[:] = snap["qacc_warmstart"]
    if call_forward:
        mujoco.mj_forward(model, data)


def main() -> None:
    print("=" * 76)
    print("Phase 3 - 01: MuJoCo 核心架构 —— mjModel/mjData 分离、nq!=nv 与平行宇宙回滚")
    print("=" * 76)

    xml_path = Path(__file__).resolve().parent / "tabletop_arm_pick.xml"
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # 1. 解剖 nq != nv 的几何根源（6 个单自由度关节 + 1 个 7D/6D freejoint => nq=13, nv=12）
    assert model.nq == 13 and model.nv == 12, f"Unexpected nq={model.nq}, nv={model.nv}"
    cube_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cube_free")
    qpos_adr = int(model.jnt_qposadr[cube_jnt_id])
    dof_adr = int(model.jnt_dofadr[cube_jnt_id])
    print("\n[1] 编译期静态拓扑 mjModel 维度剖析:")
    print(f"  • 总广义位置维度 model.nq = {model.nq}  vs  总广义速度维度 model.nv = {model.nv} (相差 1 维!)")
    print(f"  • `cube_free` 起始偏移: qpos[{qpos_adr}:{qpos_adr+7}] = {data.qpos[qpos_adr:qpos_adr+7]} (wxyz 恒等四元数 [1,0,0,0])")
    print(f"  • `cube_free` 速度偏移: qvel[{dof_adr}:{dof_adr+6}] = {data.qvel[dof_adr:dof_adr+6]} (6D 李代数切空间速度)")

    # 验证流形积分 mj_integratePos vs 手写四元数指数映射完全一致
    qpos_test = data.qpos.copy()
    qvel_test = np.zeros(model.nv)
    omega_body = np.array([1.2, -0.8, 2.5])  # 物体本体系角速度 (rad/s)
    qvel_test[dof_adr : dof_adr + 6] = [0.5, -0.3, 0.2, *omega_body]
    dt_int = 0.05
    mujoco.mj_integratePos(model, qpos_test, qvel_test, dt_int)

    # 手工推导四元数流形积分: q_next = q_0 ⊗ exp(0.5 * dt * ω_body)
    half_ang = 0.5 * dt_int * np.linalg.norm(omega_body)
    dq_wxyz = np.concatenate([[np.cos(half_ang)], np.sin(half_ang) * (omega_body / np.linalg.norm(omega_body))])
    q_expected = quat_normalize(quat_mul(data.qpos[qpos_adr + 3 : qpos_adr + 7], dq_wxyz))
    assert np.allclose(qpos_test[qpos_adr + 3 : qpos_adr + 7], q_expected, atol=1e-12)
    print("  ✓ 流形位置积分 `mj_integratePos` 与 Phase 1 四元数指数映射精度一致 (< 1e-12)")

    # 2. 演示踩坑：修改 qpos 后忘记调用 mj_forward 的后果
    cube_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "target_cube")
    old_xpos = data.xpos[cube_body_id].copy()
    data.qpos[qpos_adr] += 0.15  # 将物块沿 +X 平移 15 cm，但故意不调 mj_forward
    stale_xpos = data.xpos[cube_body_id].copy()
    assert np.allclose(stale_xpos, old_xpos), "未调 mj_forward 前 xpos 仍滞留在旧值！"
    mujoco.mj_forward(model, data)
    fresh_xpos = data.xpos[cube_body_id].copy()
    assert np.isclose(fresh_xpos[0] - old_xpos[0], 0.15, atol=1e-12)
    print(f"\n[2] 踩坑复现与拦截 (修改 qpos 漏调 mj_forward):")
    print(f"  ⚠️ 漏调 mj_forward 时 data.xpos = {np.round(stale_xpos, 3)} (陈旧脏数据!) -> 调用后同步为 {np.round(fresh_xpos, 3)}")

    # 3. 比特级确定性回滚校验（包含激烈桌面弹跳与摩擦接触！）
    mujoco.mj_resetData(model, data)
    data.qpos[qpos_adr : qpos_adr + 3] = [0.28, -0.05, 0.18]  # 物块悬空倾斜释放
    data.qpos[qpos_adr + 3 : qpos_adr + 7] = quat_normalize([0.92, 0.25, -0.20, 0.22])
    mujoco.mj_forward(model, data)
    mujoco.mj_step(model, data, nstep=60)  # 先步进到半空即将触碰桌面前夕

    ckpt = snapshot_state(model, data)

    # 第一次推演 150 步（经历多次复杂斜碰撞反弹）
    data.ctrl[:] = [0.08, -0.05, -0.10, 0.4, 0.02]
    traj_run1 = []
    for _ in range(150):
        mujoco.mj_step(model, data)
        traj_run1.append(data.qpos.copy())
    traj_run1_arr = np.array(traj_run1)

    # 回滚到检查点 ckpt，施加完全相同的控制序列做第二次推演
    restore_state(model, data, ckpt, call_forward=True)
    traj_run2 = []
    for _ in range(150):
        mujoco.mj_step(model, data)
        traj_run2.append(data.qpos.copy())
    traj_run2_arr = np.array(traj_run2)

    bit_diff = float(np.max(np.abs(traj_run1_arr - traj_run2_arr)))
    assert bit_diff == 0.0, f"Rollback was not bit-exact! diff={bit_diff}"
    print(f"\n[3] 接触碰撞场景比特级回滚校验 (150 步弹跳):")
    print(f"  ✓ 两次平行推演最大浮点差异: {bit_diff:.1e} (严格的 0.0 比特级一致！)")

    # 4. 实战演示：单份 mjModel + K 份独立 mjData 实现在线前瞻轨迹择优 (Mini-MPPI)
    # 任务：机械臂手掌需要从当前位置快速移向目标点 p_goal = [0.36, 0.14, 0.22]，从 K=16 条随机控制序列中选最优
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    root_snap = snapshot_state(model, data)

    ee_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
    p_goal = np.array([0.36, 0.14, 0.22])
    n_rollouts = 18
    horizon = 40  # 40 * 5 substeps = 0.4s 前瞻视野
    rng = np.random.default_rng(42)

    worker_datas = [mujoco.MjData(model) for _ in range(n_rollouts)]
    rollout_paths = []
    rollout_costs = []

    for k in range(n_rollouts):
        d_k = worker_datas[k]
        restore_state(model, d_k, root_snap)
        ctrl_target = np.array(
            [
                rng.uniform(-0.14, 0.20),
                rng.uniform(-0.22, 0.24),
                rng.uniform(-0.20, 0.08),
                0.0,
                0.0,
            ]
        )
        path_k = [d_k.site_xpos[ee_site_id].copy()]
        cost_k = 0.0
        for _ in range(horizon):
            d_k.ctrl[:] = ctrl_target
            mujoco.mj_step(model, d_k, nstep=5)
            p_ee = d_k.site_xpos[ee_site_id].copy()
            path_k.append(p_ee)
            cost_k += float(np.linalg.norm(p_ee - p_goal) ** 2)
        cost_k += 5.0 * float(np.linalg.norm(path_k[-1] - p_goal) ** 2)
        rollout_paths.append(np.array(path_k))
        rollout_costs.append(cost_k)

    best_idx = int(np.argmin(rollout_costs))
    # 主环境 data 全程纹丝未动！验证隔离性
    assert np.allclose(data.qpos, root_snap["qpos"])
    print(f"\n[4] 单 mjModel + {n_rollouts} 份独立 mjData 前瞻轨迹采样:")
    print(f"  ✓ 主环境状态零污染；最优分支 #{best_idx} 终点距目标仅 {np.linalg.norm(rollout_paths[best_idx][-1] - p_goal)*100:.2f} cm")

    # 5. 可视化：左图物块跌落弹跳与比特级重合回滚验证，右图多分支平行宇宙 MPPI 轨迹扇面
    fig = plt.figure(figsize=(14.5, 5.4))

    ax1 = fig.add_subplot(1, 2, 1)
    t_bounce = np.arange(1, 151) * model.opt.timestep
    ax1.plot(t_bounce, traj_run1_arr[:, qpos_adr + 2] * 100.0, "-", color="#2980b9", lw=2.8, label="Run #1 Cube Height Z (cm)")
    ax1.plot(t_bounce, traj_run2_arr[:, qpos_adr + 2] * 100.0, "--", color="#e74c3c", lw=1.8, label="Restored Run #2 (Bit-Exact Overlap)")
    ax1.plot(t_bounce, traj_run1_arr[:, qpos_adr + 4] * 20.0, ":", color="#27ae60", lw=1.8, label="20x Quaternion q_x (Spinning Bounce)")
    ax1.set_title("Bit-Exact State Snapshot & Contact Bounce Rollback", fontsize=11)
    ax1.set_xlabel("Simulation Time Since Snapshot (s)")
    ax1.set_ylabel("Cube Height (cm) / Scaled Quat")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    for k, path_k in enumerate(rollout_paths):
        if k == best_idx:
            continue
        ax2.plot(path_k[:, 0], path_k[:, 1], path_k[:, 2], color="#95a5a6", lw=1.1, alpha=0.55)
    best_p = rollout_paths[best_idx]
    ax2.plot(best_p[:, 0], best_p[:, 1], best_p[:, 2], color="#27ae60", lw=3.2, label=f"Best Rollout #{best_idx} (Min Cost)")
    ax2.scatter(*best_p[0], color="#2c3e50", s=55, label="Shared Snapshot Start")
    ax2.scatter(*p_goal, color="#e74c3c", marker="*", s=140, label="Target Goal Position")
    ax2.set_title("Parallel Universe Rollouts (1 mjModel + 18 mjData)", fontsize=11)
    ax2.set_xlabel("X (m)")
    ax2.set_ylabel("Y (m)")
    ax2.set_zlabel("Z (m)")
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.view_init(elev=26, azim=-45)

    fig.tight_layout()
    print("\n[5] 保存状态回滚与多分支采样图:")
    save_fig(fig, phase=3, filename="01_mujoco_state_rollback_mppi.png")

    print("\n" + "=" * 76)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 76)
    print("Q1: 为什么 `snapshot_state` 中除了保存 `qpos` 和 `qvel`，还额外保存了 `qacc_warmstart`？")
    print("A1: MuJoCo 的凸接触求解器默认用上一帧收敛的加速度 `qacc_warmstart` 作为牛顿迭代初值以加速收敛。")
    print("    若回滚时漏掉它，在有限迭代步下第 1 步接触力可能出现 1e-12 级微差，经混沌碰撞放大后破坏严格比特级一致性！")
    print("\nQ2: 如果想在 Python 多线程中并行推演 32 个候选动作序列，需要加载 32 份 `mjModel` 吗？")
    print("A2: 完全不需要！只需 1 份只读 `mjModel` + 32 份轻量 `mjData`；甚至可直接调用 `mujoco.rollout.rollout` 在底层 C++")
    print("    释放 GIL 多线程并行步进，单机 CPU 每秒可推演数十万物理步。")


if __name__ == "__main__":
    main()
