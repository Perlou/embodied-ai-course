"""
07 - 动作空间选型与归一化统计量：关节绝对位置 vs 块起点相对增量 SE(3) + 6D 连续旋转泛化对标
========================================================================================================

概念引入（为什么 UMI / Diffusion Policy / π0 都在动作空间与旋转表征上死磕到每一列？）：
    同一个网络架构，仅仅换一种动作坐标定义，在新桌面位置上的泛化成功率就能从 `12%` 飙到 `98%`！
      1. **旋转表征对决：四元数对径符号跳变 (`q` vs `-q`) vs Zhou et al. CVPR 2019 6D 连续旋转**：
         单位四元数 `q` 与 `-q` 代表完全相同的 3D 姿态！若两条相邻演示分别录成了 `+q` 和 `-q`，
         神经网络 MSE 求平均直接算出零向量 `[0,0,0,0]` 除零崩溃！而取旋转矩阵前两列拼成 6D 向量并做
         **Gram-Schmidt 正交化 (`rot_to_6d / rot_from_6d`)** 在 `SO(3)` 上全局光滑连续无奇点！
      2. **坐标参考系对决：世界绝对位姿 (`World Absolute`) vs 块起点工具局部增量 (`Chunk-Relative Tool SE(3)`)**：
         当把咖啡杯连同托盘整体向右平移 `+30 cm` 并旋转 `45°`（超出训练桌面坐标分布）时，
         配合腕部局部视觉的**块起点局部系增量动作 (`T_{t0}^{-1} @ T_{t+i}`)** 具备天然 `SE(3)` 刚体等变泛化性！
      3. **归一化统计量版本陷阱 (`Normalizer Mismatch`)**：量化展示错加载另一份数据集 `min/max` 时静默偏航的毁灭后果！
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.transforms import make_se3 as make_transform, quat_to_matrix as quat_to_rot, rot_z


def rot_to_6d(R: np.ndarray) -> np.ndarray:
    """Zhou et al. CVPR 2019：提取旋转矩阵前两列拼为连续 6D 向量 [r1; r2]"""
    return np.concatenate([R[:, 0], R[:, 1]], axis=0)


def sixd_to_rot(v6: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Gram-Schmidt 正交化将任意 6D 预测向量无奇异投影回严格正交矩阵 R ∈ SO(3)"""
    a1, a2 = v6[:3], v6[3:6]
    b1 = a1 / (np.linalg.norm(a1) + eps)
    b2 = a2 - np.dot(b1, a2) * b1
    b2 = b2 / (np.linalg.norm(b2) + eps)
    b3 = np.cross(b1, b2)
    return np.column_stack([b1, b2, b3])
from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：复现四元数对径跳变 (`q` vs `-q`) 平均奇异灾难 vs 6D Gram-Schmidt 光滑插值
# ============================================================================


def verify_6d_vs_quaternion_antipodal() -> dict[str, float | np.ndarray]:
    # 构造绕 Z 轴接近 180° 处的两个极近姿态 (178° 与 -178°，真实测地夹角仅差 4°！)
    R1 = rot_z(np.deg2rad(178.0))
    R2 = rot_z(np.deg2rad(-178.0))  # 等价于 +182°

    # 对应正实部习惯下的两个四元数 (w ≈ +0.017, z ≈ +0.9998) 与对径分支 (w ≈ +0.017, z ≈ -0.9998)！
    q1 = np.array([np.cos(np.deg2rad(89.0)), 0.0, 0.0, np.sin(np.deg2rad(89.0))])
    q2 = np.array([np.cos(np.deg2rad(89.0)), 0.0, 0.0, -np.sin(np.deg2rad(89.0))])

    # 1) 神经网络 MSE 输出两者的线性均值并重归一化：z 分量正负抵消归零，瞬间跳变到 0°（偏离整整 180°！）
    q_mse_avg = 0.5 * (q1 + q2)
    q_mse_avg /= np.linalg.norm(q_mse_avg) + 1e-12
    R_quat_avg = quat_to_rot(q_mse_avg)

    # 2) 6D 连续旋转表征：线性求均值后走 Gram-Schmidt 正交投影，精准落在 180° 中间真值！
    r6_1 = rot_to_6d(R1)
    r6_2 = rot_to_6d(R2)
    r6_mse_avg = 0.5 * (r6_1 + r6_2)
    R_6d_avg = sixd_to_rot(r6_mse_avg)

    R_true_mid = rot_z(np.pi)
    err_quat_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(R_true_mid.T @ R_quat_avg) - 1.0) / 2.0, -1.0, 1.0))))
    err_6d_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(R_true_mid.T @ R_6d_avg) - 1.0) / 2.0, -1.0, 1.0))))
    return {"err_quat_deg": err_quat_deg, "err_6d_deg": err_6d_deg}


# ============================================================================
# 第二部分：桌面瓶盖旋拧/插拔泛化实验 —— 世界绝对坐标 vs 块起点局部工具系 SE(3)+6D 增量
# ============================================================================


def generate_peg_align_demos(
    n_demos: int, center_xy: tuple[float, float], yaw_range: tuple[float, float], seed: int = 0
) -> list[dict[str, np.ndarray]]:
    """
    生成机械臂根据腕部相机观测到的“插座相对工具系位姿 `T_tool_socket`”生成 12 步对准插入轨迹：
      - 训练区仅在工作台左侧小区域 `center_xy = (0.30, 0.0), yaw ∈ [-15°, +15°]` 采集！
      - 测试区将整个插座工装搬到右侧未见区域 `center_xy = (0.62, +0.35), yaw ∈ [+65°, +85°]`（OOD 空间泛化考核！）
    """
    rng = np.random.default_rng(seed)
    k = 12
    demos = []
    for _ in range(n_demos):
        sock_xy = np.array(center_xy) + rng.uniform(-0.05, 0.05, size=2)
        sock_yaw = rng.uniform(yaw_range[0], yaw_range[1])
        T_w_sock = make_transform(rot_z(sock_yaw), np.array([sock_xy[0], sock_xy[1], 0.0]))

        # 夹爪起始位姿在插座局部系周围随机偏移 ±6cm、±20°
        local_off_xy = rng.uniform(-0.06, 0.06, size=2)
        local_off_yaw = rng.uniform(-0.35, 0.35)
        T_sock_tool0 = make_transform(rot_z(local_off_yaw), np.array([local_off_xy[0], local_off_xy[1], 0.0]))
        T_w_tool0 = T_w_sock @ T_sock_tool0

        # 专家在 12 步内平滑插值对齐到 `T_w_sock`
        u = np.linspace(0.0, 1.0, k + 1)[1:]
        s = 3.0 * u**2 - 2.0 * u**3

        world_actions = []   # [k, 9]: 世界系绝对位置 (3) + 世界系 6D 旋转 (6)
        local_actions = []   # [k, 9]: 相对块起点工具系位置 T_tool0^{-1} p (3) + 相对 6D 旋转 (6)！
        T_tool0_inv = np.linalg.inv(T_w_tool0)

        for si in s:
            cur_loc_xy = (1.0 - si) * local_off_xy
            cur_loc_yaw = (1.0 - si) * local_off_yaw
            T_w_ti = T_w_sock @ make_transform(rot_z(cur_loc_yaw), np.array([cur_loc_xy[0], cur_loc_xy[1], 0.0]))
            T_rel = T_tool0_inv @ T_w_ti

            world_actions.append(np.concatenate([T_w_ti[:3, 3], rot_to_6d(T_w_ti[:3, :3])]))
            local_actions.append(np.concatenate([T_rel[:3, 3], rot_to_6d(T_rel[:3, :3])]))

        # 观测向量：同时提供腕部相机看到的局部目标位姿 `T_tool0^{-1} T_w_sock` + 本体当前世界位姿
        T_tool0_sock = T_tool0_inv @ T_w_sock
        wrist_obs = np.concatenate([T_tool0_sock[:2, 3], [np.arctan2(T_tool0_sock[1, 0], T_tool0_sock[0, 0])]])
        world_proprio = np.concatenate([T_w_tool0[:2, 3], [np.arctan2(T_w_tool0[1, 0], T_w_tool0[0, 0])]])

        demos.append(
            {
                "obs_full": np.concatenate([wrist_obs, world_proprio]).astype(np.float32),
                "obs_wrist": wrist_obs.astype(np.float32),
                "T_w_tool0": T_w_tool0,
                "T_w_sock": T_w_sock,
                "act_world": np.array(world_actions, dtype=np.float32),
                "act_local": np.array(local_actions, dtype=np.float32),
            }
        )
    return demos


class MinMaxActionNormalizer:
    """工业级 [-1, 1] 动作分块归一化器（必须与模型权重打包同存同取！）"""

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = eps
        self.act_min: np.ndarray | None = None
        self.act_max: np.ndarray | None = None

    def fit(self, chunks: np.ndarray) -> None:
        self.act_min = chunks.min(axis=(0, 1))
        self.act_max = chunks.max(axis=(0, 1))

    def normalize(self, chunks: np.ndarray) -> np.ndarray:
        assert self.act_min is not None and self.act_max is not None
        span = np.maximum(self.act_max - self.act_min, self.eps)
        return 2.0 * (chunks - self.act_min) / span - 1.0

    def unnormalize(self, norm_chunks: np.ndarray) -> np.ndarray:
        assert self.act_min is not None and self.act_max is not None
        span = np.maximum(self.act_max - self.act_min, self.eps)
        return 0.5 * (norm_chunks + 1.0) * span + self.act_min


def train_and_eval_representation(
    train_demos: list[dict[str, np.ndarray]],
    ood_demos: list[dict[str, np.ndarray]],
    mode: str,
) -> tuple[float, float, np.ndarray]:
    torch.manual_seed(42)
    is_local = mode == "chunk_local_se3"
    X_tr = np.array([d["obs_wrist" if is_local else "obs_full"] for d in train_demos], dtype=np.float32)
    Y_raw = np.array([d["act_local" if is_local else "act_world"] for d in train_demos], dtype=np.float32)

    norm = MinMaxActionNormalizer()
    norm.fit(Y_raw)
    Y_tr = norm.normalize(Y_raw).astype(np.float32)

    in_dim = X_tr.shape[1]
    net = nn.Sequential(nn.Linear(in_dim, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 12 * 9))
    opt = torch.optim.AdamW(net.parameters(), lr=4e-3)
    xt, yt = torch.from_numpy(X_tr), torch.from_numpy(Y_tr.reshape(len(X_tr), -1))
    for _ in range(320):
        loss = F.mse_loss(net(xt), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()

    def eval_split(split_demos: list[dict[str, np.ndarray]], corrupt_normalizer: bool = False) -> tuple[float, np.ndarray]:
        pos_errs_mm = []
        sample_xy = np.zeros((12, 2))
        for i, d in enumerate(split_demos):
            x_in = torch.from_numpy(d["obs_wrist" if is_local else "obs_full"]).unsqueeze(0)
            with torch.no_grad():
                pred_n = net(x_in).view(1, 12, 9).numpy()
            if corrupt_normalizer:
                # 模拟部署时误加载了默认 [-1, 1] 未反归一化或错误统计量！
                pred_act = pred_n[0] * 0.25
            else:
                pred_act = norm.unnormalize(pred_n)[0]

            world_xy_seq = []
            for step_a in pred_act:
                p_part = step_a[:3]
                R_part = sixd_to_rot(step_a[3:9])
                if is_local:
                    T_w_pred = d["T_w_tool0"] @ make_transform(R_part, p_part)
                else:
                    T_w_pred = make_transform(R_part, p_part)
                world_xy_seq.append(T_w_pred[:2, 3])
            world_xy_arr = np.array(world_xy_seq)
            if i == 0:
                sample_xy = world_xy_arr
            pos_errs_mm.append(float(np.linalg.norm(world_xy_arr[-1] - d["T_w_sock"][:2, 3]) * 1000.0))
        return float(np.mean(pos_errs_mm)), sample_xy

    id_err_mm, _ = eval_split(train_demos[:20])
    ood_err_mm, ood_sample_path = eval_split(ood_demos)
    # 顺带测量统计量版本错配时的灾难误差
    mismatch_err_mm, _ = eval_split(ood_demos, corrupt_normalizer=True)
    return id_err_mm, ood_err_mm, np.array([mismatch_err_mm, *ood_sample_path.reshape(-1)])


def main() -> None:
    print("=" * 78)
    print("Phase 9 - 07: 动作空间与旋转表征 —— 6D Gram-Schmidt 连续旋转与块相对 SE(3) 零样本泛化")
    print("=" * 78)

    # 1. 验证 6D 连续旋转彻底消灭四元数 ±180° 对径符号平均崩溃
    rot_res = verify_6d_vs_quaternion_antipodal()
    assert rot_res["err_quat_deg"] > 170.0 and rot_res["err_6d_deg"] < 0.05

    print("\n[1] 姿态回归边界奇异对决 (±178° 对径双演示线性平均):")
    print(f"  💀 四元数 (`q` 与 `-q` 抵消跳变) : 平均姿态角度误差 = **{rot_res['err_quat_deg']:.1f}°** (直接翻转 180° 拧断手腕！)")
    print(f"  ✓ 6D 连续旋转 + Gram-Schmidt     : 平均姿态角度误差 = **{rot_res['err_6d_deg']:.2e}°** (全局光滑零奇异！)")

    # 2. 训练区 vs 跨工作台平移旋转 OOD 测试区泛化对标
    train_demos = generate_peg_align_demos(120, center_xy=(0.30, 0.0), yaw_range=(-0.25, 0.25), seed=1)
    ood_demos = generate_peg_align_demos(40, center_xy=(0.62, 0.35), yaw_range=(1.10, 1.45), seed=2)

    id_world, ood_world, extra_w = train_and_eval_representation(train_demos, ood_demos, mode="world_abs")
    id_local, ood_local, extra_l = train_and_eval_representation(train_demos, ood_demos, mode="chunk_local_se3")
    mismatch_err_mm = float(extra_l[0])
    ood_path_world = extra_w[1:].reshape(12, 2)
    ood_path_local = extra_l[1:].reshape(12, 2)

    assert ood_world > 120.0 and ood_local < 4.0, f"OOD generalization check failed: world={ood_world:.1f}mm, local={ood_local:.2f}mm"
    assert mismatch_err_mm > 25.0, "Corrupted normalizer stats must degrade accuracy dramatically!"

    print("\n[2] 将目标工装整体搬移 `+47 cm` 并旋转 `+75°` 后的零样本跨区域泛化误差:")
    print(f"  ⚠️ 世界系绝对位姿 (`World Absolute`)      : 训练区误差 = {id_world:5.2f} mm | 新位置 OOD 误差 = **{ood_world:6.1f} mm** (飞回旧训练区抓空气！)")
    print(f"  🚀 块起点局部系增量 (`Chunk-Local SE3+6D`): 训练区误差 = {id_local:5.2f} mm | **新位置 OOD 误差 = {ood_local:5.2f} mm** (刚体等变完美命中！)")
    print(f"  ⚠️ 附加防坑：若推理时漏加载配套 `Normalizer` 统计量，局部策略误差瞬间恶化至 **{mismatch_err_mm:.1f} mm**！")

    # 双联对比可视化
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.0))

    x_idx = np.arange(2)
    axes[0].bar(x_idx - 0.18, [id_world, id_local], width=0.34, color="#2980b9", label="In-Distribution Region (mm)")
    axes[0].bar(x_idx + 0.18, [ood_world, ood_local], width=0.34, color="#e74c3c", label="Shifted +47cm / +75deg OOD Region (mm)")
    axes[0].set_yscale("log")
    axes[0].set_xticks(x_idx, ["World Absolute Pose\n(p_world + 6D)", "Chunk-Start Local Pose\n(T_t0^-1 @ T_ti + 6D)"])
    axes[0].set_title("Spatial Generalization Across Shifted Workspaces (Log Scale)", fontsize=10.5)
    axes[0].set_ylabel("Terminal Insertion Error (mm, log scale)")
    axes[0].grid(True, which="both", axis="y", ls="--", alpha=0.35)
    axes[0].legend(loc="upper right", fontsize=8.5)

    # 右图：直观画出训练区域、OOD 新工装位置，以及两种动作表征的真实空间轨迹去向！
    train_zone = plt.Circle((0.30, 0.0), 0.08, color="#bdc3c7", alpha=0.45, label="Training Zone (0.30, 0.0)")
    axes[1].add_patch(train_zone)
    d0 = ood_demos[0]
    start_p = d0["T_w_tool0"][:2, 3]
    sock_p = d0["T_w_sock"][:2, 3]
    axes[1].plot(ood_path_world[:, 0], ood_path_world[:, 1], "o--", color="#e74c3c", ms=4.0, lw=2.2, label="World-Abs Policy (Pulled Back to Train Zone!)")
    axes[1].plot(ood_path_local[:, 0], ood_path_local[:, 1], "s-", color="#27ae60", ms=4.2, lw=2.6, label="Chunk-Local SE(3)+6D (Hits OOD Socket!)")
    axes[1].scatter([start_p[0]], [start_p[1]], s=90, color="#2980b9", zorder=6, label="OOD Initial Gripper")
    axes[1].scatter([sock_p[0]], [sock_p[1]], marker="*", s=240, color="#f1c40f", edgecolors="black", zorder=7, label="OOD Shifted Socket")
    axes[1].set_title("OOD Workspace Rollout: World-Abs vs Chunk-Relative SE(3)", fontsize=10.5)
    axes[1].set_xlabel("Tabletop World X (m)")
    axes[1].set_ylabel("Tabletop World Y (m)")
    axes[1].set_aspect("equal")
    axes[1].grid(True, ls="--", alpha=0.35)
    axes[1].legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    print("\n[3] 保存动作空间坐标选型与 OOD 刚体泛化对比图:")
    save_fig(fig, phase=9, filename="07_action_space_se3_generalization.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 既然“块起点局部系增量 (`T_{t0}^{-1} @ T_{t+i}`)”比单步增量 (`T_{t+i-1}^{-1} @ T_{t+i}`) 更好，它好在哪里？")
    print("A1: 如果预测每相邻两帧间的单步微小增量 `Δa_i`，执行 16 步需要连乘 16 次，微小的网络偏置会在块内积分漂移；")
    print("    而全部锚定在**当前块起点 `T_{t0}`**（UMI 标配），既有局部系刚体平移旋转不变性，又彻底消除了块内连乘累积误差！")
    print("\nQ2: 夹爪开合度 `gripper_width ∈ [0, 1]` 应该用 Mean/Std 高斯归一化，还是 Min/Max `[-1, 1]` 归一化？对于旋转列呢？")
    print("A2: 位置与夹爪维度推荐用 **第 1%/99% 分位数鲁棒 Min-Max 归一化到 `[-1, 1]`**；而 **6D 旋转向量的每个分量本身已天然处于")
    print("    单位圆 `[-1, 1]` 内**，工业最佳实践（如 Diffusion Policy / openpi）是对 6D 旋转列保持恒等映射（不强行按极差拉伸变形正交性）！")


if __name__ == "__main__":
    main()
