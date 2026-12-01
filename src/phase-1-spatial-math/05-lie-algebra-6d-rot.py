"""
05-lie-algebra-6d-rot.py
========================
Phase 1 - 第 5 讲：李代数 so(3) 指数/对数映射、流形优化与 PyTorch 6D 连续旋转表征实验

学习目标：
    1. 从零实现罗德里格斯指数映射 exp: so(3) -> SO(3) 与对数映射 log: SO(3) -> so(3)，
       严格处理 θ -> 0（泰勒展开防除零）与 θ -> π（对称部分提取旋转轴）两个奇异边界
    2. 掌握在切空间 so(3) 上迭代优化刚体姿态的标准范式 R <- exp([δφ]x) R，对比欧氏矩阵更新的破坏性
    3. 复现 Zhou et al. (CVPR 2019) 核心结论：用 PyTorch 训练同结构 MLP 从 2D 透视关键点回归 3D 旋转，
       定量对比欧拉角 (3D)、单位四元数 (4D)、6D 连续旋转表征 (6D) 的测地角误差收敛曲线与长尾误差

运行方式（仓库根目录）：
    ./venv/bin/python src/phase-1-spatial-math/05-lie-algebra-6d-rot.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.transforms import (
    is_rotation_matrix,
    matrix_to_rotation_6d,
    random_quat,
    quat_to_matrix,
    rodrigues_exp,
    rotation_6d_to_matrix,
    rotation_angle_between,
    skew,
    so3_log,
    vee,
)
from src.utils.viz_3d import save_fig
import matplotlib.pyplot as plt


# ============================================================================
# 第二部分辅助函数 A：从零实现李代数 exp / log（含完整边界条件处理）
# ============================================================================


def rodrigues_exp_scratch(phi: np.ndarray) -> np.ndarray:
    """
    从零实现李代数指数映射 exp([φ]x): R^3 -> SO(3)（罗德里格斯公式）：
        φ = θ * u,  θ = ||φ||
        - 当 θ < 1e-8 时，sin(θ)/θ ≈ 1 - θ^2/6, (1 - cos(θ))/θ^2 ≈ 1/2 - θ^2/24，避免除以 θ
        - 一般情况：R = I + sin(θ)[u]x + (1 - cos(θ))[u]x^2
    """
    phi = np.asarray(phi, dtype=float)
    theta = float(np.linalg.norm(phi))
    Phi_skew = skew(phi)
    if theta < 1e-8:
        t2 = theta * theta
        c1 = 1.0 - t2 / 6.0
        c2 = 0.5 - t2 / 24.0
        return np.eye(3) + c1 * Phi_skew + c2 * (Phi_skew @ Phi_skew)
    u = phi / theta
    K = skew(u)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def so3_log_scratch(R: np.ndarray) -> np.ndarray:
    """
    从零实现对数映射 log(R): SO(3) -> R^3，返回旋转向量 φ = θ * u (θ ∈ [0, π])：
        1. θ -> 0 边界：sin(θ) -> 0，利用 R - R^T ≈ 2[φ]x 直接取 vee(R - R^T) / 2
        2. θ -> π 边界：R - R^T -> 0（180° 旋转矩阵是对称阵 R = 2 u u^T - I），反对称项完全消失！
           改由对称部分 A = (R + I)/2 = u u^T 中最大对角元所在列稳健提取单位旋转轴 u
        3. 一般区间：φ = θ / (2 sin θ) * vee(R - R^T)
    """
    cos_theta = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(cos_theta))

    if theta < 1e-8:
        return 0.5 * vee(R - R.T)

    if np.pi - theta < 1e-4:
        # 精确对称消去恒等式：((R + R^T)/2 - cosθ I) / (1 - cosθ) == u u^T（彻底消去 sinθ [u]x 反对称干扰！）
        B = (0.5 * (R + R.T) - cos_theta * np.eye(3)) / (1.0 - cos_theta)
        k = int(np.argmax(np.diag(B)))
        u = B[:, k] / np.sqrt(max(float(B[k, k]), 1e-12))
        u = u / np.linalg.norm(u)
        # 当 θ 略小于 π 时，用微弱的反对称部分锁定轴的正负号
        asym = vee(R - R.T)
        if np.linalg.norm(asym) > 1e-12 and np.dot(u, asym) < 0.0:
            u = -u
        return theta * u

    return (theta / (2.0 * np.sin(theta))) * vee(R - R.T)


# ============================================================================
# 第二部分辅助函数 B：流形切空间迭代姿态优化 vs 欧氏梯度更新
# ============================================================================


def manifold_pointcloud_alignment(
    P_body: np.ndarray,
    R_init: np.ndarray,
    R_target: np.ndarray,
    lr: float = 0.35,
    steps: int = 45,
) -> tuple[list[float], list[float], list[float]]:
    """
    在 SO(3) 切空间上用黎曼梯度下降对齐三维刚体特征点集：
        目标损失 L(R) = 1/(2N) * sum_i ||R p_i - q_i||^2, 其中 q_i = R_target p_i
        左扰动 R <- exp([δφ]x) R 导出切空间虚拟力矩负梯度方向：
            τ = (1/N) * sum_i (R p_i) × q_i
    同时记录朴素欧氏矩阵相减 R <- R - lr * ∂L/∂R 偏离 SO(3) 的正交残差作为反例对比。
    """
    Q_target = (R_target @ P_body.T).T  # (N, 3)
    R_manifold = R_init.copy()
    R_euclid = R_init.copy()

    geo_err_deg_hist = []
    ortho_err_manifold_hist = []
    ortho_err_euclid_hist = []

    n_pts = len(P_body)
    for _ in range(steps):
        geo_err_deg_hist.append(np.degrees(rotation_angle_between(R_manifold, R_target)))
        ortho_err_manifold_hist.append(float(np.linalg.norm(R_manifold.T @ R_manifold - np.eye(3))))
        ortho_err_euclid_hist.append(float(np.linalg.norm(R_euclid.T @ R_euclid - np.eye(3))))

        # 1) 切空间更新：指数映射保证每一步严格留在 SO(3) 流形上
        P_curr = (R_manifold @ P_body.T).T
        torque_step = np.cross(P_curr, Q_target).mean(axis=0)
        R_manifold = rodrigues_exp_scratch(lr * torque_step) @ R_manifold

        # 2) 反例：朴素欧氏矩阵梯度更新 R <- R - lr * grad_R（第一步即脱离 SO(3)！）
        P_euc = (R_euclid @ P_body.T).T
        grad_euclid = ((P_euc - Q_target).T @ P_body) / n_pts
        R_euclid = R_euclid - lr * grad_euclid

    return geo_err_deg_hist, ortho_err_manifold_hist, ortho_err_euclid_hist


# ============================================================================
# 第二部分辅助函数 C：PyTorch 旋转表征可微解码器与对比实验
# ============================================================================


def euler_to_matrix_torch(rpy: torch.Tensor) -> torch.Tensor:
    """(..., 3) -> (..., 3, 3) 可微 Roll-Pitch-Yaw 解码器：R = Rz(yaw) @ Ry(pitch) @ Rx(roll)"""
    roll, pitch, yaw = rpy[..., 0], rpy[..., 1], rpy[..., 2]
    cr, sr = torch.cos(roll), torch.sin(roll)
    cp, sp = torch.cos(pitch), torch.sin(pitch)
    cy, sy = torch.cos(yaw), torch.sin(yaw)

    ones = torch.ones_like(roll)
    zeros = torch.zeros_like(roll)

    Rx = torch.stack(
        [
            torch.stack([ones, zeros, zeros], dim=-1),
            torch.stack([zeros, cr, -sr], dim=-1),
            torch.stack([zeros, sr, cr], dim=-1),
        ],
        dim=-2,
    )
    Ry = torch.stack(
        [
            torch.stack([cp, zeros, sp], dim=-1),
            torch.stack([zeros, ones, zeros], dim=-1),
            torch.stack([-sp, zeros, cp], dim=-1),
        ],
        dim=-2,
    )
    Rz = torch.stack(
        [
            torch.stack([cy, -sy, zeros], dim=-1),
            torch.stack([sy, cy, zeros], dim=-1),
            torch.stack([zeros, zeros, ones], dim=-1),
        ],
        dim=-2,
    )
    return Rz @ Ry @ Rx


def quat_to_matrix_torch(q_raw: torch.Tensor) -> torch.Tensor:
    """(..., 4) -> (..., 3, 3) 可微单位四元数 (wxyz) 解码器"""
    q = F.normalize(q_raw, dim=-1)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack(
        [
            torch.stack([r00, r01, r02], dim=-1),
            torch.stack([r10, r11, r12], dim=-1),
            torch.stack([r20, r21, r22], dim=-1),
        ],
        dim=-2,
    )


def sample_uniform_so3_torch(batch_size: int, generator: torch.Generator) -> torch.Tensor:
    """在 SO(3) 上均匀采样随机旋转矩阵 (B, 3, 3)（Shoemake 均匀单位四元数法）"""
    u = torch.rand((batch_size, 3), generator=generator)
    u1, u2, u3 = u[:, 0], u[:, 1], u[:, 2]
    two_pi = 2.0 * np.pi
    q_wxyz = torch.stack(
        [
            torch.sqrt(u1) * torch.cos(two_pi * u3),
            torch.sqrt(1.0 - u1) * torch.sin(two_pi * u2),
            torch.sqrt(1.0 - u1) * torch.cos(two_pi * u2),
            torch.sqrt(u1) * torch.sin(two_pi * u3),
        ],
        dim=-1,
    )
    return quat_to_matrix_torch(q_wxyz)


def geodesic_error_deg_torch(R_pred: torch.Tensor, R_gt: torch.Tensor) -> torch.Tensor:
    """计算批量旋转矩阵之间的真实测地角误差（单位：度）"""
    R_rel = torch.matmul(R_pred.transpose(-1, -2), R_gt)
    trace = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_val = torch.clamp((trace - 1.0) * 0.5, -1.0 + 1e-6, 1.0 - 1e-6)
    return torch.rad2deg(torch.acos(cos_val))


class PoseRegressionMLP(nn.Module):
    """完全同结构的轻量 MLP：仅最后一层输出维度因旋转表征不同而为 3 / 4 / 6"""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_pytorch_6d_benchmark() -> tuple[np.ndarray, dict[str, list[float]], dict[str, np.ndarray]]:
    """
    实验设计（非线性 2D 关键点 -> 3D 物体姿态估计，覆盖整个 SO(3)）：
        将一个非对称刚体的 4 个 3D 关键点置于相机前方 z0=2.5m 处，施加任意旋转 R_gt ∈ SO(3)，
        经针孔透视投影得到 8 维 2D 归一化图像坐标 x = [X_i/Z_i, Y_i/Z_i] ∈ R^8。
        用完全相同的矩阵 L2 损失 ||R_pred - R_gt||_F^2 训练三个同结构 MLP，消除损失函数差异，
        纯粹检验输出表征空间 (Euler 3D vs Quaternion 4D vs 6D) 的拓扑连续性对网络拟合的影响！
    """
    torch.manual_seed(42)
    gen = torch.Generator().manual_seed(42)

    # 4 个不共面的非对称刚体局部关键点 (4, 3)
    landmarks_3d = torch.tensor(
        [
            [0.35, 0.00, 0.00],
            [-0.15, 0.30, 0.05],
            [-0.10, -0.22, 0.28],
            [0.08, 0.12, -0.32],
        ],
        dtype=torch.float32,
    )
    cam_offset = torch.tensor([0.0, 0.0, 2.5], dtype=torch.float32)

    def project_keypoints(R_batch: torch.Tensor) -> torch.Tensor:
        # R_batch: (B, 3, 3) -> pts_cam: (B, 4, 3) -> 2D perspective: (B, 8)
        pts_cam = torch.matmul(landmarks_3d.unsqueeze(0), R_batch.transpose(-1, -2)) + cam_offset
        uv = pts_cam[..., :2] / pts_cam[..., 2:3]
        return uv.reshape(R_batch.shape[0], -1)

    # 固定 1000 个均匀分布于 SO(3) 的独立测试样本
    R_test = sample_uniform_so3_torch(1000, gen)
    x_test = project_keypoints(R_test)

    decoders = {
        "Euler (3D)": (3, euler_to_matrix_torch),
        "Quaternion (4D)": (4, quat_to_matrix_torch),
        "6D Continuous": (6, rotation_6d_to_matrix),
    }

    models: dict[str, nn.Module] = {}
    optimizers: dict[str, torch.optim.Optimizer] = {}
    for name, (out_dim, _) in decoders.items():
        torch.manual_seed(100)  # 保证主干初始化分布一致
        m = PoseRegressionMLP(in_dim=8, out_dim=out_dim, hidden_dim=128)
        models[name] = m
        optimizers[name] = torch.optim.Adam(m.parameters(), lr=3e-3)

    num_steps = 800
    batch_size = 256
    eval_every = 20
    eval_steps = []
    history_mean_deg: dict[str, list[float]] = {k: [] for k in decoders}

    for step in range(1, num_steps + 1):
        R_batch = sample_uniform_so3_torch(batch_size, gen)
        x_batch = project_keypoints(R_batch)

        for name, (_, decode_fn) in decoders.items():
            opt = optimizers[name]
            opt.zero_grad()
            raw_out = models[name](x_batch)
            R_pred = decode_fn(raw_out)
            loss = ((R_pred - R_batch) ** 2).sum(dim=(-1, -2)).mean()
            loss.backward()
            opt.step()

        if step == 1 or step % eval_every == 0:
            eval_steps.append(step)
            with torch.no_grad():
                for name, (_, decode_fn) in decoders.items():
                    R_pred_test = decode_fn(models[name](x_test))
                    errs = geodesic_error_deg_torch(R_pred_test, R_test)
                    history_mean_deg[name].append(float(errs.mean().item()))

    final_test_errors: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, (_, decode_fn) in decoders.items():
            R_pred_test = decode_fn(models[name](x_test))
            final_test_errors[name] = geodesic_error_deg_torch(R_pred_test, R_test).numpy()

    return np.array(eval_steps), history_mean_deg, final_test_errors


# ============================================================================
# 主流程：四段式教学演示
# ============================================================================


def main() -> None:
    print("=" * 72)
    print("Phase 1 - 05：李代数 so(3)、流形切空间优化与 PyTorch 6D 连续旋转表征")
    print("=" * 72)

    # ------------------------------------------------------------------------
    # ① 概念引入
    # ------------------------------------------------------------------------
    print("\n【一、概念引入】")
    print("  1) SO(3) 是弯曲流形，不能直接做矩阵加减；李代数 so(3) 是单位元处的平坦切空间，")
    print("     通过 exp / log 映射搭起“流形乘法 <-> 切空间向量加减”的桥梁。")
    print("  2) 神经网络预测旋转时，任何 ≤4 维表征（欧拉角、轴角、四元数）在拓扑上都存在不连续割迹；")
    print("     6D 表征（旋转矩阵前两列 + Gram-Schmidt 正交化）实现了全局连续可微映射。")

    # ------------------------------------------------------------------------
    # ② 从零实现与数值断言验证
    # ------------------------------------------------------------------------
    print("\n【二、从零实现与数值断言验证】")

    # 2.1 严格验证 exp / log 在常规区间及 θ -> 0、θ -> π 两个边界处的数值稳定性
    rng = np.random.default_rng(2026)

    # (a) 常规随机旋转向量互逆验证
    for _ in range(25):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        angle = rng.uniform(0.05, 3.05)
        phi = axis * angle
        R = rodrigues_exp_scratch(phi)
        phi_rec = so3_log_scratch(R)
        assert is_rotation_matrix(R, tol=1e-12)
        assert np.allclose(R, rodrigues_exp(phi), atol=1e-12)
        assert np.allclose(phi_rec, phi, atol=1e-10)
        assert np.allclose(phi_rec, so3_log(R), atol=1e-10)

    # (b) 极小角边界 θ -> 0（验证泰勒展开无 NaN 且高精度还原）
    for tiny_theta in [0.0, 1e-12, 1e-9, 1e-7]:
        phi_tiny = np.array([0.6, -0.8, 0.0]) * tiny_theta
        R_tiny = rodrigues_exp_scratch(phi_tiny)
        phi_tiny_rec = so3_log_scratch(R_tiny)
        assert not np.any(np.isnan(R_tiny)) and not np.any(np.isnan(phi_tiny_rec))
        assert np.allclose(phi_tiny_rec, phi_tiny, atol=1e-12)

    # (c) 半圈奇异边界 θ -> π（此时 R = R^T，反对称部分 R - R^T = 0，朴素公式必崩溃！）
    axes_pi = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, -2.0, 3.0]) / np.sqrt(14.0),
    ]
    for u_ax in axes_pi:
        for near_pi in [np.pi - 1e-6, np.pi]:
            R_pi = rodrigues_exp_scratch(u_ax * near_pi)
            phi_pi_rec = so3_log_scratch(R_pi)
            R_pi_rebuilt = rodrigues_exp_scratch(phi_pi_rec)
            assert not np.any(np.isnan(phi_pi_rec)), "θ=π 处对数映射绝不能产生 NaN！"
            # 注意 θ=π 时 +π*u 与 -π*u 代表同一个旋转，验证还原回的旋转矩阵测地误差为 0
            assert rotation_angle_between(R_pi, R_pi_rebuilt) < 1e-7

    print("  1) so(3) 指数/对数映射验证通过：常规区间、θ->0 (1e-12 rad) 与 θ->π (180°) 零 NaN 高精度闭环")

    # 2.2 流形切空间迭代姿态优化验证
    P_body = np.array(
        [
            [0.4, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.0, 0.0, 0.3],
            [-0.3, -0.2, 0.4],
        ]
    )
    R_init = rodrigues_exp_scratch(np.array([-0.8, 1.5, -1.2]))  # 初始相差 > 120°
    R_target = rodrigues_exp_scratch(np.array([0.5, -0.4, 0.9]))
    geo_errs, ortho_manifold, ortho_euclid = manifold_pointcloud_alignment(
        P_body, R_init, R_target, lr=2.8, steps=120
    )

    assert geo_errs[0] > 100.0 and geo_errs[-1] < 1e-3, f"切空间优化未收敛，末态误差 {geo_errs[-1]}°"
    assert max(ortho_manifold) < 1e-12, "切空间指数更新在每一步都必须严格保持在 SO(3) 上！"
    assert ortho_euclid[1] > 1e-2, "朴素欧氏矩阵相减在第一步就破坏了正交约束 R^T R = I！"
    print(
        f"  2) 流形切空间优化验证通过：姿态误差从 {geo_errs[0]:.1f}° 收敛至 {geo_errs[-1]:.5f}°，"
        f"全程正交残差 < {max(ortho_manifold):.1e} (欧氏矩阵更新首步即漂移 {ortho_euclid[1]:.3f})"
    )

    # 2.3 验证 6D 正交化互逆性质 & 运行 PyTorch 三种旋转表征回归对比实验
    R_sample_t = torch.tensor(quat_to_matrix(random_quat(rng)), dtype=torch.float32).unsqueeze(0)
    d6 = matrix_to_rotation_6d(R_sample_t)
    R_from_d6 = rotation_6d_to_matrix(d6)
    assert torch.allclose(R_sample_t, R_from_d6, atol=1e-6)

    print("  3) 正在运行 PyTorch 旋转表征对比实验 (800 steps, 1000 Uniform SO(3) 测试集)...")
    eval_steps, history_mean_deg, final_test_errors = run_pytorch_6d_benchmark()

    mean_euler = float(np.mean(final_test_errors["Euler (3D)"]))
    mean_quat = float(np.mean(final_test_errors["Quaternion (4D)"]))
    mean_6d = float(np.mean(final_test_errors["6D Continuous"]))

    p95_euler = float(np.percentile(final_test_errors["Euler (3D)"], 95))
    p95_quat = float(np.percentile(final_test_errors["Quaternion (4D)"], 95))
    p95_6d = float(np.percentile(final_test_errors["6D Continuous"], 95))

    max_euler = float(np.max(final_test_errors["Euler (3D)"]))
    max_quat = float(np.max(final_test_errors["Quaternion (4D)"]))
    max_6d = float(np.max(final_test_errors["6D Continuous"]))

    assert mean_6d < mean_quat and mean_6d < mean_euler, "6D 连续表征平均测地误差必须显著低于四元数与欧拉角！"
    assert p95_6d < p95_quat and p95_6d < p95_euler, "6D 表征长尾 P95 误差必须显著低于不连续表征！"

    print("\n     ┌──────────────────┬────────────┬────────────┬────────────┐")
    print("     │ 旋转输出表征     │ 平均误差   │ P95 误差   │ 最大误差   │")
    print("     ├──────────────────┼────────────┼────────────┼────────────┤")
    print(f"     │ Euler (3D)       │ {mean_euler:8.2f}°  │ {p95_euler:8.2f}°  │ {max_euler:8.2f}°  │")
    print(f"     │ Quaternion (4D)  │ {mean_quat:8.2f}°  │ {p95_quat:8.2f}°  │ {max_quat:8.2f}°  │")
    print(f"     │ 6D Continuous    │ {mean_6d:8.2f}°  │ {p95_6d:8.2f}°  │ {max_6d:8.2f}°  │")
    print("     └──────────────────┴────────────┴────────────┴────────────┘")

    # ------------------------------------------------------------------------
    # ③ 无头可视化保存至 outputs/phase-1/
    # ------------------------------------------------------------------------
    print("\n【三、生成可视化对比图表】")
    fig = plt.figure(figsize=(16.2, 5.2))

    # 子图 1：流形切空间优化收敛曲线与正交残差对比
    ax1 = fig.add_subplot(131)
    iters = np.arange(len(geo_errs))
    ax1.semilogy(iters, geo_errs, color="#2980b9", lw=2.3, label="Manifold Geodesic Error (deg)")
    ax1.semilogy(
        iters,
        np.maximum(ortho_euclid, 1e-16),
        color="#e74c3c",
        lw=1.8,
        ls="--",
        label="Euclidean Step ||R^T R - I||_F (Broken!)",
    )
    ax1.semilogy(
        iters,
        np.maximum(ortho_manifold, 1e-16),
        color="#27ae60",
        lw=1.8,
        ls=":",
        label="Manifold Step ||R^T R - I||_F (~1e-15)",
    )
    ax1.set_title("Tangent-Space Optimization on SO(3)", fontsize=10.8)
    ax1.set_xlabel("Iteration k")
    ax1.set_ylabel("Error / Residual (log scale)")
    ax1.grid(True, which="both", ls="--", alpha=0.35)
    ax1.legend(loc="center right", fontsize=7.8)

    # 子图 2：PyTorch 训练期间测试集平均测地误差收敛曲线
    ax2 = fig.add_subplot(132)
    palette = {
        "Euler (3D)": "#e74c3c",
        "Quaternion (4D)": "#f39c12",
        "6D Continuous": "#27ae60",
    }
    for name, curve in history_mean_deg.items():
        ax2.semilogy(eval_steps, curve, color=palette[name], lw=2.3, label=name)
    ax2.set_title("PyTorch MLP Convergence: Mean Geodesic Error", fontsize=10.8)
    ax2.set_xlabel("Training Step")
    ax2.set_ylabel("Test Mean Geodesic Error (deg, log scale)")
    ax2.grid(True, which="both", ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.8)

    # 子图 3：测试集误差分位数对比（凸显不连续表征在边界处的长尾尖峰）
    ax3 = fig.add_subplot(133)
    metrics_labels = ["Mean", "Median", "95th Pct", "Max"]
    x_pos = np.arange(len(metrics_labels))
    width = 0.25
    for idx, (name, col) in enumerate(palette.items()):
        arr = final_test_errors[name]
        vals = [np.mean(arr), np.median(arr), np.percentile(arr, 95), np.max(arr)]
        ax3.bar(x_pos + (idx - 1) * width, vals, width=width, color=col, alpha=0.9, label=name)
    ax3.set_yscale("log")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(metrics_labels)
    ax3.set_title("Test Error Distribution & Discontinuity Tail", fontsize=10.8)
    ax3.set_ylabel("Geodesic Error (deg, log scale)")
    ax3.grid(True, axis="y", which="both", ls="--", alpha=0.35)
    ax3.legend(loc="upper left", fontsize=8.2)

    fig.suptitle("Phase 1 - 05: Lie Algebra so(3) & Neural Rotation Representations (Zhou et al.)", fontsize=13, fontweight="bold")
    save_fig(fig, 1, "05_lie_optimization_and_6d_rotation.png")

    # ------------------------------------------------------------------------
    # ④ 练习与思考题（含详细参考答案）
    # ------------------------------------------------------------------------
    print("\n【四、练习与思考题（见源码末尾详细解答）】")
    print("  思考题 1：为什么当旋转角 θ = π 时，so3_log 不能再用 R - R^T 提取旋转轴，而必须改用 R + I？")
    print("  思考题 2：在 PyTorch 实验中我们用了双倍覆盖不敏感的矩阵损失 ||R(q) - R_gt||_F^2，为什么四元数最大误差依然接近 180°？")
    print("  思考题 3：既然旋转矩阵有 9 个数，为什么网络不直接输出 9D 用 SVD 投影，而更偏爱 6D Gram-Schmidt？")
    print("=" * 72)


# ============================================================================
# 练习与思考题参考答案
# ============================================================================
#
# 【思考题 1 参考答案】
#   由罗德里格斯公式：R = I + sin(θ)[u]x + (1 - cos(θ))[u]x^2。
#   当 θ = π 时，sin(π) = 0 且 cos(π) = -1，公式退化为：
#       R(π) = I + 2 [u]x^2 = I + 2 (u u^T - I) = 2 u u^T - I
#   这是一个**实对称矩阵**（R = R^T），因此反对称部分 R - R^T 恒等于零矩阵，轴信息在反对称部中完全湮灭！
#   反之，R(π) + I = 2 u u^T 的每一列都是旋转轴 u 的标量倍，选取最大对角元对应列除以对角元平方根即可无奇异恢复 u。
#
# 【思考题 2 参考答案】
#   这正是 Zhou et al. (CVPR 2019) 最深刻的拓扑结论：问题不在损失函数，而在**编码器映射本身的不连续性**！
#   MLP 是一个从输入空间（与 SO(3) 同胚）到 R^4 的**连续函数**。然而投影 π: S^3 -> SO(3) 是非平凡双叶覆盖，
#   代数拓扑定理指出它**不存在全局连续截面 (Global Continuous Section)**。
#   无论损失函数如何设计，连续的 MLP 在跨越 SO(3) 某条闭合割迹（对应 +q 与 -q 分界处）时，
#   其输出必须连续穿过两者之间（甚至穿越原点附近再被归一化），导致割迹附近的测试样本必然出现高达 90°~180° 的长尾预测尖峰！
#
# 【思考题 3 参考答案】
#   9D + SVD 投影（Romero / Levinson et al., NeurIPS 2020）同样是全局连续的，在高精度视觉位姿估计中也很常用。
#   但在策略动作输出（如 Diffusion Policy / ACT）中，6D Gram-Schmidt 更流行有两大工程原因：
#   1) 参数更紧凑：单步双臂动作少预测 6 个冗余维度，降低扩散模型去噪空间维度；
#   2) 算子纯代数、无特征分解开销：Gram-Schmidt 仅由向量归一化、点积和叉积构成，反向传播梯度极其平滑轻量，
#      无需调用 batched SVD（SVD 在两个奇异值接近相等时反向传播梯度还可能出现数值不稳定）。
# ============================================================================


if __name__ == "__main__":
    main()
