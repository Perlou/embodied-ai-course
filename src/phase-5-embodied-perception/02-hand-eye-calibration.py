r"""
02 - 手眼标定方程 AX = XB 完全求解：Eye-in-Hand、Eye-to-Hand 与退化运动诊断
================================================================================

概念引入：
    相机看懂了 `{cam}` 系，机械臂只认 `{base}` 系，连接二者的生死枢纽就是**手眼标定 $AX = XB$**：
      • **眼在手上 (`Eye-in-Hand`, 腕部相机)**：待求 $X = {}^{ee}T_{cam}$，标定板静置桌面：
            $A_{ij} = ({}^{base}T_{ee}^{(j)})^{-1} {}^{base}T_{ee}^{(i)}, \qquad B_{ij} = {}^{cam}T_{tag}^{(j)} ({}^{cam}T_{tag}^{(i)})^{-1}$
      • **眼在手外 (`Eye-to-Hand`, 全局支架相机)**：待求 $X = {}^{base}T_{cam}$，标定板固连在机械臂末端：
            只需将输入的机械臂位姿**求逆**替换为 ${}^{ee}T_{base} = ({}^{base}T_{ee})^{-1}$，即可复用完全同一套 $AX = XB$ 求解器！

    本脚本从零实现基于**李代数轴角对准 SVD + 线性最小二乘平移 + SE(3) 非线性精修**的工业级 $AX = XB$ 求解器，
    并通过对照实验直观证明：**为什么纯平移或单轴旋转采集会让手眼标定彻底秩亏崩溃！**
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
from scipy.optimize import least_squares

from src.utils.transforms import (
    inv_se3,
    make_se3,
    orthonormalize,
    quat_to_matrix,
    random_quat,
    rodrigues_exp,
    rotation_angle_between,
    se3_log,
    so3_log,
)
from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：从零实现工业级 AX = XB 手眼标定求解器 (Park-Martin SVD + 非线性精修)
# ============================================================================


def solve_ax_xb_park_martin(A_list: list[np.ndarray], B_list: list[np.ndarray], refine: bool = True) -> tuple[np.ndarray, float]:
    """
    求解多组相对运动方程 A_k X = X B_k (X ∈ SE(3))：
      第一步 (Park & Martin 李代数闭式解)：
          由 R_A R_X = R_X R_B 知旋转向量满足 log(R_A) = R_X log(R_B)！
          构造外积矩阵 M = sum_k α_k β_k^T，经 SVD 正交投影一键求得最优旋转 R_X！
      第二步 (Tsai-Lenz 线性最小二乘求平移)：
          堆叠线性方程组 (R_{A,k} - I_3) t_X = R_X t_{B,k} - t_{A,k}，同时返回矩阵最小奇异值 σ_min 用于退化运动诊断！
      第三步 (可选 SE(3) 流形非线性最小二乘联合微调)：消除实测噪声下旋转残差对平移的耦合放大。
    """
    M_cov = np.zeros((3, 3), dtype=np.float64)
    for A, B in zip(A_list, B_list):
        alpha = so3_log(A[:3, :3])
        beta = so3_log(B[:3, :3])
        M_cov += np.outer(alpha, beta)

    R_x = orthonormalize(M_cov)

    lhs_rows, rhs_rows = [], []
    for A, B in zip(A_list, B_list):
        lhs_rows.append(A[:3, :3] - np.eye(3))
        rhs_rows.append(R_x @ B[:3, 3] - A[:3, 3])
    L_mat = np.vstack(lhs_rows)
    r_vec = np.concatenate(rhs_rows)

    min_sv_trans = float(np.linalg.svd(L_mat, compute_uv=False)[-1])
    t_x, _, _, _ = np.linalg.lstsq(L_mat, r_vec, rcond=None)
    X_init = make_se3(R_x, t_x)

    if not refine or min_sv_trans < 1e-5:
        return X_init, min_sv_trans

    # 在 SE(3) 李代数切空间参数化 X(ξ) = exp([δφ]x) R_0, t_0 + δt 联合最小化全姿态残差 log((A_k X)^-1 (X B_k))
    def residual_fn(params: np.ndarray) -> np.ndarray:
        dphi, dt = params[:3], params[3:]
        X_cand = make_se3(rodrigues_exp(dphi) @ R_x, t_x + dt)
        res = []
        for A, B in zip(A_list, B_list):
            err6 = se3_log(inv_se3(A @ X_cand) @ (X_cand @ B))
            res.append(err6)
        return np.concatenate(res)

    opt = least_squares(residual_fn, x0=np.zeros(6), method="lm")
    X_opt = make_se3(rodrigues_exp(opt.x[:3]) @ R_x, t_x + opt.x[3:])
    return X_opt, min_sv_trans


def build_motion_pairs(
    T_base_ee_samples: list[np.ndarray], T_cam_tag_samples: list[np.ndarray], mode: str = "eye_in_hand"
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    将 N 组绝对采样位姿配对构造相对运动序列 (A_ij, B_ij)：
      - `eye_in_hand`: A_ij = (T_base_ee[j])^-1 @ T_base_ee[i],  X = T_ee_cam
      - `eye_to_hand`: A_ij = T_base_ee[j] @ (T_base_ee[i])^-1,  X = T_base_cam（等价于对输入 T_base_ee 先取逆！）
    """
    n = len(T_base_ee_samples)
    A_list, B_list = [], []
    for i in range(n):
        for j in range(i + 1, n):
            if mode == "eye_in_hand":
                A_ij = inv_se3(T_base_ee_samples[j]) @ T_base_ee_samples[i]
            elif mode == "eye_to_hand":
                A_ij = T_base_ee_samples[j] @ inv_se3(T_base_ee_samples[i])
            else:
                raise ValueError(f"Unknown calibration mode: {mode}")
            B_ij = T_cam_tag_samples[j] @ inv_se3(T_cam_tag_samples[i])
            A_list.append(A_ij)
            B_list.append(B_ij)
    return A_list, B_list


def add_measurement_noise(T: np.ndarray, rng: np.random.Generator, pos_std_m: float = 0.0006, rot_std_rad: float = 0.0015) -> np.ndarray:
    """模拟真实 ChArUco 视觉 PnP 检测的亚毫米位置噪声与 ~0.08° 姿态角噪声"""
    dR = rodrigues_exp(rng.normal(scale=rot_std_rad, size=3))
    dt = rng.normal(scale=pos_std_m, size=3)
    return make_se3(T[:3, :3] @ dR, T[:3, 3] + dt)


def main() -> None:
    print("=" * 78)
    print("Phase 5 - 02: 手眼标定 AX = XB 实战 —— Eye-in-Hand / Eye-to-Hand 与退化运动剖析")
    print("=" * 78)

    rng = np.random.default_rng(2026)

    # 1. 实验一：眼在手上 (Eye-in-Hand) 带真实传感器噪声的 18 姿态标定
    X_eih_gt = make_se3(rodrigues_exp(np.array([0.12, -0.35, 1.52])), np.array([0.048, -0.032, 0.065]))
    T_base_tag_const = make_se3(rodrigues_exp(np.array([0.0, 0.0, 0.25])), np.array([0.52, 0.05, 0.0]))

    ee_poses_eih, cam_tag_eih = [], []
    for _ in range(18):
        R_ee = quat_to_matrix(random_quat(rng))
        p_ee = rng.uniform([0.30, -0.25, 0.25], [0.65, 0.25, 0.55])
        T_be = make_se3(R_ee, p_ee)
        # 物理真值闭环: ^base T_ee · X · ^cam T_tag = ^base T_tag  =>  ^cam T_tag = (T_be · X)^-1 · T_base_tag
        T_ct_clean = inv_se3(T_be @ X_eih_gt) @ T_base_tag_const
        ee_poses_eih.append(T_be)
        cam_tag_eih.append(add_measurement_noise(T_ct_clean, rng))

    A_eih, B_eih = build_motion_pairs(ee_poses_eih, cam_tag_eih, mode="eye_in_hand")
    X_eih_est, sv_eih = solve_ax_xb_park_martin(A_eih, B_eih, refine=True)

    err_eih_mm = float(np.linalg.norm(X_eih_est[:3, 3] - X_eih_gt[:3, 3]) * 1000.0)
    err_eih_deg = float(np.degrees(rotation_angle_between(X_eih_est[:3, :3], X_eih_gt[:3, :3])))
    assert err_eih_mm < 1.0 and err_eih_deg < 0.15

    print("\n[1] 眼在手上 (`Eye-in-Hand`, 待求 X = ^ee T_cam, 含 PnP 测量噪声):")
    print(f"  ✓ 真值平移 t_X = {np.round(X_eih_gt[:3, 3]*1000, 2)} mm  |  标定结果 = {np.round(X_eih_est[:3, 3]*1000, 2)} mm")
    print(f"  ✓ 平移标定误差 = **{err_eih_mm:.3f} mm** (< 1 mm) | 旋转误差 = **{err_eih_deg:.4f}°** | 激励奇异值 σ_min = {sv_eih:.2f}")

    # 2. 实验二：眼在手外 (`Eye-to-Hand`) 标定全局支架相机位姿 X = ^base T_cam
    X_eth_gt = make_se3(rodrigues_exp(np.array([-2.15, 0.85, -0.45])), np.array([0.82, -0.42, 0.68]))
    T_ee_tag_const = make_se3(rodrigues_exp(np.array([0.05, -0.08, 0.0])), np.array([0.0, 0.0, 0.095]))

    ee_poses_eth, cam_tag_eth = [], []
    for _ in range(18):
        T_be = make_se3(quat_to_matrix(random_quat(rng)), rng.uniform([0.28, -0.22, 0.18], [0.60, 0.22, 0.48]))
        # 物理真值闭环: ^base T_ee · ^ee T_tag = X · ^cam T_tag  =>  ^cam T_tag = X^-1 · T_be · T_ee_tag
        T_ct_clean = inv_se3(X_eth_gt) @ T_be @ T_ee_tag_const
        ee_poses_eth.append(T_be)
        cam_tag_eth.append(add_measurement_noise(T_ct_clean, rng))

    A_eth, B_eth = build_motion_pairs(ee_poses_eth, cam_tag_eth, mode="eye_to_hand")
    X_eth_est, sv_eth = solve_ax_xb_park_martin(A_eth, B_eth, refine=True)

    err_eth_mm = float(np.linalg.norm(X_eth_est[:3, 3] - X_eth_gt[:3, 3]) * 1000.0)
    err_eth_deg = float(np.degrees(rotation_angle_between(X_eth_est[:3, :3], X_eth_gt[:3, :3])))
    assert err_eth_mm < 1.5 and err_eth_deg < 0.15
    print("\n[2] 眼在手外 (`Eye-to-Hand`, 待求 X = ^base T_cam, 验证机械臂位姿求逆对偶公式):")
    print(f"  ✓ 真值相机位置 = {np.round(X_eth_gt[:3, 3], 4)} m  |  标定结果 = {np.round(X_eth_est[:3, 3], 4)} m")
    print(f"  ✓ 平移标定误差 = **{err_eth_mm:.3f} mm** | 旋转误差 = **{err_eth_deg:.4f}°** | 激励奇异值 σ_min = {sv_eth:.2f}")

    # 3. 实验三（高频踩坑实证）：对比「纯平移采样」、「单轴旋转采样」与「三轴充分激励采样」的误差爆炸现象！
    protocols = {}
    for label, mode_kind in [
        ("1. Pure Translation (R_A = I)", "pure_trans"),
        ("2. Single-Axis Yaw Only", "single_axis"),
        ("3. Multi-Axis Diverse Poses", "multi_axis"),
    ]:
        ee_p, ct_p = [], []
        R_fixed = rodrigues_exp(np.array([3.1, 0.0, 0.0]))
        for k in range(15):
            if mode_kind == "pure_trans":
                R_k = R_fixed
            elif mode_kind == "single_axis":
                R_k = rodrigues_exp(np.array([0.0, 0.0, 0.25 * k])) @ R_fixed  # 仅绕单一 Z 轴旋转！
            else:
                R_k = quat_to_matrix(random_quat(rng))
            T_be = make_se3(R_k, rng.uniform([0.3, -0.2, 0.2], [0.6, 0.2, 0.5]))
            T_ct = add_measurement_noise(inv_se3(T_be @ X_eih_gt) @ T_base_tag_const, rng)
            ee_p.append(T_be)
            ct_p.append(T_ct)
        A_p, B_p = build_motion_pairs(ee_p, ct_p, mode="eye_in_hand")
        X_p, sv_p = solve_ax_xb_park_martin(A_p, B_p, refine=False)
        t_err_mm = float(np.linalg.norm(X_p[:3, 3] - X_eih_gt[:3, 3]) * 1000.0)
        protocols[label] = (sv_p, t_err_mm)

    assert protocols["1. Pure Translation (R_A = I)"][0] < 1e-12
    assert protocols["2. Single-Axis Yaw Only"][1] > 20.0 * protocols["3. Multi-Axis Diverse Poses"][1]
    print("\n[3] 标定采样运动激励充分性对照实验:")
    for lbl, (sv_val, e_mm) in protocols.items():
        print(f"  • {lbl:<30} | 平移矩阵最小奇异值 σ_min = {sv_val:8.4f} | 外参平移误差 = {e_mm:7.2f} mm")

    # 4. 可视化：左图采样姿态数量 N 对标定误差的收敛曲线，右图三种采样协议的秩退化误差对比
    sample_counts = [4, 6, 9, 12, 15, 18]
    conv_mm = []
    for cnt in sample_counts:
        A_sub, B_sub = build_motion_pairs(ee_poses_eih[:cnt], cam_tag_eih[:cnt], mode="eye_in_hand")
        X_sub, _ = solve_ax_xb_park_martin(A_sub, B_sub, refine=True)
        conv_mm.append(float(np.linalg.norm(X_sub[:3, 3] - X_eih_gt[:3, 3]) * 1000.0))

    fig = plt.figure(figsize=(14.4, 5.1))

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.plot(sample_counts, conv_mm, "o-", color="#27ae60", lw=2.4, ms=6, label="Eye-in-Hand Translation Error (mm)")
    ax1.axhline(1.0, color="#2980b9", ls="--", lw=1.4, label="1.0 mm Industrial Target")
    ax1.set_title("Hand-Eye Calibration Accuracy vs Number of Diverse Poses", fontsize=10.6)
    ax1.set_xlabel("Number of Captured Calibration Poses")
    ax1.set_ylabel("Extrinsic Translation Error ||t_est - t_gt|| (mm)")
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.5)

    ax2 = fig.add_subplot(1, 2, 2)
    names = ["Pure Translation\n(Rank 0!)", "Single-Axis Yaw\n(Rank 2 Degenerate!)", "Multi-Axis Diverse\n(Full Rank 3)"]
    errs = [p[1] for p in protocols.values()]
    bars = ax2.bar(names, errs, color=["#c0392b", "#e67e22", "#27ae60"], width=0.52, alpha=0.9)
    ax2.set_yscale("log")
    for b, val in zip(bars, errs):
        ax2.text(b.get_x() + b.get_width() / 2, val * 1.18, f"{val:.2f} mm", ha="center", fontsize=9, fontweight="bold")
    ax2.set_ylim(0.05, max(errs) * 4.0)
    ax2.set_title("Why Motion Excitation Matters in AX = XB (Log Error)", fontsize=10.6)
    ax2.set_ylabel("Calibration Translation Error (mm, log scale)")
    ax2.grid(True, axis="y", which="both", ls="--", alpha=0.35)

    fig.tight_layout()
    print("\n[4] 保存手眼标定精度收敛与退化激励对比图:")
    save_fig(fig, phase=5, filename="02_hand_eye_calibration_ax_xb.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 在真机标定完拿到外参 X 后，不跑复杂视觉抓取算法，如何用最土但最可靠的物理方法验收标定准不准？")
    print("A1: 「针尖点触一致性测试 (Touch Test)」：在标定板原点角点放一枚视觉可见特征点，算出其基座坐标 p_base；")
    print("    再让机械臂换 3 种截然不同的手腕姿态驱动标定尖探针缓慢去轻触 p_base——若针尖都能落在 1~2mm 圆内，标定即百分百可靠！")
    print("\nQ2: 为什么单轴旋转（比如只转动机械臂第 6 轴法兰盘）会导致沿该转轴方向的平移分量彻底算不准？")
    print("A2: 设所有运动都绕单位轴 u 旋转，则 (R_A - I) u == 0！这意味着线性方程 (R_A - I) t_X = ... 的零空间恰好张成 u，")
    print("    相机沿着转轴 u 前后移动 10 厘米对等式左端毫无影响，最小二乘解在该方向完全由测量噪声随机决定！")


if __name__ == "__main__":
    main()
