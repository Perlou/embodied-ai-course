"""
刚体变换工具库 (Rigid-Body Transforms)
======================================

约定（全课程统一）：
    - 右手坐标系，SI 单位（米、弧度）
    - 四元数统一使用 **wxyz** 顺序（与 MuJoCo 一致），标量在前
      与 SciPy / ROS (xyzw) 交互时请显式调用 `wxyz_to_xyzw` / `xyzw_to_wxyz`
    - 旋转矩阵 R_ab 的第 i 列 = 坐标系 b 的第 i 根轴在坐标系 a 中的表示
    - 齐次变换 T_ab ∈ SE(3)：把 b 系下的点变换到 a 系，p_a = T_ab @ p_b
    - 欧拉角默认为 'xyz' 外旋 (Roll-Pitch-Yaw)：R = Rz(yaw) @ Ry(pitch) @ Rx(roll)

NumPy 函数处理单个对象；PyTorch 函数（6D 旋转相关）支持任意 batch 维度。
"""

from __future__ import annotations

import numpy as np

_EPS = 1e-9


# ============================================================================
# 基础：反对称矩阵、基本旋转
# ============================================================================


def skew(v: np.ndarray) -> np.ndarray:
    """向量 -> 反对称矩阵 [v]x，满足 skew(v) @ u == np.cross(v, u)"""
    x, y, z = np.asarray(v, dtype=float)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def vee(S: np.ndarray) -> np.ndarray:
    """反对称矩阵 -> 向量（skew 的逆运算）"""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def rot_x(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def is_rotation_matrix(R: np.ndarray, tol: float = 1e-6) -> bool:
    """检查 R 是否属于 SO(3)：R^T R = I 且 det(R) = +1"""
    R = np.asarray(R)
    if R.shape != (3, 3):
        return False
    ortho = np.allclose(R.T @ R, np.eye(3), atol=tol)
    return bool(ortho and abs(np.linalg.det(R) - 1.0) < tol)


def orthonormalize(R: np.ndarray) -> np.ndarray:
    """用 SVD 把一个近似旋转矩阵投影回 SO(3)（修复数值漂移）"""
    U, _, Vt = np.linalg.svd(R)
    R_fixed = U @ Vt
    if np.linalg.det(R_fixed) < 0:  # 防止得到反射矩阵
        U[:, -1] *= -1
        R_fixed = U @ Vt
    return R_fixed


# ============================================================================
# 欧拉角（仅用于人机交互！）
# ============================================================================


def euler_to_matrix(rpy) -> np.ndarray:
    """Roll-Pitch-Yaw ('xyz' 外旋) -> 旋转矩阵：R = Rz(yaw) Ry(pitch) Rx(roll)"""
    roll, pitch, yaw = rpy
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def matrix_to_euler(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> Roll-Pitch-Yaw。pitch=±90° 时（万向节死锁）令 roll=0 取一组解。"""
    sy = -R[2, 0]
    sy = np.clip(sy, -1.0, 1.0)
    pitch = np.arcsin(sy)
    if abs(abs(sy) - 1.0) < 1e-6:  # 死锁：roll 与 yaw 耦合，只能确定其差/和
        roll = 0.0
        yaw = np.arctan2(-R[0, 1], R[1, 1])
    else:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


# ============================================================================
# 轴角 / 李代数 so(3)
# ============================================================================


def rodrigues_exp(phi: np.ndarray) -> np.ndarray:
    """指数映射 so(3) -> SO(3)。phi = theta * axis（旋转向量）"""
    phi = np.asarray(phi, dtype=float)
    theta = np.linalg.norm(phi)
    if theta < 1e-8:  # 小角度一阶近似，避免除零
        return np.eye(3) + skew(phi)
    K = skew(phi / theta)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    """对数映射 SO(3) -> so(3)，返回旋转向量 phi (theta ∈ [0, π])"""
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-8:
        return vee(R - R.T) / 2.0
    if np.pi - theta < 1e-4:
        # θ≈π 时 sinθ≈0，利用对称部分 Exact 恒等式: ((R + R^T)/2 - cosθ I) / (1 - cosθ) = u u^T
        B = (0.5 * (R + R.T) - cos_theta * np.eye(3)) / (1.0 - cos_theta)
        k = int(np.argmax(np.diag(B)))
        axis = B[:, k] / np.sqrt(max(B[k, k], _EPS))
        axis = axis / np.linalg.norm(axis)
        # 用反对称部分修正符号（θ 略小于 π 时有意义）
        asym = vee(R - R.T)
        if np.linalg.norm(asym) > 1e-12 and np.dot(axis, asym) < 0:
            axis = -axis
        return theta * axis
    return theta / (2.0 * np.sin(theta)) * vee(R - R.T)


def axis_angle_to_matrix(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    return rodrigues_exp(axis / np.linalg.norm(axis) * angle)


def rotation_angle_between(R1: np.ndarray, R2: np.ndarray) -> float:
    """两个旋转之间的测地距离（弧度）：|log(R1^T R2)|"""
    cos_theta = np.clip((np.trace(R1.T @ R2) - 1.0) / 2.0, -1.0, 1.0)
    return float(np.arccos(cos_theta))


# ============================================================================
# 四元数（wxyz）
# ============================================================================


def wxyz_to_xyzw(q) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return np.array([q[1], q[2], q[3], q[0]])


def xyzw_to_wxyz(q) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return np.array([q[3], q[0], q[1], q[2]])


def quat_normalize(q) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    return q / np.linalg.norm(q)


def quat_conj(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([w, -x, -y, -z])


def quat_mul(q1, q2) -> np.ndarray:
    """Hamilton 乘积 q1 ⊗ q2（wxyz）"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def quat_rotate(q, v) -> np.ndarray:
    """用单位四元数旋转向量：v' = q ⊗ (0, v) ⊗ q*"""
    qv = np.concatenate([[0.0], np.asarray(v, dtype=float)])
    return quat_mul(quat_mul(q, qv), quat_conj(q))[1:]


def quat_from_axis_angle(axis, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    return np.concatenate([[np.cos(angle / 2.0)], np.sin(angle / 2.0) * axis])


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_quat(R: np.ndarray) -> np.ndarray:
    """旋转矩阵 -> 单位四元数 wxyz（Shepperd 方法，数值稳定），约定 w >= 0"""
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s])
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        q = np.array([(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s])
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        q = np.array([(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        q = np.array([(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s])
    q = quat_normalize(q)
    return q if q[0] >= 0 else -q


def slerp(q0, q1, t: float, shortest: bool = True) -> np.ndarray:
    """球面线性插值。shortest=True 时自动选择最短路径（q 与 -q 等价）"""
    q0, q1 = quat_normalize(q0), quat_normalize(q1)
    dot = float(np.dot(q0, q1))
    if shortest and dot < 0.0:
        q1, dot = -q1, -dot
    dot = np.clip(dot, -1.0, 1.0)
    if dot > 0.9995:  # 夹角极小：退化为归一化线性插值，避免除以 sin(≈0)
        return quat_normalize((1 - t) * q0 + t * q1)
    omega = np.arccos(dot)
    so = np.sin(omega)
    return (np.sin((1 - t) * omega) / so) * q0 + (np.sin(t * omega) / so) * q1


def random_quat(rng: np.random.Generator | None = None) -> np.ndarray:
    """在 SO(3) 上均匀采样的随机单位四元数（Shoemake 方法）"""
    rng = rng or np.random.default_rng()
    u1, u2, u3 = rng.random(3)
    q_xyzw = np.array(
        [
            np.sqrt(1 - u1) * np.sin(2 * np.pi * u2),
            np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
            np.sqrt(u1) * np.sin(2 * np.pi * u3),
            np.sqrt(u1) * np.cos(2 * np.pi * u3),
        ]
    )
    return xyzw_to_wxyz(q_xyzw)


# ============================================================================
# SE(3) 齐次变换
# ============================================================================


def make_se3(R: np.ndarray | None = None, t=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = np.asarray(t, dtype=float)
    return T


def inv_se3(T: np.ndarray) -> np.ndarray:
    """解析求逆：[R t; 0 1]^-1 = [R^T -R^T t; 0 1]"""
    R, t = T[:3, :3], T[:3, 3]
    T_inv = np.eye(4)
    T_inv[:3, :3] = R.T
    T_inv[:3, 3] = -R.T @ t
    return T_inv


def transform_points(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    """对 (N, 3) 或 (3,) 点集施加 SE(3) 变换"""
    points = np.asarray(points, dtype=float)
    return points @ T[:3, :3].T + T[:3, 3]


def se3_from_pos_quat(pos, quat_wxyz) -> np.ndarray:
    return make_se3(quat_to_matrix(quat_wxyz), pos)


def se3_adjoint(T: np.ndarray) -> np.ndarray:
    """SE(3) 伴随矩阵 Ad_T ∈ R^{6x6}，对应旋量顺序 ξ = [v; ω]（线速度在前，角速度在后）"""
    R, p = T[:3, :3], T[:3, 3]
    Ad = np.zeros((6, 6))
    Ad[:3, :3] = R
    Ad[:3, 3:] = skew(p) @ R
    Ad[3:, 3:] = R
    return Ad


def se3_exp(xi: np.ndarray) -> np.ndarray:
    """李代数指数映射 se(3) -> SE(3)，旋量 ξ = [v; ω] ∈ R^6"""
    xi = np.asarray(xi, dtype=float)
    v, omega = xi[:3], xi[3:]
    theta = np.linalg.norm(omega)
    if theta < 1e-8:
        return make_se3(np.eye(3) + skew(omega), v)
    K = skew(omega / theta)
    R = np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)
    G_over_theta = np.eye(3) + ((1.0 - np.cos(theta)) / theta) * K + ((theta - np.sin(theta)) / theta) * (K @ K)
    return make_se3(R, G_over_theta @ v)


def se3_log(T: np.ndarray) -> np.ndarray:
    """李群对数映射 SE(3) -> se(3)，返回旋量 ξ = [v; ω] ∈ R^6"""
    R, p = T[:3, :3], T[:3, 3]
    omega = so3_log(R)
    theta = np.linalg.norm(omega)
    if theta < 1e-8:
        return np.concatenate([p, omega])
    K = skew(omega / theta)
    half = 0.5 * theta
    G_inv_theta = np.eye(3) - 0.5 * theta * K + (1.0 - half / np.tan(half)) * (K @ K)
    v = G_inv_theta @ p
    return np.concatenate([v, omega])


# ============================================================================
# PyTorch：6D 连续旋转表示（Zhou et al., CVPR 2019）
# ============================================================================


def rotation_6d_to_matrix(d6):
    """(..., 6) -> (..., 3, 3)。6D = 旋转矩阵前两列 [a1, a2]，Gram-Schmidt 还原，全程可微"""
    import torch
    import torch.nn.functional as F

    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)  # 按列堆叠：R = [b1 b2 b3]


def matrix_to_rotation_6d(R):
    """(..., 3, 3) -> (..., 6)，取前两列"""
    import torch

    return torch.cat([R[..., :, 0], R[..., :, 1]], dim=-1)
