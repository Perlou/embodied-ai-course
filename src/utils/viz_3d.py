"""
三维可视化工具 (3D Visualization Helpers)
=========================================

- 坐标系三色轴：RGB = XYZ
- 所有图像以无头方式保存到 outputs/phase-X/，不弹窗，适配终端/远程/CI 环境
- 图中文字使用英文，避免中文字体缺失导致的乱码
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    _default_mpl = Path.home() / ".matplotlib"
    if not os.access(_default_mpl if _default_mpl.exists() else Path.home(), os.W_OK):
        os.environ["MPLCONFIGDIR"] = str(Path(tempfile.gettempdir()) / "matplotlib-embodied-ai")

import matplotlib

if os.environ.get("MPLBACKEND") is None:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
AXIS_COLORS = ("#e74c3c", "#27ae60", "#2980b9")  # X 红, Y 绿, Z 蓝


def get_output_dir(phase: int | str) -> Path:
    """返回并创建 outputs/phase-X/ 目录"""
    out = REPO_ROOT / "outputs" / f"phase-{phase}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_fig(fig, phase: int | str, filename: str) -> Path:
    path = get_output_dir(phase) / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ 图像已保存: {path.relative_to(REPO_ROOT)}")
    return path


def new_3d_axes(title: str = "", figsize=(7, 6)):
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    if title:
        ax.set_title(title)
    return fig, ax


def draw_frame(ax, T: np.ndarray, label: str = "", length: float = 0.1, lw: float = 2.0, alpha: float = 1.0):
    """在 3D 坐标轴上绘制位姿 T (4x4) 对应的坐标系"""
    origin = T[:3, 3]
    for i in range(3):
        axis = T[:3, i] * length
        ax.quiver(*origin, *axis, color=AXIS_COLORS[i], linewidth=lw, alpha=alpha, arrow_length_ratio=0.15)
    if label:
        ax.text(*(origin + 0.02), label, fontsize=9)


def draw_point(ax, p, label: str = "", color: str = "k", size: float = 40):
    ax.scatter(*p, color=color, s=size)
    if label:
        ax.text(*(np.asarray(p) + 0.02), label, fontsize=9, color=color)


def draw_line(ax, p0, p1, color: str = "gray", lw: float = 1.0, ls: str = "--"):
    p0, p1 = np.asarray(p0), np.asarray(p1)
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], color=color, lw=lw, ls=ls)


def set_axes_equal(ax, points: np.ndarray | None = None, margin: float = 0.1):
    """让 3D 坐标轴等比例（否则旋转看起来会“变形”）"""
    if points is None:
        limits = np.array([ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d()])
    else:
        points = np.asarray(points)
        limits = np.stack([points.min(0), points.max(0)], axis=1)
    center = limits.mean(axis=1)
    radius = 0.5 * np.max(limits[:, 1] - limits[:, 0]) + margin
    ax.set_xlim3d(center[0] - radius, center[0] + radius)
    ax.set_ylim3d(center[1] - radius, center[1] + radius)
    ax.set_zlim3d(center[2] - radius, center[2] + radius)
    try:
        ax.set_box_aspect((1, 1, 1))
    except AttributeError:
        pass
