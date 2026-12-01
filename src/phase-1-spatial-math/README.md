# Phase 1: 3D 空间数学与刚体变换

> **目标**：彻底掌握三维刚体位姿的表示、组合与插值，建立具身智能的“空间类型系统”  
> **预计时长**：2 周  
> **前置条件**：线性代数基础（矩阵乘法、正交矩阵）、NumPy、PyTorch 基础

---

## 🎯 学习目标

完成本阶段后，你将能够：

1. 熟练在不同坐标系之间转换点和向量，读懂任意 ${}^A T_B$ 记号
2. 在旋转矩阵、欧拉角、轴角、四元数之间自由互转，并清楚每种表示的陷阱
3. 用 SLERP 生成平滑的姿态插值轨迹
4. 用齐次变换链解决“相机看到物体 → 机械臂去抓”的坐标转换问题
5. 理解李代数 $\exp/\log$ 映射，并知道为什么神经网络应该输出 6D 旋转
6. 从零实现一个可查询任意坐标系关系的 TF 变换树

---

## 📚 核心概念

**👉 请先精读 [CONCEPT.md](./CONCEPT.md)**，内容包括：

- 坐标系的本质与程序员心智映射
- 旋转四种表示（$SO(3)$ / 欧拉角 / 轴角 / 四元数）的对比与陷阱
- $SE(3)$ 齐次变换与下标消去法则
- 李群与李代数直觉
- 6D 连续旋转表征
- TF 坐标变换树
- 9 条工业界高频踩坑指南

---

## 📁 文件列表

| 文件 | 描述 | 状态 |
| :--- | :--- | :---: |
| `CONCEPT.md` | 核心概念深度解析 | ✅ |
| `01-3d-vectors-frames.py` | 向量运算、右手定则、坐标系建立与点的多坐标系表示 | ✅ |
| `02-rotations-so3.py` | $SO(3)$ 性质、主动/被动旋转、欧拉角与万向节死锁实验 | ✅ |
| `03-quaternions-slerp.py` | 四元数从零实现、双倍覆盖、`wxyz`/`xyzw`、LERP vs SLERP | ✅ |
| `04-homogeneous-se3.py` | 齐次变换、解析求逆、相机→基座抓取坐标链实战 | ✅ |
| `05-lie-algebra-6d-rot.py` | 罗德里格斯公式、exp/log 映射、PyTorch 旋转表示回归对比实验 | ✅ |
| `06-transform-tree.py` | 迷你版 TF2 坐标变换树（LCA 路径查询 + 骨架可视化） | ✅ |

依赖的工具库：[`src/utils/transforms.py`](../utils/transforms.py)、[`src/utils/viz_3d.py`](../utils/viz_3d.py)

---

## 🚀 运行方式

```bash
# 在仓库根目录执行
python src/phase-1-spatial-math/01-3d-vectors-frames.py
python src/phase-1-spatial-math/02-rotations-so3.py
python src/phase-1-spatial-math/03-quaternions-slerp.py
python src/phase-1-spatial-math/04-homogeneous-se3.py
python src/phase-1-spatial-math/05-lie-algebra-6d-rot.py   # 需要 PyTorch
python src/phase-1-spatial-math/06-transform-tree.py
```

所有图像保存到 `outputs/phase-1/`。每个脚本末尾都有 **练习题与思考题（附答案）**。

---

## 📖 推荐资源

- *Modern Robotics* 第 3 章 + 配套视频（Kevin Lynch, Northwestern）
- [3Blue1Brown: 四元数可视化](https://eater.net/quaternions)
- Zhou et al., *On the Continuity of Rotation Representations in Neural Networks*, CVPR 2019
- Solà et al., *A micro Lie theory for state estimation in robotics*

---

## ✅ 完成检查

- [ ] 能看着旋转矩阵的三列在脑中画出该姿态
- [ ] 能解释主动旋转与被动变换的区别
- [ ] 能复现万向节死锁并解释为什么雅可比秩降为 2
- [ ] 能写出 Hamilton 乘积并解释双倍覆盖
- [ ] 知道 MuJoCo 和 SciPy 的四元数顺序分别是什么
- [ ] 能用下标消去法则写出相机→基座的变换链
- [ ] 能从零实现罗德里格斯公式与对数映射
- [ ] 能解释为什么网络回归四元数不如 6D 表示
- [ ] 完成 TF 变换树实战项目
