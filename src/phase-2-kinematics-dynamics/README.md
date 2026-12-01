# Phase 2: 机器人运动学与动力学基础

> **目标**：打通关节构型空间与笛卡尔任务空间的双向映射，从零掌握 URDF/MJCF 解析、DH 与旋量 PoE 正运动学、雅可比奇异诊断、工业级约束 QP-IK 以及拉格朗日动力学与重力补偿  
> **预计时长**：2 周（第 3–4 周）  
> **前置条件**：完成 [Phase 1: 3D 空间数学与刚体变换](../phase-1-spatial-math/README.md)，熟悉 `NumPy`、`SciPy` 与 $SE(3)$ 李代数基础

---

## 🎯 学习目标

完成本阶段后，你将能够：

1. 读懂并从零解析 **URDF** 与 **MuJoCo MJCF** 机器人描述文件，构建内存运动学树并求值全身任意连杆位姿
2. 分别使用**标准 DH 参数法**与**现代旋量指数积公式 (Space / Body PoE)** 对 6-DoF 工业机械臂（UR5e）精确建模，并做机器精度级交叉校验
3. 推导并区分**空间雅可比 $J_s(q)$**、**物体雅可比 $J_b(q)$** 与**基座对齐几何雅可比 $J_0(q)$**，定量绘制可操作度椭球并定位腕部/肘部奇异位形
4. 运用虚功原理静力学对偶公式 $\tau = J^T(q)\mathcal{F}$，在无末端六维力传感器的条件下互算关节力矩与接触力旋量
5. 实现 $SE(3)$ 李代数误差空间下的**阻尼最小二乘逆运动学 (DLS-IK)**，克服伪逆法在奇异边界的速度爆炸灾难
6. 搭建带**关节位置限位、最大角速度限幅、零空间舒适姿态偏置与三维球形避障约束**的工业级实时二次规划逆运动学求解器 (**QP-IK**)
7. 推导并仿真二连杆刚体**拉格朗日动力学** $M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q) = \tau$，验证能量守恒、$\dot{M}-2C$ 斜对称性与**零力拖动重力补偿**

---

## 📚 核心概念

**👉 请先精读 [CONCEPT.md](./CONCEPT.md)**，内容包括：

- 资深程序员心智映射（AST/场景图 ↔ URDF/MJCF、自动微分 ↔ 几何雅可比、流形数值优化 ↔ IK、ODE 求解器 ↔ 动力学）
- 关节类型、构型空间 ($\mathcal{C}$-Space) vs 任务空间与 URDF / MJCF 格式全对比（含全课程旋量顺序 `ξ = [v; ω]` 约定说明）
- 正运动学双流派：标准/改进 DH 参数法 vs 现代旋量指数积公式 (PoE) 的四大工程优势
- 几何雅可比 ($J_s / J_b / J_0$) 伴随变换、三类典型奇异位形、Yoshikawa 可操作度椭球与虚功对偶 $\tau = J^T \mathcal{F}$
- 逆运动学演进路线：Pieper 解析解准则 → 伪逆法 → 阻尼最小二乘 (DLS) → 带限位与避障约束的二次规划 (QP-IK)
- 拉格朗日刚体动力学方程、$M(q)\succ 0$ 与 $\dot{M}-2C$ 斜对称结构性质、RNEA/ABA 通识与零力示教重力补偿原理
- 9 条工业界运动学与动力学高频踩坑指南

---

## 📁 文件列表

| 文件 | 描述 | 状态 |
| :--- | :--- | :---: |
| `CONCEPT.md` | 阶段 2 核心概念深度长文解析 | ✅ |
| `mini_ur5e.urdf` | 紧凑标准 6-DoF 机械臂 URDF 模型文件（供 `01` 解析演示） | ✅ |
| `mini_ur5e.xml` | 等价 6-DoF 机械臂 MuJoCo MJCF 嵌套拓扑模型文件（供 `01` 交叉对齐验证） | ✅ |
| `01-urdf-mjcf-parser.py` | 零依赖手写 URDF 与 MJCF 连杆—关节树解析器、通用树状 FK 求值与多姿态 3D 骨架渲染 | ✅ |
| `02-forward-kinematics-dh.py` | 标准 DH 参数法完整建模真实尺寸 UR5e 6-DoF 机械臂、蒙特卡洛工作空间截面点云与多构型可视化 | ✅ |
| `03-poe-screw-theory.py` | 现代旋量指数积公式 (Space & Body PoE) 实现 UR5e 正运动学、100 组随机角与 DH 机器精度校验及旋量轴可视化 | ✅ |
| `04-jacobian-singularity.py` | 解析空间/物体雅可比与中心差分验证、可操作度椭球绘制、伸直/腕部奇异值坍塌复现及 $\tau = J^T\mathcal{F}$ 静力映射 | ✅ |
| `05-numerical-ik-dls.py` | $SE(3)$ 李代数误差伪逆 IK vs 阻尼最小二乘 (DLS-IK)：穿越奇异边界轨迹下的关节速度爆炸与平滑阻尼对比实验 | ✅ |
| `06-constrained-qp-ik.py` | 基于 `SLSQP` 的工业级约束二次规划逆运动学 (QP-IK)：关节位置/速度硬限幅 + 零空间偏置 + 球形障碍物绕障圆弧实时跟踪 | ✅ |
| `07-lagrangian-dynamics.py` | 二连杆拉格朗日动力学从零推导与 RK4 仿真：无阻尼机械能守恒、$\dot{M}-2C$ 斜对称验证及 $\tau=g(q)$ 重力补偿柔顺拖动 | ✅ |

依赖的公共工具库：[`src/utils/transforms.py`](../utils/transforms.py)、[`src/utils/viz_3d.py`](../utils/viz_3d.py)

---

## 🚀 运行方式

```bash
# 在仓库根目录使用课程虚拟环境依次执行
./venv/bin/python src/phase-2-kinematics-dynamics/01-urdf-mjcf-parser.py
./venv/bin/python src/phase-2-kinematics-dynamics/02-forward-kinematics-dh.py
./venv/bin/python src/phase-2-kinematics-dynamics/03-poe-screw-theory.py
./venv/bin/python src/phase-2-kinematics-dynamics/04-jacobian-singularity.py
./venv/bin/python src/phase-2-kinematics-dynamics/05-numerical-ik-dls.py
./venv/bin/python src/phase-2-kinematics-dynamics/06-constrained-qp-ik.py
./venv/bin/python src/phase-2-kinematics-dynamics/07-lagrangian-dynamics.py
```

所有生成的可视化分析图表自动保存至 `outputs/phase-2/`。每个脚本均严格遵循「概念引入 → 从零实现与 `assert` 数值校验 → 可视化保存 → 练习与思考题（附参考答案）」四段式教学结构。

---

## 📖 推荐资源

- *Modern Robotics: Mechanics, Planning, and Control* (Lynch & Park)，第 4、5、6、8 章 + Northwestern 配套公开课视频
- MIT 6.4210 *Robotic Manipulation* (Russ Tedrake)，Chapter 3: *Basic Pick and Place (Kinematics & Differential IK)*
- Samuel R. Buss, *Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least Squares Methods*
- Universal Robots 官方技术文档：*DH Parameters for Calculations of Kinematics and Dynamics (UR5e)*

---

## ✅ 完成检查

- [ ] 能对比说出 URDF 扁平连接表与 MuJoCo MJCF 嵌套树结构的组织差异及四元数/欧拉角约定
- [ ] 清楚本课程旋量顺序 `ξ = [v; ω]` 与 *Modern Robotics* `[ω; v]` 的区别，并能默写旋转关节零位空间旋量 $\mathcal{S}_i = [-\omega_i \times p_i;\ \omega_i]$
- [ ] 理解为什么现代机器人运动学标定与控制库普遍优先采用 PoE 而非传统 DH 参数法
- [ ] 能清楚区分空间旋量线速度分量 $v_s$ 与末端原点真实线速度 $\dot{p}$ 的物理差异
- [ ] 能用 SVD 奇异值分解解释奇异位形下伪逆法速度爆炸的原因，以及 DLS 滤波因子 $\frac{\sigma_i}{\sigma_i^2 + \lambda^2}$ 的抗奇异机理
- [ ] 能独立写出带关节位置限位、速度限位与线性化避障距离约束的 QP-IK 标准优化形式
- [ ] 能证明在 $\dot{M}-2C$ 斜对称性质下无外力刚体系统的总机械能严格守恒，并实现 $\tau = g(q)$ 重力补偿控制器
