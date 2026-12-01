# Phase 6: 运动规划与现代控制理论

> **目标**：让机械臂既能绕开复杂障碍平滑运动，又能在接触硬表面时像人类手臂一样柔顺可控  
> **预计时长**：2 周（对应学习计划第 9–10 周）  
> **前置条件**：[Phase 1: 3D 空间数学与刚体变换](../phase-1-spatial-math/CONCEPT.md)、[Phase 2: 机器人运动学与动力学基础](../phase-2-kinematics-dynamics/CONCEPT.md)、[Phase 3: 物理仿真引擎核心](../phase-3-physics-simulation/CONCEPT.md)

---

## 🎯 学习目标

完成本阶段后，你将能够：

1. 建立关节构型空间 ($\mathcal{C}$-Space) 几何直觉，使用连杆胶囊体/多球体近似、自碰撞矩阵与边二分采样实现快速连续碰撞检测
2. 从零手写采样运动规划器（RRT、双向 `Bi-RRT / RRT-Connect`、渐近最优 `RRT*` 重连机制）及路径捷径剪枝器 (`Shortcut Smoothing`)
3. 推导并实现五次多项式最小加加速度 (`Minimum-Jerk`) 时间参数化轨迹生成器，消除电机力矩突变与机械共振
4. 实现带抗积分饱和 (`Anti-Windup`) 与计算力矩动力学前馈补偿的高精度关节控制器
5. 掌握操作空间控制 (`OSC`) 与 7-DoF 冗余机械臂零空间投影矩阵 $(I - J^T \bar{J}^T)$，在保持末端静止的同时操控肘部避障/避奇异
6. 深入吃透并实现**笛卡尔阻抗控制**，通过分轴各向异性刚度设计完成桌面/白板恒力擦拭与孔轴柔顺装配
7. 求解离散代数黎卡提方程实现 LQR 控制，并理解模型预测控制 (`MPC`) 滚动时域优化与现代模仿学习/世界模型动作分块的深层共鸣

---

## 📚 核心概念

**👉 请先精读 [CONCEPT.md](./CONCEPT.md)**，内容包括：

- 路径、轨迹与控制的边界及资深程序员心智映射
- 构型空间 ($\mathcal{C}$-Space) 降维哲学与三级碰撞检测加速流水线
- 运动规划双流派对比：采样规划（RRT / Bi-RRT / RRT\* + 捷径剪枝）vs 轨迹优化（CHOMP / TrajOpt / GPU 并行 CuRobo）
- 时间参数化与 `Minimum-Jerk` 五次多项式（`10-15-6` 法则）完整解析推导
- 关节空间 PID + Anti-Windup + 计算力矩法，以及 7-DoF 操作空间零空间力矩投影
- 具身接触操作核心：笛卡尔阻抗控制律推导（结合李代数 $\log(R_d R^T)$）与分轴柔顺度设计
- 最优控制导论：LQR 黎卡提方程与 MPC 滚动时域优化
- 10 条工业界高频踩坑指南

---

## 📁 文件列表

| 文件 | 描述 | 状态 |
| :--- | :--- | :---: |
| `CONCEPT.md` | 核心概念深度解析 | ✅ |
| `01-cspace-collision-checking.py` | 关节构型空间 (C-Space) 障碍物映射可视化与碰撞检测器 | ✅ |
| `02-rrt-star-motion-planner.py` | 从零实现 RRT、双向快速扩展随机树 Bi-RRT 与渐近最优 RRT\* | ✅ |
| `03-minimum-jerk-trajectory.py` | 五次多项式与最小加加速度 (Minimum-Jerk) 时间参数化平滑器 | ✅ |
| `04-pid-joint-controller.py` | 关节 PID 频域/时域调参、抗积分饱和 (Anti-Windup) 与前馈动力学补偿 | ✅ |
| `05-operational-space-control.py` | 操作空间动力学控制 (OSC) 与 7-DoF 机械臂零空间 (Null-Space) 避奇异控制 | ✅ |
| `06-impedance-compliant-control.py` | **笛卡尔阻抗控制**：虚拟三维弹簧—阻尼器实现白板柔顺恒力擦拭 | ✅ |
| `07-lqr-and-mpc-tracking.py` | 离散 LQR 黎卡提方程求解与模型预测控制 (MPC) 滚动时域避障跟踪 | ✅ |

依赖的工具库：[`src/utils/transforms.py`](../utils/transforms.py)、[`src/utils/viz_3d.py`](../utils/viz_3d.py)

---

## 🚀 运行方式

```bash
# 在仓库根目录执行（待脚本实现后依次运行）
python src/phase-6-planning-control/01-cspace-collision-checking.py
python src/phase-6-planning-control/02-rrt-star-motion-planner.py
python src/phase-6-planning-control/03-minimum-jerk-trajectory.py
python src/phase-6-planning-control/04-pid-joint-controller.py
python src/phase-6-planning-control/05-operational-space-control.py
python src/phase-6-planning-control/06-impedance-compliant-control.py     # 需要 MuJoCo
python src/phase-6-planning-control/07-lqr-and-mpc-tracking.py
```

所有轨迹曲线与仿真截图保存到 `outputs/phase-6/`。

---

## 📖 推荐资源

- Kevin Lynch & Frank Park, *Modern Robotics: Mechanics, Planning, and Control* (第 9–11 章 + 配套公开课视频)
- Russ Tedrake, *Robotic Manipulation* & *Underactuated Robotics* (MIT 在线互动教材)
- Neville Hogan, *Impedance Control: An Approach to Manipulation*, 1985
- Oussama Khatib, *A Unified Approach for Motion and Force Control of Robot Manipulators*, 1987
- Sundaralingam et al., *CuRobo: Parallelized Collision-Free Robot Motion Generation*, ICRA 2023

---

## ✅ 完成检查

- [ ] 能解释为什么 7-DoF 机械臂规划器不能显式构建 $\mathcal{C}_{\text{obs}}$ 栅格地图，以及连杆球体包络配 ESDF 为何极快
- [ ] 能说清基础 RRT、`RRT-Connect` 与 `RRT*`（`ChooseParent` + `Rewire`）的核心区别
- [ ] 能手推静止起停 `Minimum-Jerk` 轨迹的 `10-15-6` 多项式系数，并解释折线路径为何会激发机械共振
- [ ] 能推导计算力矩法如何将非线性耦合机械臂化为 $\ddot{e} + K_d \dot{e} + K_p e = 0$，并给出临界阻尼条件 $K_d = 2\sqrt{K_p}$
- [ ] 能区分速度级零空间投影 $(I - J^\dagger J)$ 与力矩级零空间投影 $(I - J^T \bar{J}^T)$
- [ ] 能默写笛卡尔阻抗控制律 $\tau = J^T(K_p e_x + K_d \dot{e}_x) + g(q)$，说明为何基座系姿态误差必须写成 $\log(R_d R^T)$ 而非 $\log(R^T R_d)$
- [ ] 能解释为什么擦白板时要把虚拟目标点设在白板表面内侧并把法向刚度调软
- [ ] 能阐述 MPC“预测 $H$ 步、只执行第 1 步”与 Diffusion Policy 动作分块之间的数学联系
- [ ] **里程碑实战项目 5**：完成融合 `RRT*` 全局避障与局部笛卡尔阻抗控制的精密孔轴装配 / 桌面恒力擦拭控制器
