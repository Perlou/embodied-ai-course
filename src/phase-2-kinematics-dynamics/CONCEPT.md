# Phase 2 核心概念：机器人运动学与动力学基础

> **一句话定位**：如果说 Phase 1 的刚体变换是具身智能的“类型系统”，那么本章的运动学与动力学就是机器人的**“身体编译器与物理运行时”**——它打通了“电机转多少度（关节空间）”与“夹爪去哪里、出多大劲（笛卡尔任务空间）”之间的双向映射。

---

## 目录

1. [章节定位与资深程序员心智映射](#1-章节定位与资深程序员心智映射)
2. [机器人拓扑描述：从钢材电机到运动学树](#2-机器人拓扑描述从钢材电机到运动学树)
3. [正运动学 (FK) 双流派：DH 参数法 vs 现代旋量指数积 (PoE)](#3-正运动学-fk-双流派dh-参数法-vs-现代旋量指数积-poe)
4. [几何雅可比矩阵：速度映射、奇异位形与力矩对偶](#4-几何雅可比矩阵速度映射奇异位形与力矩对偶)
5. [逆运动学 (IK)：从解析闭式解到工业级约束二次规划 (QP-IK)](#5-逆运动学-ik从解析闭式解到工业级约束二次规划-qp-ik)
6. [刚体动力学基础：拉格朗日方程、结构性质与重力补偿](#6-刚体动力学基础拉格朗日方程结构性质与重力补偿)
7. [工业界高频踩坑指南](#7-工业界高频踩坑指南)
8. [总结与下一阶段衔接](#8-总结与下一阶段衔接)

---

## 1. 章节定位与资深程序员心智映射

很多软件/算法背景的工程师一看到“连杆参数”、“雅可比奇异”、“科氏力矩阵”、“拉格朗日方程”就会本能地联想到复杂的机械原理课。但剥开物理名词的外壳，**串联机械臂本质上就是一棵带有可微参数化边权重的有向无环树（DAG / Tree），而运动学与动力学不过是这棵树上的前向求值、一阶导数传播与二阶微分方程求解**。

| 软件工程 / 深度学习概念 | 机器人运动学与动力学对应物 | 核心直觉说明 |
| :--- | :--- | :--- |
| **AST / UI 骨骼场景图 (Scene Graph)** | **URDF / MJCF 运动学树** | 节点是刚体连杆 (`Link`/`Body`)，边是带单自由度参数的关节 (`Joint`) |
| **纯函数前向求值 / 渲染管线 `y = f(q)`** | **正运动学 (Forward Kinematics, FK)** | 给定关节角向量 $q \in \mathbb{R}^n$，沿树从根到叶连乘 $SE(3)$ 矩阵唯一确定末端位姿 |
| **自动微分雅可比 `autograd.jacobian`** | **几何雅可比矩阵 $J(q) \in \mathbb{R}^{6 \times n}$** | 函数 $f_{\text{FK}}(q)$ 在切空间的一阶线性近似 $\mathcal{V} = J(q)\dot{q}$；转置 $J^T$ 恰如反向传播传递力信号 |
| **梯度消失 / 矩阵病态不可逆** | **奇异位形 (Kinematic Singularity)** | $\text{rank}(J(q)) < 6$，机械臂丢失某个笛卡尔方向的瞬时运动能力，伪逆求导数值爆炸 |
| **带盒约束的非线性最小二乘优化** | **数值与约束逆运动学 (DLS-IK / QP-IK)** | 已知目标位姿 $T_{\text{des}}$ 反求 $q$，本质是在李群流形上做高斯-牛顿迭代或解二次规划 (QP) |
| **游戏物理引擎刚体常微分方程求解器** | **拉格朗日刚体动力学 ($M, C, g$)** | 二阶非线性 ODE：$M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q) = \tau$，描述力矩如何产生角加速度 |
| **前馈偏置抵消 (Bias Cancellation)** | **重力补偿与零力示教 ($\tau = g(q)$)** | 电机实时输出恰好抵消重力的力矩，使沉重的钢铁机械臂像失重漂浮一样可被手指轻松拨动 |

> [!IMPORTANT] 全课程旋量 (Twist) 与力旋量 (Wrench) 顺序约定
> 在机器人学文献中，6 维运动旋量 $\mathcal{V}$ 有两种主流排列顺序：
> - **本课程（以及 `src/utils/transforms.py`、Pinocchio、Drake、ROS 2 `geometry_msgs/Twist`）统一采用“线速度在前、角速度在后”**：
>   $$\mathcal{V} = \begin{bmatrix} v \\ \omega \end{bmatrix} \in \mathbb{R}^6, \qquad \mathcal{F} = \begin{bmatrix} f \\ m \end{bmatrix} \in \mathbb{R}^6$$
> - ***Modern Robotics*（Lynch & Park 教材及配套库）采用“角速度在前、线速度在后”**：$\mathcal{V}_{\text{MR}} = [\omega;\ v]$。
> 
> 二者物理本质完全一致，仅导致 $6\times 6$ 伴随矩阵 $\text{Ad}_T$ 的左上/右下 $3\times 3$ 分块与右上非对角分块 $[p]_\times R$ 的位置互换（详见 `transforms.py` 中的 `se3_adjoint`、`se3_exp`、`se3_log`）。阅读论文与开源代码时务必第一时间核对这一顺序！

---

## 2. 机器人拓扑描述：从钢材电机到运动学树

### 2.1 连杆 (Link)、关节 (Joint) 与自由度分类

一台机器人无论外形是工业六轴臂、双臂桌面台还是双足人形，在拓扑上都由两类图元构成：
- **连杆 (Link / Body)**：被视为绝对不变形的刚体，附着有**局部坐标系**、**几何外观网格 (Visual)**、**碰撞包络体 (Collision)** 以及**动力学惯性参数**（质量 $m$、质心位置 $p_{\text{com}}$、惯性张量 $I_{3\times 3}$）。
- **关节 (Joint)**：连接父连杆与子连杆的运动约束副，限制两刚体之间的相对运动只剩特定自由度：

| 关节类型 | URDF 标记 | MuJoCo MJCF 标记 | 自由度 (DoF) | 构型参数与典型物理实例 |
| :--- | :---: | :---: | :---: | :--- |
| **旋转关节 (有界)** | `revolute` | `type="hinge" limited="true"` | 1 | $q_i \in [q_{\min}, q_{\max}]$，机械臂肘/腕伺服电机 |
| **连续旋转关节** | `continuous` | `type="hinge"` (无限位) | 1 | $q_i \in \mathbb{S}^1$，轮式底盘驱动轮、无限旋转腕部 |
| **移动/棱柱关节** | `prismatic` | `type="slide"` | 1 | $d_i \in [d_{\min}, d_{\max}]$，升降立柱、平行夹爪滑块 |
| **固连关节** | `fixed` | 直接嵌套 `<body>`（无 `<joint>`） | 0 | 法兰盘安装的腕部相机、力传感器、固定工具头 |
| **球铰关节** | `spherical` (罕用) | `type="ball"` | 3 | 单位四元数 $q \in SO(3)$，人体肩髋生物力学仿真 |
| **浮动基座** | `floating` | `<freejoint/>` | **6** | 位姿 $(p, q_{\text{wxyz}}) \in SE(3)$，四足/人形机器人躯干、桌面被抓物体 |

### 2.2 自由度 (DoF)、构型空间 ($\mathcal{C}$-Space) 与任务空间 (Task Space)

- **构型空间 (Configuration Space, $\mathcal{C}$-Space)**：所有独立关节变量组成的流形。例如 6 个无限位旋转关节组成的机械臂，其构型空间并非欧氏空间 $\mathbb{R}^6$，而是 6 维环面 $\mathbb{T}^6 = \mathbb{S}^1 \times \cdots \times \mathbb{S}^1$；人形机器人（1 个 6-DoF 浮动基座 + 29 个旋转关节）的广义位置向量 `qpos` 维度为 $7 + 29 = 36$（四元数占 4 维），但真实速度自由度 `qvel` 维度为 $6 + 29 = 35$！
- **任务空间 / 操作空间 (Task / Operational Space)**：任务关心的末端执行器状态空间。对于三维刚体全姿态抓取，任务空间是 **6 维特殊欧氏群 $SE(3)$**（3 维平移 + 3 维旋转）；对于仅需笔尖定位的点焊任务，任务空间可退化为 3 维 $\mathbb{R}^3$。

根据关节自由度数 $n$ 与任务空间维度 $m=6$ 的关系，机械臂分为三类：
1. **欠驱动 / 欠自由度 ($n < 6$，如 4 轴码垛臂)**：无法独立控制任意 3D 位置与 3D 姿态；
2. **恰驱动标准臂 ($n = 6$，如 UR5e)**：非奇异处 $q \mapsto T$ 局部一一对应，存在有限组（通常 $\le 16$，球腕结构 $\le 8$）离散逆运动学解；
3. **冗余机械臂 ($n > 6$，如 7-DoF Franka Emika Panda / 人类手臂)**：固定手掌不动时，手肘仍可在**一维零空间流形 (Self-Motion Manifold)** 上自由摆动——这一多出来的自由度是**避奇异、避障与拟人柔顺操作**的无价之宝。

### 2.3 URDF vs MuJoCo MJCF 拓扑结构对比与 ASCII 树图解

先看一台标准具身操作工作站（桌面 6-DoF 机械臂 + 二指平行夹爪 + 腕部相机 + 全局相机）在内存中的**运动学有向树 (Kinematic Tree)**：

```text
                             [world / table_link] (根节点, 0 DoF)
                              ╱                                ╲ (fixed: 手眼外参)
             (fixed: 基座安装) ╱                                  ╲
                       [base_link]                          [global_cam_link]
                            │ (J1: revolute, Z₀)
                      [shoulder_link]
                            │ (J2: revolute, Y₁)
                      [upper_arm_link]
                            │ (J3: revolute, Y₂)
                       [forearm_link]
                            │ (J4: revolute, Y₃)
                       [wrist_1_link]
                            │ (J5: revolute, Z₄)
                       [wrist_2_link]
                            │ (J6: revolute, Y₅)
                       [wrist_3_link / ee_flange]
                       ╱            │             ╲
    (fixed: 眼在手上)  ╱     (fixed) │              ╲ (fixed)
          [wrist_cam_link]   [gripper_base]     [ft_sensor_link]
                              ╱          ╲
             (prismatic, +Y) ╱            ╲ (prismatic / mimic, -Y)
                      [left_finger]   [right_finger]

  统计：共 13 个刚体 Link，8 个可动关节（6 臂旋转 + 2 指平移，若右指设为 mimic 耦合则独立控制自由度 DoF = 7）
```

工业界最核心的两种 XML 机器人描述格式是 ROS 生态的 **URDF** 与物理仿真霸主 MuJoCo 的 **MJCF**。它们在树结构表达上有一个关键哲学差异：**URDF 是扁平并列的边集列表，而 MJCF 是原生嵌套的 XML DOM 树**。

```text
【URDF 扁平连接视图】                       【MuJoCo MJCF 嵌套层级视图】
<robot name="arm">                         <mujoco model="arm">
  <link name="base_link"/>                   <worldbody>
  <link name="upper_arm"/>                     <body name="base_link" pos="0 0 0">
  <joint name="shoulder" type="revolute">        <body name="upper_arm" pos="0 0 0.16">
    <parent link="base_link"/>                     <joint name="shoulder" axis="0 0 1"/>
    <child link="upper_arm"/>                      <geom type="capsule" .../>
    <origin xyz="0 0 0.16" rpy="0 0 0"/>           <body name="forearm" pos="-0.42 0 0">
    <axis xyz="0 0 1"/>                              <joint name="elbow" axis="0 1 0"/>
  </joint>                                           <site name="ee_site" pos="-0.39 0 0"/>
</robot>                                           </body>
                                                 </body>
                                               </body>
                                             </worldbody>
                                           </mujoco>
```

| 对比维度 | URDF (Unified Robot Description Format) | MuJoCo MJCF (`.xml`) |
| :--- | :--- | :--- |
| **树拓扑组织方式** | `<link>` 与 `<joint>` 平级罗列，靠 `<parent>`/`<child>` 字符串指针拼成树 | `<body>` 标签直接层层嵌套，天然等价于运动学树，允许同一 `<body>` 内声明多个 `<joint>` 组合复合关节 |
| **坐标系变换定义** | 关节 `<origin xyz="..." rpy="..."/>` 定义子系相对父系位姿（**`xyz` 外旋 RPY**） | `<body pos="..." quat="w x y z"/>`（默认 **`wxyz` 四元数**，也可配 `euler`） |
| **闭环机构支持** | ❌ 严格限制为树，不支持并联闭链（如四连杆膝关节/Delta 机器人） | ✅ 通过 `<equality><connect/weld>` 软约束原生支持任意闭环并联机构 |
| **执行器与传感器** | 需借助外部 Gazebo/ros2_control 插件扩展 | ✅ 原生内置 `<actuator>`（位置/速度/电机力矩）、`<sensor>`、`<tendon>`（肌腱）与接触物理参数 |

本章脚本 [`01-urdf-mjcf-parser.py`](./01-urdf-mjcf-parser.py) 将使用零第三方依赖的 `xml.etree.ElementTree` 手写一套同时兼容 URDF 与 MJCF 的运动学树解析与正运动学引擎。

---

## 3. 正运动学 (FK) 双流派：DH 参数法 vs 现代旋量指数积 (PoE)

**正运动学 (Forward Kinematics)** 解决的问题极其纯粹：已知关节角 $q = [q_1, \dots, q_n]^T$，求末端执行器坐标系 $\{e\}$ 相对于基坐标系 $\{0\}$ 的齐次变换 ${}^0 T_e(q) \in SE(3)$。

机器人学发展史上形成了两大流派：**1955 年诞生的 Denavit-Hartenberg (DH) 参数法**与 **1990 年代兴起的现代旋量指数积公式 (Product of Exponentials, PoE)**。

### 3.1 经典流派：标准 DH 与改进 DH 参数法

一般两个三维坐标系之间的任意刚体变换需要 6 个自由度（3 平移 + 3 旋转）。DH 法的核心洞察是：**如果我们人为严格规定每一节连杆坐标系的建系规则（如 $X_i$ 轴必须同时垂直并相交于 $Z_{i-1}$ 轴与 $Z_i$ 轴），就能用仅仅 4 个标量参数 $(\theta_i, d_i, a_i, \alpha_i)$ 描述相邻连杆变换！**

以工业界广泛采用（Universal Robots 官方手册默认标准）的**标准 DH (Standard DH)** 为例，从 $\{i-1\}$ 到 $\{i\}$ 依次执行四步基本运动：绕 $Z_{i-1}$ 转 $\theta_i$ → 沿 $Z_{i-1}$ 移 $d_i$ → 沿新 $X_i$ 移 $a_i$ → 绕新 $X_i$ 转 $\alpha_i$：

$$
{}^{i-1}T_i(\theta_i) = \text{Rot}_z(\theta_i)\,\text{Trans}_z(d_i)\,\text{Trans}_x(a_i)\,\text{Rot}_x(\alpha_i) = \begin{bmatrix}
\cos\theta_i & -\sin\theta_i\cos\alpha_i & \sin\theta_i\sin\alpha_i & a_i\cos\theta_i \\
\sin\theta_i & \cos\theta_i\cos\alpha_i & -\cos\theta_i\sin\alpha_i & a_i\sin\theta_i \\
0 & \sin\alpha_i & \cos\alpha_i & d_i \\
0 & 0 & 0 & 1
\end{bmatrix}
$$

整条机械臂的正运动学即连乘：${}^0 T_n(q) = {}^0 T_1(q_1) \, {}^1 T_2(q_2) \cdots {}^{n-1} T_n(q_n)$。

> [!WARNING] 标准 DH vs 改进 DH (Modified / Craig DH) 头号混淆点！
> John Craig 在经典教材《Introduction to Robotics》中提出了**改进 DH (Modified DH)**，将固连在连杆上的参考轴前移了一格，变换顺序变为 $\text{Rot}_x(\alpha_{i-1})\,\text{Trans}_x(a_{i-1})\,\text{Rot}_z(\theta_i)\,\text{Trans}_z(d_i)$！
> - **UR5e 官方参数表**用的是**标准 DH**；
> - **Franka Emika Panda 官方文档**用的是**改进 DH**！
> 拿到任何一张四列参数表，如果不核对它是 Standard 还是 Modified DH 就直接套公式，算出来的末端位姿会偏出几十厘米！

### 3.2 现代流派：旋量理论与指数积公式 (PoE)

Chasles 定理告诉我们：**三维空间中刚体的任意螺旋运动（绕某轴旋转同时沿该轴推进），等价于李代数 $\mathfrak{se}(3)$ 中单位运动旋量 $\mathcal{S} = [v;\ \omega] \in \mathbb{R}^6$ 的指数映射！**

使用指数积公式建模 $n$ 自由度机械臂只需两步，**完全不需要为中间每个连杆绞尽脑汁按规则建局部坐标系**：

1. **选定零位构型 ($q = \mathbf{0}$)**：直接读出此时末端坐标系 $\{e\}$ 在基座系 $\{0\}$ 中的初始位姿矩阵 $M = {}^0 T_e(\mathbf{0}) \in SE(3)$；
2. **在基座系 $\{0\}$ 下写出每个关节的零位单位旋量 $\mathcal{S}_i = [v_i;\ \omega_i]$**：
   - **若是旋转关节**：设关节转轴在 $\{0\}$ 系下的单位方向向量为 $\omega_i \in \mathbb{R}^3$（$\|\omega_i\|=1$），轴上任意一点在 $\{0\}$ 系下的坐标为 $p_i \in \mathbb{R}^3$，则线速度分量为过原点的刚体点速度：
     $$\mathcal{S}_i = \begin{bmatrix} v_i \\ \omega_i \end{bmatrix} = \begin{bmatrix} -\omega_i \times p_i \\ \omega_i \end{bmatrix} = \begin{bmatrix} p_i \times \omega_i \\ \omega_i \end{bmatrix}$$
   - **若是移动（棱柱）关节**：无旋转（$\omega_i = \mathbf{0}$），沿单位滑轨方向 $v_i$ 平移：$\mathcal{S}_i = [v_i;\ \mathbf{0}]$。

于是，任意关节角 $q$ 下的正运动学由极其优美的**空间形式指数积公式 (Space PoE)** 给出：

$$
{}^0 T_e(q) = e^{[\mathcal{S}_1]q_1} \, e^{[\mathcal{S}_2]q_2} \cdots e^{[\mathcal{S}_n]q_n} \, M
$$

同理，若将旋量表达在零位末端物体坐标系 $\{e\}$ 下（$\mathcal{B}_i = \text{Ad}_{M^{-1}} \mathcal{S}_i$），则由伴随共轭恒等式 $M^{-1} e^{[\mathcal{S}_i]q_i} M = e^{[\mathcal{B}_i]q_i}$ 立即导出等价的**物体形式指数积公式 (Body PoE)**：

$$
{}^0 T_e(q) = M \, e^{[\mathcal{B}_1]q_1} \, e^{[\mathcal{B}_2]q_2} \cdots e^{[\mathcal{B}_n]q_n}
$$

> **直觉理解左右乘顺序**：在 Space PoE 中，$M$ 在最右边，关节指数从右向左先动末端关节 $q_n$、最后动根部关节 $q_1$（或理解为所有旋量固定在世界系，依次左乘施加父系全局螺旋变换）；而在 Body PoE 中，$M$ 先把坐标系搬到零位末端，随后在局部系下从 $q_1$ 到 $q_n$ 依次右乘变换。

### 3.3 显式对照：`ξ = [v; ω]` 与 *Modern Robotics* `[ω; v]` 的矩阵差异

由于本课程 `src/utils/transforms.py` 统一采用 **`ξ = [v; ω]`（线速度在前、角速度在后）**，在查阅 *Modern Robotics* 教材时请使用下表直接无缝翻译：

| 算子 / 物理量 | 本课程 / Pinocchio / ROS 2 (`ξ = [v; ω]`) | *Modern Robotics* (`ξ_MR = [ω; v]`) |
| :--- | :---: | :---: |
| **$4\times 4$ 李代数矩阵 $[\xi]$** | $\begin{bmatrix} [\omega]_\times & v \\ \mathbf{0}^T & 0 \end{bmatrix}$ | $\begin{bmatrix} [\omega]_\times & v \\ \mathbf{0}^T & 0 \end{bmatrix}$（**完全相同！**） |
| **$6\times 6$ 伴随矩阵 $\text{Ad}_T$** | $\begin{bmatrix} R & [p]_\times R \\ \mathbf{0}_{3\times 3} & R \end{bmatrix}$ | $\begin{bmatrix} R & \mathbf{0}_{3\times 3} \\ [p]_\times R & R \end{bmatrix}$ |
| **旋转关节零位空间旋量 $\mathcal{S}_i$** | $\begin{bmatrix} -\omega_i \times p_i \\ \omega_i \end{bmatrix}$ | $\begin{bmatrix} \omega_i \\ -\omega_i \times p_i \end{bmatrix}$ |
| **移动关节零位空间旋量 $\mathcal{S}_i$** | $\begin{bmatrix} v_i \\ \mathbf{0} \end{bmatrix}$ | $\begin{bmatrix} \mathbf{0} \\ v_i \end{bmatrix}$ |

以本阶段贯穿使用的 **Universal Robots UR5e** 真实尺寸参数（$d_1=0.1625$, $a_2=-0.425$, $a_3=-0.3922$, $d_4=0.1333$, $d_5=0.0997$, $d_6=0.0996$，单位 $\text{m}$）为例，DH 表与 Space PoE 旋量表的一一对应关系一目了然：

| 关节 $i$ | 标准 DH $(d_i, a_i, \alpha_i)$ | 零位转轴方向 $\omega_i$ | 轴上参考点 $p_i$ (m) | 空间单位旋量 $\mathcal{S}_i = [v_i^T,\ \omega_i^T]^T$ |
| :---: | :--- | :---: | :--- | :--- |
| **1** | $(0.1625,\ 0,\ +\pi/2)$ | $[0,\ 0,\ 1]^T$ | $[0,\ 0,\ 0]^T$ | $[0,\ 0,\ 0,\ \ 0,\ 0,\ 1]^T$ |
| **2** | $(0,\ -0.425,\ 0)$ | $[0,\ -1,\ 0]^T$ | $[0,\ 0,\ 0.1625]^T$ | $[0.1625,\ 0,\ 0,\ \ 0,\ -1,\ 0]^T$ |
| **3** | $(0,\ -0.3922,\ 0)$ | $[0,\ -1,\ 0]^T$ | $[-0.425,\ 0,\ 0.1625]^T$ | $[0.1625,\ 0,\ 0.425,\ \ 0,\ -1,\ 0]^T$ |
| **4** | $(0.1333,\ 0,\ +\pi/2)$ | $[0,\ -1,\ 0]^T$ | $[-0.8172,\ 0,\ 0.1625]^T$ | $[0.1625,\ 0,\ 0.8172,\ \ 0,\ -1,\ 0]^T$ |
| **5** | $(0.0997,\ 0,\ -\pi/2)$ | $[0,\ 0,\ -1]^T$ | $[-0.8172,\ -0.1333,\ 0.1625]^T$ | $[0.1333,\ -0.8172,\ 0,\ \ 0,\ 0,\ -1]^T$ |
| **6** | $(0.0996,\ 0,\ 0)$ | $[0,\ -1,\ 0]^T$ | $[-0.8172,\ -0.1333,\ 0.0628]^T$ | $[0.0628,\ 0,\ 0.8172,\ \ 0,\ -1,\ 0]^T$ |

### 3.4 为什么现代具身智能与机器人库全面拥抱 PoE？

| 维度 | 传统 DH 参数法 | 现代旋量指数积 (PoE) |
| :--- | :--- | :--- |
| **建系自由度** | ❌ 死板严苛，$Z$ 轴与 $X$ 轴受公垂线强约束，经常产生虚拟偏移原点 | ✅ **仅需定义基座系 $\{0\}$ 与末端系 $\{e\}$**，中间连杆无需建系！ |
| **平行轴病态性** | ❌ 当相邻两关节轴近乎平行时（装配微误差），公垂线交点跳到无穷远，DH 参数剧烈跳变（标定灾难） | ✅ 旋量随轴方向平滑连续变化，天然适合机器人运动学参数标定 |
| **关节类型统一性** | ⚠️ 旋转关节变 $\theta_i$，移动关节变 $d_i$，代码需写 `if-else` 分支 | ✅ 旋转与移动关节**统一调用同一个 `se3_exp(S_i * q_i)`**，零分支！ |
| **雅可比推导难度** | ❌ 需繁琐追踪每个中间系的 $z_{i-1}$ 与 $p_{i-1}$ | ✅ 指数积中间结果直接用伴随矩阵 $\text{Ad}_T$ 一步映射即得空间雅可比 $J_s(q)$！ |

---

## 4. 几何雅可比矩阵：速度映射、奇异位形与力矩对偶

正运动学解决了“静态位置”，但控制器与策略每毫秒都在问三个动态问题：
1. 关节以角速度 $\dot{q}$ 转动时，末端夹爪在空中飞得多快？（**正向微分运动学**）
2. 我想让末端沿 $+Z$ 方向以 $0.1\,\text{m/s}$ 匀速提起水杯，各个电机该转多快？（**微分逆运动学**）
3. 末端擦黑板需要往下压 $10\,\text{N}$ 的力，6 个关节电机分别要出多少牛·米力矩？（**静力学对偶**）

这三个问题的唯一钥匙，都是**几何雅可比矩阵 $J(q) \in \mathbb{R}^{6 \times n}$**。

### 4.1 三种常见几何雅可比及其精确关系（避坑核心！）

对正运动学 $T(q)$ 求时间导数，根据参考系不同，工程中存在**三种不同但彼此等价可转的 $6 \times n$ 雅可比矩阵**：

```text
                       Ad_{T⁻¹}                     [R  0]
   空间雅可比 J_s(q) ────────────▶ 物体雅可比 J_b(q) ────────▶ 基座对齐几何雅可比 J_0(q)
   输出: V_s = [v_s; ω_s]          输出: V_b = [v_b; ω_b]      输出: [ṗ_ee; ω_s]
   (过世界原点的刚体延伸点线速度!)    (末端原点在本体系下的真实速度)  (末端原点在世界系下的真实速度!)
```

1. **空间雅可比 (Space Jacobian) $J_s(q)$**：满足 $[\mathcal{V}_s] = \dot{T} T^{-1}$，$\mathcal{V}_s = J_s(q)\dot{q}$。由 Space PoE 直接写出第 $i$ 列：
   $$J_{s,1} = \mathcal{S}_1, \qquad J_{s,i}(q) = \text{Ad}_{e^{[\mathcal{S}_1]q_1}\cdots e^{[\mathcal{S}_{i-1}]q_{i-1}}} \mathcal{S}_i \quad (i = 2, \dots, n)$$
2. **物体雅可比 (Body Jacobian) $J_b(q)$**：满足 $[\mathcal{V}_b] = T^{-1}\dot{T}$，$\mathcal{V}_b = J_b(q)\dot{q}$。其前 3 维 $v_b = R^T \dot{p}$ 正是末端原点在末端自身坐标系下的真实线速度！与 $J_s$ 通过伴随变换互转：
   $$J_b(q) = \text{Ad}_{T(q)^{-1}} J_s(q), \qquad J_s(q) = \text{Ad}_{T(q)} J_b(q)$$
3. **基座对齐几何雅可比 (`LOCAL_WORLD_ALIGNED` / Textbook Geometric Jacobian) $J_0(q)$**：在 ROS MoveIt、Pinocchio (`LOCAL_WORLD_ALIGNED`) 与 MuJoCo `mj_jacSite` 中最常用！它输出末端原点在基座系下的真实线速度 $\dot{p}$ 与角速度 $\omega_s$：
   $$\begin{bmatrix} \dot{p} \\ \omega_s \end{bmatrix} = J_0(q)\dot{q}, \qquad J_0(q) = \begin{bmatrix} R(q) & 0 \\ 0 & R(q) \end{bmatrix} J_b(q), \qquad J_{0,i}(q) = \begin{bmatrix} \omega_i(q) \times (p_{\text{ee}}(q) - p_i(q)) \\ \omega_i(q) \end{bmatrix}$$

> [!CAUTION] 千万别把空间旋量里的 $v_s$ 当成末端线速度 $\dot{p}$！
> 在空间旋量 $\mathcal{V}_s = [v_s;\ \omega_s]$ 中，$v_s = \dot{p} - \omega_s \times p_{\text{ee}}$ 是“假想把末端刚体无限延伸到覆盖世界系原点 $\{0\}$ 时，重合于世界原点那个点的瞬时线速度”！只有当 $p_{\text{ee}} = 0$ 或纯平移 $\omega_s = 0$ 时，$v_s$ 才等于 $\dot{p}$。如果你需要控制末端位置速度 $\dot{p}$，请用 $J_b(q)$ 或 $J_0(q)$！

### 4.2 奇异位形 (Singularities) 与可操作度椭球

当机械臂运动到某些特殊关节角 $q^*$，使得雅可比矩阵**列向量线性相关、秩发生退化**（$\text{rank}(J(q^*)) < 6$，等价于最小奇异值 $\sigma_{\min}(J) = 0$）时，称为处于**运动学奇异位形**。

对于典型 6-DoF 工业机械臂（如 UR5e），共有三类物理意义极其直观的经典奇异：

```text
  ① 肘部伸直奇异 (Boundary)       ② 腕部对齐奇异 (Wrist Lock)      ③ 肩部奇异 (Overhead)
                                      ω₄          ω₆
   ●═══════●═══════●──▶ 无法继续     ──●─────●─────●──▶               腕心恰好位于第 1 关节
  肩      肘(q₃=0)  腕   向外伸长!         q₅ = 0                      铅垂转轴 Z₀ 正上方!
                                  第4轴与第6轴共线，丢失1个旋转自由度    水平某方向无法瞬时平移
```

为了定量刻画机械臂离奇异点有多远，考虑单位关节速度球 $\|\dot{q}\|_2 \le 1$ 经 $J(q)$ 映射成的笛卡尔速度集合：由 $\dot{q}^T \dot{q} = \mathcal{V}^T (J J^T)^{-1} \mathcal{V} \le 1$ 可知，这在笛卡尔空间形成一个**速度可操作度椭球 (Manipulability Ellipsoid)**：
- 椭球主轴方向 = $J$ 左奇异向量 $u_i$，半轴长度 = 奇异值 $\sigma_i$；
- 当逼近奇异位形时，$\sigma_{\min} \to 0$，**椭球在某个维度被彻底压扁成一张薄饼（甚至一条线段）**，意味着无论电机转多快，末端都无法往垂直薄饼的方向移动分毫！
- **Yoshikawa 可操作度指标**（正比于椭球体积）：
  $$w(q) = \sqrt{\det\big(J(q) J(q)^T\big)} = \prod_{i=1}^m \sigma_i$$
- **条件数倒数** $\kappa^{-1}(J) = \sigma_{\min} / \sigma_{\max} \in [0, 1]$：越接近 $0$ 越病态，越接近 $1$ 称为**各向同性位形 (Isotropic Configuration)**，往任何方向发力/运动都同样灵活。

### 4.3 虚功原理与静力学力矩对偶：$\tau = J^T(q)\mathcal{F}$

假设机械臂处于准静态平衡，关节电机输出力矩 $\tau \in \mathbb{R}^n$，以对抗环境施加在末端的反作用力旋量（或机械臂对外输出的力旋量）$\mathcal{F} = [f;\ m] \in \mathbb{R}^6$。根据物理学中的**虚功原理 (Principle of Virtual Work)**，关节空间的无穷小虚功必须严格等于笛卡尔空间的虚功：

$$
\delta W = \tau^T \delta q = \mathcal{F}^T \delta x = \mathcal{F}^T \big(J(q) \delta q\big) = \big(J(q)^T \mathcal{F}\big)^T \delta q
$$

由于虚位移 $\delta q$ 是任意的，两边消去 $\delta q$ 即得机器人控制史上最伟大的对偶公式之一：

$$
\tau = J^T(q) \mathcal{F} \quad \text{（注意 }\mathcal{F}\text{ 与 }J\text{ 必须在同一参考系下，如 }\tau = J_b^T \mathcal{F}_b = J_s^T \mathcal{F}_s = J_0^T \mathcal{F}_0\text{）}
$$

> [!TIP] 速度与力的对偶奇异反转！
> 在肘部完全伸直的奇异点（手臂笔直朝上托举杠铃），沿手臂轴向的速度雅可比奇异值 $\sigma_{\min} = 0$（你无法再向上伸长分毫）；但反过来代入 $\tau = J^T \mathcal{F}$，沿骨骼轴向的千斤重物力 $\mathcal{F}$ 落在 $J^T$ 的**零空间**里，算出来的关节电机力矩 $\tau = 0$！这就是人类举重运动员为什么要把手臂锁死伸直——用骨骼结构硬抗外力，肌肉几乎不用出旋转力矩！

---

## 5. 逆运动学 (IK)：从解析闭式解到工业级约束二次规划 (QP-IK)

**逆运动学 (Inverse Kinematics, IK)** 是正运动学的逆问题：给定目标末端位姿 $T_{\text{des}} \in SE(3)$，求解满足 $f_{\text{FK}}(q) = T_{\text{des}}$ 的关节角 $q \in \mathbb{R}^n$。

与正运动学“唯一解、纯矩阵连乘”的轻松不同，IK 是一个高度非线性的超越方程组，面临四大挑战：**可能无解**（目标超出臂长）、**存在离散多解**（肘部朝上/朝下、肩部左撇/右撇、腕部翻转，如 UR5e 最多有 8 组精确解）、**存在无穷多连续解**（7-DoF 冗余臂）以及**奇异点附近数值发散**。

### 5.1 解析解 (Analytical IK) vs 数值解 (Numerical IK)

- **解析闭式解**：**Pieper 准则**证明，对于 6-DoF 机械臂，若**相邻三个关节轴相交于同一点**（称为球形腕 Spherical Wrist，后三轴纯调姿态、前三轴主调腕心位置，位姿解耦）或**相邻三个关节轴互相平行**（UR5e 第 2、3、4 轴平行即属此类！），则必然存在闭式代数解，可在微秒级（$< 5\,\mu\text{s}$）求出全部离散解。开源代表是 `IKFast` 与 `ikflow`。但解析解对机械结构强绑定，且无法原生融合复杂避障与多任务软约束。
- **数值迭代解**：适用于**任意自由度、任意构型**的通用机械臂，核心思想是利用李代数把流形上的位姿差距转化为 6D 误差向量，再用雅可比矩阵线性迭代逼近。

### 5.2 $SE(3)$ 李代数误差与阻尼最小二乘 (DLS-IK)

设当前关节角为 $q_k$，当前正运动学位姿为 $T_k = f_{\text{FK}}(q_k)$。切忌用欧拉角相减计算姿态误差！标准做法是在物体坐标系下取 $SE(3)$ 对数映射得到 **6D 物体旋量误差**：

$$
e_b(q_k) = \log\big(T_k^{-1} T_{\text{des}}\big) \in \mathbb{R}^6
$$

1. **牛顿-拉夫逊 / Moore-Penrose 伪逆法 (Pseudoinverse IK)**：
   令 $J_b(q_k)\Delta q = e_b$，最小范数解为 $\Delta q = J_b^\dagger e_b$。从 SVD 分解 $J_b = U \Sigma V^T = \sum_{i=1}^6 \sigma_i u_i v_i^T$ 视角看：
   $$\Delta q_{\text{pinv}} = \sum_{i=1}^6 \frac{1}{\sigma_i} (u_i^T e_b) v_i$$
   **致命缺陷**：一旦轨迹经过或靠近奇异位形，$\sigma_{\min} \to 0$，系数 $\frac{1}{\sigma_{\min}} \to \infty$！哪怕误差只有 $1\,\text{mm}$，算出来的 $\Delta q$ 也会高达几十弧度/步，真机瞬间触发超速急停甚至折断线缆！

2. **阻尼最小二乘 (Damped Least Squares, DLS / Levenberg-Marquardt IK)**：
   引入正则惩罚项，转而最小化无约束目标函数 $\|J_b \Delta q - e_b\|_2^2 + \lambda^2 \|\Delta q\|_2^2$（$\lambda > 0$ 为阻尼因子），对 $\Delta q$ 求导令为零立得闭式更新律：

$$
\Delta q_{\text{DLS}} = J_b^T \big(J_b J_b^T + \lambda^2 I_6\big)^{-1} e_b = \sum_{i=1}^6 \frac{\sigma_i}{\sigma_i^2 + \lambda^2} (u_i^T e_b) v_i
$$

观察滤波因子 $\frac{\sigma_i}{\sigma_i^2 + \lambda^2}$ 的神奇表现：
- 当远离奇异点（$\sigma_i \gg \lambda$）时，$\frac{\sigma_i}{\sigma_i^2 + \lambda^2} \approx \frac{1}{\sigma_i}$，**无损退化为高精度伪逆法**；
- 当逼近奇异点（$\sigma_i \to 0$）时，$\frac{\sigma_i}{\sigma_i^2 + \lambda^2} \to 0$（最大峰值仅在 $\sigma_i = \lambda$ 处取到 $\frac{1}{2\lambda}$），**自动平滑切断病态方向的速度放大**，牺牲微小的瞬时法向跟踪精度换取绝对的电机速度有界安全！

3. **冗余机械臂的零空间投影 (Null-Space Projection)**：
   当关节数 $n > 6$（如 7-DoF Franka Panda 或移动底盘 + 机械臂）时，$J(q) \in \mathbb{R}^{6 \times n}$ 存在至少 $n - 6$ 维零空间 $\mathcal{N}(J) = \{ \dot{q}_0 \mid J\dot{q}_0 = \mathbf{0} \}$。利用**零空间正交投影算子** $P_{\text{null}} = I_n - J^\dagger J$（满足 $J P_{\text{null}} \equiv \mathbf{0}$），我们可以在**丝毫不干扰末端位姿精度**的前提下，把次级目标梯度 $\Delta q_{\text{sec}} = -\alpha \nabla_q H(q)$（如回归舒适姿态 $q_{\text{home}}$、远离关节限位或最大化可操作度 $w(q)$）塞进零空间执行：

$$
\Delta q = \underbrace{J_{\text{DLS}}^\dagger e_{\text{pose}}}_{\text{主任务：精准抵达末端位姿}} \;+\; \underbrace{\big(I_n - J^\dagger J\big)\Delta q_{\text{sec}}}_{\text{零空间自运动：手掌不动只摆手肘!}}
$$

### 5.3 工业级标准：带不等式约束的二次规划逆运动学 (Constrained QP-IK)

真实的机器人控制器不能只管末端到达目标，还必须遵守物理铁律：**关节不能拧断限位、电机转速不能超标、连杆和腕部不能撞上桌面或障碍物、冗余自由度最好保持自然舒适姿态**。现代工业界（如 Drake、`pink`、MoveIt Servo、人形全身运动学控制器）普遍将单步微分 IK 建模为一个**凸二次规划 (Quadratic Programming, QP)** 问题，在 $1\text{–}2\,\text{ms}$ 内实时求解最优步进 $\Delta q \in \mathbb{R}^n$：

$$
\begin{aligned}
\min_{\Delta q \in \mathbb{R}^n} \quad & \underbrace{\frac{1}{2} \| J(q)\Delta q - e_{\text{pose}} \|_{W_x}^2}_{\text{主任务：末端位姿跟踪}} \;+\; \underbrace{\frac{\lambda^2}{2} \|\Delta q\|_2^2}_{\text{抗奇异速度阻尼}} \;+\; \underbrace{\frac{\mu}{2} \| (q + \Delta q) - q_{\text{home}} \|_2^2}_{\text{次任务：舒适姿态偏置}} \\[6pt]
\text{s.t.} \quad & q_{\min} - q \;\le\; \Delta q \;\le\; q_{\max} - q \qquad\qquad\qquad\;\; \text{（关节位置硬限位）} \\
& -\dot{q}_{\max}\Delta t \;\le\; \Delta q \;\le\; +\dot{q}_{\max}\Delta t \qquad\qquad\qquad \text{（单步最大角速度限幅）} \\
& d_k(q) + \nabla_q d_k(q)^T \Delta q \;\ge\; d_{\text{safe}} \qquad\qquad\qquad \text{（一阶线性化避障距离约束 / CBF）}
\end{aligned}
$$

其中 $d_k(q) = \|p_{\text{ctrl}}(q) - p_{\text{obs},k}\|_2 - r_{\text{obs},k}$ 为机械臂关键控制球到第 $k$ 个障碍物的有符号距离，其梯度 $\nabla_q d_k(q)^T = \hat{n}_k^T J_{v,\text{ctrl}}(q)$ 直接由控制点位置雅可比投影到排斥法向量 $\hat{n}_k$ 得到！本章脚本 [`06-constrained-qp-ik.py`](./06-constrained-qp-ik.py) 将完整实现这套工业级避障限位 QP-IK 跟踪器。

---

## 6. 刚体动力学基础：拉格朗日方程、结构性质与重力补偿

运动学只讨论几何（位置、速度），假定电机想转多快就能转多快；而**动力学 (Dynamics)** 引入质量与惯量，回答物理核心问题：
- **正动力学 (Forward Dynamics, 仿真器做的事)**：已知当前状态 $(q, \dot{q})$ 与输入力矩 $\tau$，求角加速度 $\ddot{q}$ 以便积分出下一帧状态；
- **逆动力学 (Inverse Dynamics, 控制器做的事)**：已知期望运动轨迹 $(q, \dot{q}, \ddot{q}_{\text{des}})$，反算电机需要输出多大力矩 $\tau$。

### 6.1 拉格朗日动力学标准矩阵方程

设系统的总动能为 $\mathcal{K}(q, \dot{q}) = \frac{1}{2}\dot{q}^T M(q)\dot{q}$，总重力势能为 $\mathcal{P}(q)$，定义**拉格朗日量** $\mathcal{L}(q, \dot{q}) = \mathcal{K}(q, \dot{q}) - \mathcal{P}(q)$。代入欧拉-拉格朗日方程 $\frac{d}{dt}\left(\frac{\partial \mathcal{L}}{\partial \dot{q}}\right) - \frac{\partial \mathcal{L}}{\partial q} = \tau_{\text{total}}$ 并整理同类项，无论机械臂是 2 轴还是 30 轴人形机器人，其刚体动力学方程**永远具有如下惊人统一的标准形式**：

$$
\underbrace{M(q)}_{\text{惯性矩阵}}\ddot{q} \;+\; \underbrace{C(q, \dot{q})\dot{q}}_{\text{科氏力与离心力}} \;+\; \underbrace{g(q)}_{\text{重力力矩向量}} \;=\; \underbrace{\tau}_{\text{电机驱动力矩}} \;+\; \underbrace{J^T(q)\mathcal{F}_{\text{ext}}}_{\text{外部接触力映射}}
$$

逐项拆解物理直觉：
1. **广义质量 / 惯性矩阵 $M(q) \in \mathbb{R}^{n \times n}$**：相当于牛顿第二定律 $F=ma$ 中的质量 $m$，但它**强烈依赖当前姿态 $q$**！把手臂完全伸直挥舞时，肩部感受到的转动惯量远大于曲肘贴胸时的惯量；非对角元 $M_{ij}(q)$ 则刻画第 $j$ 关节加速对第 $i$ 关节产生的动态耦合反冲。
2. **科里奥利力与向心/离心力项 $C(q, \dot{q})\dot{q} \in \mathbb{R}^n$**：展开后只包含两类二次速度项——$\dot{q}_i^2$ 项是旋转产生的**离心力**（如快速甩大臂时小臂被向外甩开），$\dot{q}_i \dot{q}_j$ ($i \neq j$) 项是花样滑冰运动员收臂加速同款的**科氏力**。在低速桌面抓取中该项很小，但在高速抛接或快速奔跑中不可忽略。
3. **重力向量 $g(q) = \frac{\partial \mathcal{P}(q)}{\partial q} \in \mathbb{R}^n$**：地球引力在各关节转轴上产生的下坠力矩。手臂水平平举时力臂最长，$g(q)$ 最大；竖直下垂或竖直倒立时力臂为零，$g(q) = \mathbf{0}$。

### 6.2 动力学方程的两大黄金数学性质（物理引擎与控制稳定性的基石）

随意捏造的矩阵不能称为物理动力学系统，真实刚体系统必然严格满足以下两条黄金结构性质：

- **性质 1：对称严格正定性 $M(q) = M(q)^T \succ 0$**（且存在上下界 $\lambda_{\min} I \preceq M(q) \preceq \lambda_{\max} I$）。
  - *物理含义*：只要关节在动（$\dot{q} \neq \mathbf{0}$），系统总动能 $\mathcal{K} = \frac{1}{2}\dot{q}^T M(q)\dot{q}$ 必定严格大于零（不存在“零质量瞬移模式”），从而保证正动力学求逆 $\ddot{q} = M(q)^{-1}(\tau - C\dot{q} - g)$ **在任何奇异或非奇异位形下永远合法可逆，绝无奇异！**
- **性质 2：斜对称无源性 (Passivity / Skew-Symmetry) — $\big(\dot{M}(q) - 2C(q, \dot{q})\big)^T = -\big(\dot{M}(q) - 2C(q, \dot{q})\big)$**。
  - 当采用**第一类克氏符号 (Christoffel Symbols of the First Kind)** 构造 $C$ 矩阵时：
    $$C_{ij}(q, \dot{q}) = \sum_{k=1}^n \frac{1}{2}\left(\frac{\partial M_{ij}}{\partial q_k} + \frac{\partial M_{ik}}{\partial q_j} - \frac{\partial M_{jk}}{\partial q_i}\right)\dot{q}_k$$
    矩阵 $N(q, \dot{q}) = \dot{M}(q) - 2C(q, \dot{q})$ 恒为**反对称矩阵**，因此对任意向量 $\dot{q}$ 恒有二次型 $\dot{q}^T (\dot{M} - 2C)\dot{q} \equiv 0$！
  - *物理含义*：科氏力与离心力是纯粹的坐标变换惯性内力，**它们永远不做功**！对总机械能 $E = \mathcal{K} + \mathcal{P}$ 求导立证能量守恒：
    $$\dot{E} = \dot{q}^T M\ddot{q} + \frac{1}{2}\dot{q}^T \dot{M}\dot{q} + \dot{q}^T g(q) = \dot{q}^T(\tau - C\dot{q} - g) + \frac{1}{2}\dot{q}^T \dot{M}\dot{q} + \dot{q}^T g = \dot{q}^T \tau + \frac{1}{2}\underbrace{\dot{q}^T(\dot{M}-2C)\dot{q}}_{=\,0} = \dot{q}^T \tau$$
    无外力做功（$\tau = \mathbf{0}$）时，$\dot{E} \equiv 0$，机械能严格守恒！在 Phase 6 设计非线性轨迹跟踪与阻抗控制器时，正是利用这一项自动抵消来证明李雅普诺夫全局渐近稳定。

### 6.3 经典解析实例：二连杆平面机械臂完整动力学矩阵

为让抽象符号落地（对应脚本 [`07-lagrangian-dynamics.py`](./07-lagrangian-dynamics.py)），考虑竖直平面内的二连杆旋转机械臂（杆长 $l_1, l_2$，质量 $m_1, m_2$，质心距关节 $l_{c1}, l_{c2}$，绕质心转动惯量 $I_1, I_2$）。记耦合系数 $h(q_2) = -m_2 l_1 l_{c2} \sin q_2$，由克氏符号严格导出的三大矩阵闭式解为：

$$
M(q) = \begin{bmatrix}
m_1 l_{c1}^2 + I_1 + m_2(l_1^2 + l_{c2}^2 + 2 l_1 l_{c2}\cos q_2) + I_2 & m_2(l_{c2}^2 + l_1 l_{c2}\cos q_2) + I_2 \\
m_2(l_{c2}^2 + l_1 l_{c2}\cos q_2) + I_2 & m_2 l_{c2}^2 + I_2
\end{bmatrix}
$$

$$
C(q, \dot{q}) = \begin{bmatrix}
h(q_2)\dot{q}_2 & h(q_2)(\dot{q}_1 + \dot{q}_2) \\
-h(q_2)\dot{q}_1 & 0
\end{bmatrix}, \qquad
g(q) = \begin{bmatrix}
(m_1 l_{c1} + m_2 l_1)g\cos q_1 + m_2 l_{c2}g\cos(q_1 + q_2) \\
m_2 l_{c2}g\cos(q_1 + q_2)
\end{bmatrix}
$$

你可以一眼验证 $\dot{M}(q) - 2C(q, \dot{q}) = \begin{bmatrix} 0 & -(2\dot{q}_1 + \dot{q}_2)h \\ +(2\dot{q}_1 + \dot{q}_2)h & 0 \end{bmatrix}$ 严格满足斜对称性 $N^T = -N$！

### 6.4 工程计算通识：RNEA vs ABA 与零力拖动重力补偿

对于 7 轴或 30 轴机器人，手推符号偏导数会让公式膨胀到几万行。现代动力学库（Pinocchio / MuJoCo）内部使用两套精妙的 **$O(n)$ 线性复杂度递推算法**：

```text
  RNEA 逆动力学两趟线性递推 (耗时仅 ~2 μs / 7-DoF):
  Pass 1 (根 ──▶ 叶, 运动学前向传播):  q, q̇, q̈  ──▶ 逐连杆递推空间速度 Vᵢ 与空间加速度 V̇ᵢ (含重力加速度基底 V̇₀ = -g₀)
  Pass 2 (叶 ──▶ 根, 力旋量反向汇总):  F_ext    ──▶ 逐连杆牛顿-欧拉平衡 Fᵢ = GᵢV̇ᵢ - ad*_{Vᵢ}(GᵢVᵢ) + Ad*Fᵢ₊₁ ──▶ 投影轴向得 τᵢ = Sᵢᵀ Fᵢ
```

- **RNEA (Recursive Newton-Euler Algorithm，递推牛顿-欧拉法)**：解决**逆动力学** $\tau = \text{ID}(q, \dot{q}, \ddot{q})$。无需显式求导，两次 $O(n)$ 树遍历即可精确算出所需电机力矩（令 $\dot{q}=\ddot{q}=\mathbf{0}$ 跑一遍 RNEA 即得重力向量 $g(q)$！）。
- **ABA (Articulated-Body Algorithm，铰接体算法，Featherstone 提出)**：解决**正动力学** $\ddot{q} = \text{FD}(q, \dot{q}, \tau)$，无需显式组装并分解 $O(n^3)$ 的 $M(q)$ 矩阵，直接以 $O(n)$ 复杂度算出加速度。

**杀手级工业应用——重力补偿与零力示教 (Gravity Compensation & Kinesthetic Teaching)**：
如果控制器在每个控制周期（如 $1000\,\text{Hz}$）仅读取当前关节角 $q$，用 RNEA（令 $\dot{q}=\ddot{q}=0$）算出重力项并下发力矩指令（常配合微小虚拟粘性阻尼 $B\dot{q}$ 提升手感）：

$$
\tau_{\text{cmd}} = g(q) - B\dot{q}
$$

代入动力学方程得：$M(q)\ddot{q} + C(q,\dot{q})\dot{q} + B\dot{q} = J^T(q)\mathcal{F}_{\text{human}}$！
重力项 $g(q)$ 被完美抵消！原本重达 20 公斤的钢铁机械臂瞬间仿佛置身太空微重力舱：**松手时它能稳稳悬停在空中任意姿态，人手轻轻一推它就顺滑跟随**——这正是工业机器人“拖动示教编程”与具身智能 ALOHA 主臂轻盈遥操作手感的底层核心机密！

---

## 7. 工业界高频踩坑指南

| # | 踩坑重灾区 | 典型翻车症状 | 根因诊断与专家级解决方案 |
| :---: | :--- | :--- | :--- |
| 1 | **Standard DH 与 Modified DH 混用** | FK 算出的末端位置与仿真器/真机示教器相差十几厘米，且随关节转动误差非线性变化 | 查清厂家文档使用的是原版 DH（如 UR 系列）还是 Craig 改进 DH（如 Franka Panda）；强烈建议统一迁移至 URDF/MJCF 树或 PoE 旋量表示，并跑 100 组随机角与仿真器对齐断言 |
| 2 | **旋量顺序 `[v; ω]` vs `[ω; v]` 搞反** | `Ad_T` 转换雅可比后线速度与角速度错位，IK 第一步就朝荒谬方向发散 | 在本仓库 `transforms.py`、Pinocchio、ROS 2 中一律为 **`[v; ω]`**；抄写 *Modern Robotics* 公式时必须交换上下 3 行及 `Ad_T` 分块 |
| 3 | **把空间旋量 $v_s$ 当成末端线速度 $\dot{p}$** | 用 $J_s(q)\dot{q}$ 的前 3 行做末端直线速度伺服，夹爪走出了诡异的圆弧而非直线 | $v_s = \dot{p} - \omega_s \times p_{\text{ee}}$ 包含原点杠杆项！做笛卡尔位置控制请用物体雅可比 $J_b(q)$ 或基座对齐几何雅可比 $J_0(q)$ |
| 4 | **奇异位形附近直接调 `np.linalg.pinv(J)`** | 机械臂伸直或第 5 轴过零点瞬间，电机发出刺耳啸叫并触发 `Joint Velocity Limit Exceeded` 急停保護 | 严禁裸用伪逆！至少使用阻尼最小二乘 DLS（如 $\lambda \in [0.01, 0.05]$，或根据最小奇异值自适应开启动态阻尼），生产环境首选带速度硬约束的 QP-IK |
| 5 | **IK 连续轨迹跟踪发生“多解翻转 (Branch Switching)”** | 末端明明只要求平移 $1\,\text{cm}$，机械臂手肘却突然猛烈甩动 $180^\circ$ 切到另一组逆解 | 解析 IK 必须按 $\|q_{\text{sol}} - q_{\text{curr}}\|_2$ 选离当前关节角最近的一支；数值 IK 必须以**上一帧关节角 $q_{t-1}$ 作为热启动初值 (Warm-Start)**，切勿每帧从零位冷启动 |
| 6 | **用欧拉角差值 `rpy_des - rpy_cur` 做 IK 姿态误差** | 目标姿态俯仰角接近 $\pm 90^\circ$ 或跨过 $\pm \pi$ 边界时，IK 死循环震荡或反向狂转一圈 | 永远用李代数对数映射计算三维旋转误差：$e_\omega = \text{so3\_log}(R_{\text{cur}}^T R_{\text{des}})$（本体系）或 $\text{so3\_log}(R_{\text{des}} R_{\text{cur}}^T)$（基座系） |
| 7 | **重力补偿符号或基座安装倾角搞反** | 一开启重力补偿，机械臂不仅没悬停，反而以 **2 倍重力加速度** 狠狠砸向桌面！ | 确认动力学库定义的是 $+\tau_g$ 还是 $-\tau_g$：首次真机上电测试重力补偿时，**必须手扶机械臂、限制最大电流为 20%，先打印静态力矩方向与预期托举方向比对**；倾斜/倒装基座务必更新世界重力向量 $g_0$ |
| 8 | **URDF 惯性张量参考系写错或非正定** | 动力学仿真刚启动就报 `Inertia matrix not positive definite` 或连杆诡异自旋发散 | URDF 中 `<inertial>` 的惯性矩阵是**相对于质心坐标系 (`<inertial><origin>`) 而非关节原点**定义的！且必须满足正定性与三角不等式 $I_{xx} + I_{yy} \ge I_{zz}$ |
| 9 | **随意拆写 $C(q,\dot{q})$ 导致 $\dot{M}-2C$ 失去斜对称性** | 基于能量/无源性的自适应控制或阻抗控制器在高速运动下意外发散 | 满足 $C(q,\dot{q})\dot{q} = c(q,\dot{q})$ 的矩阵 $C$ 有无穷多种写法，**唯有严格按克氏符号 (Christoffel Symbols) 定义的 $C$ 才能保证 $\dot{M}-2C$ 斜对称** |
| 10 | **把 IK 离散跳变解直接下发底层高增益电机** | 真机连杆剧烈抖动、谐波减速器咔咔异响甚至过流保护断电 | IK 求出的只是几何目标点，下发 $1000\,\text{Hz}$ 伺服环前必须经过速度限幅（QP-IK）或时间参数化平滑滤波（Phase 6 Minimum-Jerk / Ruckig） |

---

## 8. 总结与下一阶段衔接

### 核心要点回顾

- ✅ **拓扑即树**：URDF（扁平边表）与 MJCF（嵌套 DOM）都将串联机器人建模为刚体连杆与单/多自由度关节组成的树结构。
- ✅ **正运动学双剑合璧**：DH 法紧凑但建系严苛；现代 PoE 指数积公式 $T(q) = e^{[\mathcal{S}_1]q_1}\cdots e^{[\mathcal{S}_n]q_n} M$ 只需零位位姿与全局关节轴，零分支统一旋转与移动关节。
- ✅ **雅可比三位一体**：区分 $J_s$、$J_b$ 与 $J_0$ 的物理参考系；用最小奇异值与可操作度椭球诊断腕/肘/肩奇异；熟记虚功对偶 $\tau = J^T(q)\mathcal{F}$。
- ✅ **工业级 IK 演进**：从局部伪逆 → 抗奇异阻尼最小二乘 (DLS) → 融合关节位置/速度限位、零空间姿态偏置与控制屏障避障的 **QP-IK**。
- ✅ **动力学黄金骨架**：$M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q) = \tau + J^T\mathcal{F}_{\text{ext}}$；牢记 $M \succ 0$ 正定可逆、$\dot{M}-2C$ 斜对称守恒，以及 $\tau = g(q)$ 赋予机器人的零力悬浮魔力。

### 与后续阶段的知识连接图

```text
Phase 2 (运动学与动力学基础)
   │
   ├──▶ Phase 3 (MuJoCo 物理仿真): MJCF 建模、mj_jac 雅可比查询、qfrc_bias (即 C·q̇ + g) 重力前馈补偿
   ├──▶ Phase 5 (三维感知与抓取): 视觉输出 6DoF 抓取位姿 T_grasp ──▶ 调用本章 QP-IK 解算目标关节角
   ├──▶ Phase 6 (规划与现代控制): C-Space RRT* 避障规划 + 笛卡尔阻抗控制 τ = Jᵀ(Kp·e + Kd·ė) + g(q)
   ├──▶ Phase 8 (足式/人形 Sim2Real): 四足单腿解析 IK + 全身动力学控制 (WBC) 二次规划求解器
   └──▶ Phase 9/10 (模仿学习 & VLA): 末端增量动作空间 (Delta EEF) 经高频 DLS/QP-IK 实时转化为电机伺服指令
```

**下一步**：完成本章全部 7 个递进实战脚本后，前往 [Phase 3 — 物理仿真引擎核心 (MuJoCo 3)](../phase-3-physics-simulation/CONCEPT.md)，让我们的运动学与动力学算法在真实接触物理世界中跑起来！

---

## 📖 延伸阅读

- Kevin M. Lynch & Frank C. Park, ***Modern Robotics: Mechanics, Planning, and Control***, Cambridge University Press, 2017（第 4 章正向运动学、第 5 章速度运动学与静力学、第 6 章逆运动学、第 8 章开链动力学 —— 现代旋量法最佳教材）
- Bruno Siciliano et al., ***Robotics: Modelling, Planning and Control***, Springer（几何雅可比、奇异分析与操作空间控制经典权威参考）
- Roy Featherstone, ***Rigid Body Dynamics Algorithms***, Springer, 2008（$O(n)$ 空间代数、RNEA 与 ABA 物理引擎底层圣经）
- Samuel R. Buss, *Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse and Damped Least Squares Methods*, 2004（DLS-IK 与 SVD 奇异值阻尼最通俗清晰的导读短文）
- Stéphane Caron, [`pink`: Python Inverse Kinematics based on Pinocchio](https://github.com/stephane-caron/pink)（基于李群流形与微分 QP-IK 的现代工业开源参考实现）
