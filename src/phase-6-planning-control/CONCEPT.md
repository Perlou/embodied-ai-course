# Phase 6 核心概念：运动规划与现代控制理论

> **一句话定位**：感知告诉机器人“目标在哪里”，而本章解决**“如何绕开复杂障碍平滑过去（运动规划），以及接触硬表面时如何像人类手臂一样柔顺发力而不炸机（现代控制）”**——它是连接高层策略输出与底层电机电流的物理脊梁。

---

## 目录

1. [章节定位与程序员心智映射](#1-章节定位与程序员心智映射)
2. [构型空间 (C-Space) 与碰撞检测加速](#2-构型空间-c-space-与碰撞检测加速)
3. [运动规划双流派：采样规划 vs 轨迹优化](#3-运动规划双流派采样规划-vs-轨迹优化)
4. [时间参数化与平滑轨迹生成](#4-时间参数化与平滑轨迹生成)
5. [经典关节空间控制与冗余操作空间控制 (OSC)](#5-经典关节空间控制与冗余操作空间控制-osc)
6. [具身接触操作的灵魂：笛卡尔阻抗控制](#6-具身接触操作的灵魂笛卡尔阻抗控制)
7. [最优控制导论：LQR 与模型预测控制 (MPC)](#7-最优控制导论lqr-与模型预测控制-mpc)
8. [工业界高频踩坑指南](#8-工业界高频踩坑指南)
9. [总结与下一阶段衔接](#9-总结与下一阶段衔接)

---

## 1. 章节定位与程序员心智映射

很多从深度学习转入具身智能的工程师会问：“既然 Phase 9/10 有端到端模仿学习和 VLA 大模型，为什么还要学经典运动规划与控制理论？”

答案藏在真实机器人的多频分层架构（回顾 [CONCEPTS.md](../../CONCEPTS.md) 第 4 节）里：
1. **底层伺服永远在线**：无论顶层是 $\pi_0$、ACT 还是强化学习策略，它们输出的只是 $20\text{–}50\,\text{Hz}$ 的期望位置或动作块；真正以 $500\text{–}1000\,\text{Hz}$ 驱动电机的永远是本章的 **PID / 笛卡尔阻抗控制器**。不懂阻抗控制，做插孔装配或擦桌子时哪怕差 $2\,\text{mm}$ 也会触发机械臂过载急停。
2. **数据合成引擎底座**：现代具身大模型极其渴求高质量演示数据，工业界广泛使用 **Bi-RRT / CuRobo + Minimum-Jerk** 在仿真中自动生成数百万条无碰撞平滑专家轨迹（如 MimicGen）。
3. **跨代算法同源性**：本章 **MPC 的滚动时域 (Receding Horizon)** 思想，与 Phase 9 Diffusion Policy 的“预测 $T_p$ 步、执行 $T_a$ 步”以及 Phase 11 世界模型在线规划在数学哲学上一脉相承。

在工程概念上，务必先严格区分三个逐级递进的词：
- **路径 (Path)** $q(s),\ s \in [0, 1]$：纯几何无碰撞曲线，没有时间概念；
- **轨迹 (Trajectory)** $q(t), \dot{q}(t), \ddot{q}(t)$：赋予路径时间进度表，满足速度、加速度与加加速度平滑约束；
- **控制 (Control)** $\tau(t)$：高频观测实际状态 $(q, \dot{q})$，实时计算关节力矩抵抗重力、惯性、摩擦与外部接触扰动。

| 软件工程 / 游戏开发概念 | 运动规划与控制对应物 | 核心工程说明 |
| :--- | :--- | :--- |
| 离散网格图寻路 (`Dijkstra` / `A*`) | **高维连续构型空间采样规划 (`RRT` / `RRT*`)** | 7 维连续空间无法建网格，改用随机采样树探索连通性 |
| CSS `cubic-bezier` 动画缓动曲线 | **时间参数化与最小加加速度 (`Minimum-Jerk`)** | 消除折线拐角处的速度阶跃与无穷大加速度冲击 |
| K8s HPA 自动扩缩容 / 自适应限流回路 | **闭环 `PID` + 抗积分饱和 + 动力学前馈** | 靠误差反馈抵抗未知扰动，靠前馈直接预判已知负载 |
| 游戏引擎弹簧—阻尼连接器 (`SpringJoint`) | **笛卡尔阻抗控制 (`Impedance Control`)** | 把刚性铁臂伪装成各向异性虚拟弹簧，实现柔顺接触 |
| 欠定线性系统“特解 + 零空间通解” | **操作空间控制 (`OSC`) 与零空间投影** | 7-DoF 机械臂保持末端纹丝不动的同时，摆动肘部避障/避奇异 |
| 滑动窗口动态规划 / 博弈树滚动前瞻 | **模型预测控制 (`MPC`, Receding Horizon)** | 每步向前推演 $H$ 步带约束最优解，只执行第 1 步后重算 |

---

## 2. 构型空间 (C-Space) 与碰撞检测加速

### 2.1 为什么要把复杂机械臂变成高维空间里的“一个点”？

移动扫地机器人可以在二维平面地图上画圆膨胀来做 `A*` 寻路，但机械臂是一个由多个连杆串联而成的三维铰接体——哪怕夹爪离水杯还有 $20\,\text{cm}$，第三连杆的“手肘”也可能撞上旁边的书架！直接在三维工作空间 ($\mathcal{W} \subset \mathbb{R}^3$) 中为整条手臂几何体做路径搜索极其困难。

Lozano-Pérez 提出的**构型空间 (Configuration Space, $\mathcal{C}$-Space)** 完成了机器人学最优雅的降维抽象：机械臂全身所有点的三维位置由关节角向量 $q \in \mathcal{C} \subseteq \mathbb{R}^n$ 唯一确定。因此，**整台 $n$ 自由度机械臂在 $\mathcal{C}$-Space 中退化为一个没有体积的几何点 $q$**，而三维空间中原本简单的几何障碍物 $\mathcal{O} \subset \mathbb{R}^3$ 则通过正运动学映射膨胀扭曲为复杂的构型障碍区 $\mathcal{C}_{\text{obs}}$：

$$
\mathcal{C}_{\text{obs}} = \big\{ q \in \mathcal{C} \ \big|\ \text{Robot}(q) \cap \mathcal{O} \neq \emptyset \ \text{或发生自碰撞} \big\}, \qquad \mathcal{C}_{\text{free}} = \mathcal{C} \setminus \mathcal{C}_{\text{obs}}
$$

```text
  三维/二维物理工作空间 W (机械臂复杂，障碍物简单)        关节构型空间 C-Space (机械臂是一个点 ●，障碍物扭曲)
        y ▲                                                q₂ ▲
          │       ███ 圆形障碍物 O                            │     ╭──────╮
          │     forearm                                        │    ╱ C_obs  ╲    ● q_goal
          │     ╱───● EE                                      │    ╲ (禁区) ╱  ↗
          │   ●(肘)                                           │     ╰──────╯ ╱ (无碰撞曲线 q(s) ∈ C_free)
          │  ╱ upper arm                                      │      ●────────╯
          └─●──────────────▶ x                                └──────q_start──────────▶ q₁
```

> [!IMPORTANT] 维度灾难与“隐式碰撞预言机”
> 对 7-DoF 机械臂，若每维仅离散化 100 格，显式构建 $\mathcal{C}_{\text{obs}}$ 网格需要 $100^7 = 10^{14}$ 个单元（数百 TB 内存）！因此高维规划器**绝不显式画出 $\mathcal{C}_{\text{obs}}$ 边界**，而是只依赖一个快速的布尔/距离查询黑盒函数：`is_collision_free(q) -> bool`。

### 2.2 工业级碰撞检测三级加速流水线

在整个运动规划耗时中，**碰撞检测通常占到 $70\%\text{–}90\%$**。工程加速遵循从粗到精的三道防线：

1. **包络胶囊体与多球体近似 (Capsule / Multi-Sphere Approximation)**：严禁拿精细渲染用的数万面片 CAD 三角网格直接做碰撞检测！工业界将每个连杆外包一层紧凑的**胶囊体 (Capsule)** 或数十个**球体并集 $\{(c_k(q), r_k)\}_{k=1}^K$**（如 NVIDIA CuRobo 用约 50 个球体精确包络整台 Franka 机械臂）。球体对 Phase 5 构建的 **ESDF 符号距离场** 做碰撞检测仅需一次 $O(1)$ 内存查表：$d_{\text{esdf}}(c_k(q)) > r_k$，不仅能在 GPU 上同时并发校验上万个姿态，而且对关节角 $q$ 处处可微！
2. **自碰撞允许矩阵 (Allowed Collision Matrix, ACM)**：机械臂相邻连杆 $(i, i+1)$ 在关节连接处必然重叠，且许多连杆受关节限位约束永远不可能相撞。离线生成布尔掩码矩阵剔除这些连杆对，可砍掉 75% 以上的自碰撞计算。
3. **连续边二分细分校验 (Edge Bisection Checking)**：采样树连接 $q_a \to q_b$ 时，仅检查两端点无碰撞是不够的——中间过程可能直接“穿墙”越过薄障碍板！必须按最大关节步长阈值 $\Delta q_{\max}$（如 $0.05\,\text{rad}$）插值离散校验；工程技巧是采用**中点二分序**（先查 $0.5$，再查 $0.25, 0.75\dots$），一旦中点撞墙立即短路返回 `False`。

---

## 3. 运动规划双流派：采样规划 vs 轨迹优化

### 3.1 基于采样的规划：RRT、Bi-RRT 与渐近最优 RRT\*

采样规划放弃完备遍历，通过随机撒点构建连通图，具备**概率完备性**（只要有解，采样点数 $N \to \infty$ 时找到解的概率趋于 $1$）。

- **基础 RRT (Rapidly-exploring Random Tree)**：每轮在 $\mathcal{C}$ 中随机采样 $q_{\text{rand}}$（以 $p_{\text{goal}} \approx 5\%\text{–}10\%$ 的概率直接取 $q_{\text{goal}}$ 引导方向），在树中找最近节点 $q_{\text{near}}$，向其迈出固定步长 $\eta$ 得到 $q_{\text{new}}$；若边无碰撞则入树。RRT 的神奇之处在于 **Voronoi 偏置效应**：空白区域边缘节点的 Voronoi 单元体积最大，被随机点命中的概率天然最高，从而驱使树像闪电一样迅速向最空旷未知的空间扩张。
- **双向扩展树 Bi-RRT / RRT-Connect（工业界无障碍点到点首选）**：单棵树在目标位于狭窄箱体内部时极难“撞大运”钻进去。**RRT-Connect** 同时从起点 $q_{\text{start}}$ 和终点 $q_{\text{goal}}$ 生长两棵树 $T_a, T_b$：每当 $T_a$ 扩展出 $q_{\text{new}}$ 后，$T_b$ 立即朝 $q_{\text{new}}$ 贪心连续迈步（`Connect`）直到撞上障碍或两树握手连通，然后交换角色。在 `MoveIt 2` 工业实践中，RRT-Connect 比单向 RRT 快 $10\text{–}50$ 倍！
- **渐近最优 RRT\*（ChooseParent + Rewire 重连机制）**：基础 RRT 规划出的路径往往歪七扭八（已证明即使采样无穷多点，RRT 收敛到最优路径的概率也是 $0$！）。**RRT\*** 在 $q_{\text{new}}$ 周围半径 $r_n = \gamma \big(\frac{\ln n}{n}\big)^{1/d}$ 的超球邻域内增加了两步局部重构：
  1. **择优认父 (`ChooseParent`)**：不盲目连最近点，而是选择邻域内使累计路径代价 $\text{Cost}(q_{\text{near}}) + \|q_{\text{new}} - q_{\text{near}}\|$ 最小且无碰撞的节点作为父节点；
  2. **邻域重连 (`Rewire`)**：反过来检查邻域内其他节点——如果经由新节点 $q_{\text{new}}$ 中转能让某邻居的累计代价变短（$\text{Cost}(q_{\text{new}}) + \|q_{\text{near}} - q_{\text{new}}\| < \text{Cost}(q_{\text{near}})$）且连线无碰撞，则直接断开该邻居原有的旧父边，改认 $q_{\text{new}}$ 为父！

```text
  基础 RRT (随机折线，永不收敛最优)        RRT* 重连机制 (ChooseParent + Rewire)        路径捷径剪枝 (Shortcut Smoothing)
         q_near ●───▶ ● q_new                  q_best ●═══════▶ ● q_new                 ●───────●
               ╱                                     ╱         ║ (Rewire 改认新父!)     │ ╲(直接拉直!)
        ●─────╯                               ●─────╯     ● ◀══╝  ● (断开绕远旧边)       ●───●───●
```

- **路径捷径剪枝 (Shortcut Smoothing)**：工程中 RRT\* 收敛较慢，最实用的黄金组合是**“先用极快的 RRT-Connect 找出一条可行粗路径，再用 50 次随机捷径剪枝拉直”**：随机在折线路径上任取两点，若两点直线插值无碰撞，直接删掉中间所有冗余拐点！短短十几行代码即可在几毫秒内消除 90% 的锯齿：

```python
import random
import numpy as np

def shortcut_smooth(path: list[np.ndarray], edge_free_fn, n_iters: int = 60) -> list[np.ndarray]:
    """随机捷径剪枝：在无碰撞前提下剔除 RRT 折线中间冗余拐点"""
    pts = [q.copy() for q in path]
    for _ in range(n_iters):
        if len(pts) <= 2:
            break
        i, j = sorted(random.sample(range(len(pts)), 2))
        if j - i > 1 and edge_free_fn(pts[i], pts[j]):
            pts = pts[: i + 1] + pts[j:]                    # 直线无碰撞，直接跳过中间所有节点!
    return pts
```

### 3.2 基于轨迹优化的规划：CHOMP / TrajOpt / GPU 并行 CuRobo

另一大流派把整条离散化轨迹 $Q = [q_1, q_2, \dots, q_T]^T \in \mathbb{R}^{T \times n}$ 直接视为连续优化变量，最小化“加速度平滑项 + ESDF 障碍物排斥势场项”：

$$
\min_{Q} \; \underbrace{\frac{1}{2}\sum_{t=1}^{T-1} \| q_{t+1} - 2q_t + q_{t-1} \|_2^2}_{\text{有限差分加速度平滑度}} \;+\; \lambda_{\text{coll}} \sum_{t=1}^{T} \sum_{k=1}^{K} \underbrace{\max\big(0,\ r_k + d_{\text{margin}} - d_{\text{esdf}}(c_k(q_t))\big)^2}_{\text{连杆包络球体侵入安全裕度时的二次惩罚}}
$$

传统单初值轨迹优化（CHOMP、TrajOpt）快且天生平滑，但属于局部非凸优化——若初始直线轨迹恰好穿过一面宽墙中心，梯度可能把轨迹卡死在局部极小值。现代 GPU 并行规划器 **CuRobo (ICRA 2023)** 彻底打破了这一僵局：利用 CUDA 同时从几十条随机种子轨迹出发并行运行 MPPI 采样与 L-BFGS 梯度优化，将 7-DoF 机械臂无碰撞运动规划耗时从 CPU 上的数百毫秒压缩至 **$10\text{–}30\,\text{ms}$**。

| 规划算法 | 完备性 | 路径最优性 | 天然平滑度 | 狭窄通道能力 | 典型耗时 | 工业选型定位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **网格搜索 (`A*`)** | 分辨率完备 | 全局最优 | 差（栅格折线） | 强 | 2D/3D 毫秒，7D 不可算 | 底盘 2D 导航、低维示意 |
| **`RRT-Connect` + 剪枝** | 概率完备 | 次优（剪枝后良好） | 需后接时间参数化 | **强（双向夹击）** | $20\text{–}200\,\text{ms}$ (CPU) | **MoveIt 2 工业传统默认主力** |
| **`RRT*`** | 概率完备 | **渐近全局最优** | 需后接时间参数化 | 强 | $0.5\text{–}3\,\text{s}$ (CPU) | 对路径长度敏感的离线/慢速规划 |
| **`CHOMP` / `TrajOpt`** | ❌ 局部收敛 | 局部最优 | **✅ 原生平滑** | 弱（易陷局部极小） | $50\text{–}300\,\text{ms}$ (CPU) | 开阔桌面微调与局部避障精修 |
| **`CuRobo` (GPU 并行优化)** | 多初值高覆盖 | 近似全局最优 | **✅ 原生满足加加速度约束** | 强（多模态并行） | **$10\text{–}30\,\text{ms}$ (GPU)** | **现代具身大规模数采与实时高频重规划** |

---

## 4. 时间参数化与平滑轨迹生成

### 4.1 为什么几何折线直接发给电机会损毁谐波减速器？

假设规划器给出了一串稀疏关节路点 $[q^{(0)}, q^{(1)}, \dots, q^{(M)}]$。如果直接用分段线性插值匀速连接，在每个路点交接处，关节速度 $\dot{q}(t)$ 发生瞬时阶跃跳变——其导数**加速度 $\ddot{q}(t)$ 与加加速度 (Jerk, $\dddot{q}(t)$) 在数学上是无穷大的狄拉克冲击脉冲 ($\infty$)**！

根据刚体动力学 $\tau = M(q)\ddot{q} + \dots$，无穷大加速度意味着控制器瞬间下发满幅极限电流，激起机械臂悬臂梁结构剧烈高频共振，轻则腕部相机画面糊成一片，重则直接打碎昂贵的谐波减速器柔轮齿！因此，几何路径必须经过**时间参数化 (Time Parameterization)** 转化为至少 $C^2$ 连续（位置、速度、加速度均连续，即加加速度 $\dddot{q}$ 有界）的时间轨迹。

常见时间曲线选型：
- **梯形速度曲线 (Trapezoidal Velocity)**：以 $+a_{\max}$ 匀加速 → $v_{\max}$ 匀速巡航 → $-a_{\max}$ 匀减速（`TOPP-RA` 算法将其推广至任意路径上的时间最优参数化）。时间最快，但加速度在切换点呈方波跳变（$\dddot{q} = \infty$），高速下仍有轻微顿挫；工业伺服升级版为七段 **S 型速度曲线**（限制最大 Jerk）。
- **三次多项式插值 ($C^1$)**：满足起止位置与速度 4 个边界条件，加速度呈线性变化但在多段拼接处可能跳变。
- **五次多项式 / Minimum-Jerk 轨迹 ($C^2$)**：同时锁死起止位置、速度、加速度共 6 个边界条件，平滑度极佳，是机器人灵巧操作与生物运动控制的标准基线。

### 4.2 Minimum-Jerk（最小加加速度 $\dddot{q}$）五次多项式解析推导与代码

神经运动控制经典研究 (Flash & Hogan, 1985) 发现，人类手臂伸手抓杯子的自然运动轨迹，精确对应最小化整段运动中的**加加速度平方积分**：

$$
\min_{q(t)} \; \int_0^T \big\|\dddot{q}(t)\big\|_2^2 \, dt
$$

由变分法欧拉-拉格朗日方程 $\frac{d^3}{dt^3}\big(2\dddot{q}(t)\big) = 0$，立即得到六阶导数恒为零：$\frac{d^6 q(t)}{dt^6} = 0$！这证明**最小加加速度轨迹的精确解析解就是一个五次多项式**：

$$
q(t) = a_0 + a_1 t + a_2 t^2 + a_3 t^3 + a_4 t^4 + a_5 t^5
$$

考虑最经典的点到点静止起停边界条件：$q(0) = q_0,\ \dot{q}(0) = 0,\ \ddot{q}(0) = 0$ 与 $q(T) = q_f,\ \dot{q}(T) = 0,\ \ddot{q}(T) = 0$（其中 $q_0, q_f \in \mathbb{R}^n$，总时长 $T > 0$ 单位 $\text{s}$）。引入归一化无量纲时间相位 $s = t / T \in [0, 1]$：
- 由 $t=0$ 处三项全零立得 $a_0 = q_0,\ a_1 = 0,\ a_2 = 0$；
- 代入 $s = 1$ 处的三阶边界方程求解 $3\times 3$ 线性方程组，即得著名的 **`10-15-6` 黄金平滑律**：

$$
\begin{aligned}
q(t) &= q_0 + (q_f - q_0)\big(10 s^3 - 15 s^4 + 6 s^5\big) && (\text{rad}) \\
\dot{q}(t) &= \frac{q_f - q_0}{T}\big(30 s^2 - 60 s^3 + 30 s^4\big) && (\text{rad/s}) \\
\ddot{q}(t) &= \frac{q_f - q_0}{T^2}\big(60 s - 180 s^2 + 120 s^3\big) && (\text{rad/s}^2)
\end{aligned}
$$

> [!TIP] 如何科学设定总运动时长 $T$？
> 对上式求极值可知，峰值速度出现在正中点 $s = 0.5$，大小为 $|\dot{q}_{\max}| = \frac{15}{8}\frac{|q_f - q_0|}{T} = 1.875\,\bar{v}$；峰值加速度出现在 $s = \frac{3 \mp \sqrt{3}}{6}$，大小为 $|\ddot{q}_{\max}| = \frac{10}{\sqrt{3}}\frac{|q_f - q_0|}{T^2} \approx 5.774\frac{|\Delta q|}{T^2}$。给定各关节物理限幅 $(v_{\max}, a_{\max})$，安全最短时长可直接闭式算出：$T_{\min} = \max_j \max\!\left(\frac{15|\Delta q_j|}{8 v_{\max,j}},\ \sqrt{\frac{10|\Delta q_j|}{\sqrt{3}\,a_{\max,j}}}\right)$！

```python
import numpy as np

def quintic_minimum_jerk_trajectory(
    q0: np.ndarray, qf: np.ndarray, T: float, dt: float = 0.002,
    v0: np.ndarray | None = None, vf: np.ndarray | None = None,
    a0: np.ndarray | None = None, af: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """通用五次多项式最小 Jerk 轨迹生成器（支持任意非零起止速度/加速度边界）
    返回: t [N], q [N, n] (rad), dq [N, n] (rad/s), ddq [N, n] (rad/s^2)
    """
    q0, qf = np.asarray(q0, dtype=float), np.asarray(qf, dtype=float)
    v0 = np.zeros_like(q0) if v0 is None else np.asarray(v0, dtype=float)
    vf = np.zeros_like(q0) if vf is None else np.asarray(vf, dtype=float)
    a0 = np.zeros_like(q0) if a0 is None else np.asarray(a0, dtype=float)
    af = np.zeros_like(q0) if af is None else np.asarray(af, dtype=float)

    c0, c1, c2 = q0, v0, 0.5 * a0
    T2, T3, T4, T5 = T**2, T**3, T**4, T**5
    dq = qf - (c0 + c1 * T + c2 * T2)
    dv = vf - (c1 + 2.0 * c2 * T)
    da = af - 2.0 * c2

    c3 = ( 10.0 * dq - 4.0 * dv * T + 0.5 * da * T2) / T3
    c4 = (-15.0 * dq + 7.0 * dv * T - 1.0 * da * T2) / T4
    c5 = (  6.0 * dq - 3.0 * dv * T + 0.5 * da * T2) / T5

    t = np.arange(0.0, T + 0.5 * dt, dt)[:, None]               # [N, 1]
    q   = c0 + c1*t + c2*t**2 + c3*t**3 + c4*t**4 + c5*t**5
    qd  = c1 + 2*c2*t + 3*c3*t**2 + 4*c4*t**3 + 5*c5*t**4
    qdd = 2*c2 + 6*c3*t + 12*c4*t**2 + 20*c5*t**3
    return t[:, 0], q, qd, qdd
```

---

## 5. 经典关节空间控制与冗余操作空间控制 (OSC)

拿到平滑期望轨迹 $(q_d(t), \dot{q}_d(t), \ddot{q}_d(t))$ 后，控制器必须在每毫秒将误差转化为电机力矩 $\tau \in \mathbb{R}^n$（单位：$\text{N}\cdot\text{m}$）：

```text
                       ┌──────────────────── 逆动力学前馈 (Feedforward) ───────────────────┐
                       │             τ_ff = M(q)q̈_d + C(q, q̇)q̇ + g(q)                     │
  期望轨迹              │                                                                   ▼
 (q_d, q̇_d, q̈_d) ──────┴──▶( + )──▶ e, ė ──▶[ PID + Anti-Windup ]──▶ τ_fb ──▶( + )──▶ τ ──▶[ 机械臂物理本体 ]──┬──▶ (q, q̇)
                             ▲ -                                                                               │
                             └────────────────────────── 1000Hz 关节编码器反馈 ─────────────────────────────────┘
```

### 5.1 关节 PID、抗积分饱和 (Anti-Windup) 与计算力矩动力学补偿

设关节跟踪误差 $e = q_d - q \in \mathbb{R}^n$，标准独立关节 PID 控制律为：

$$
\tau_{\text{PID}} = K_p e + K_i \int_0^t e(\xi)\,d\xi + K_d \dot{e}
$$

- **$K_p$（比例项 = 虚拟扭簧）**：提供拉向目标的恢复力矩，$K_p$ 越大响应越快、稳态误差越小，但过大会引发剧烈超调震荡；
- **$K_d$（微分项 = 虚拟粘滞阻尼器）**：跟速度误差成正比，负责耗散动能、刹车防超调；
- **$K_i$（积分项 = 历史残差累加器）**：消除未建模重力偏差或静摩擦导致的“差一点点不到位”（稳态静差），但引入相位滞后。

**抗积分饱和 (Anti-Windup) 工程防线**：若机械臂移动途中被障碍物挡住，或大幅度运动触发电机最大力矩限幅 $|\tau| \le \tau_{\max}$，误差 $e$ 长期无法归零，积分项 $\int e\,dt$ 会在后台疯狂累加到天文数字（Windup）。一旦障碍撤除或到达目标点（$e=0$），庞大的历史积分余孽会驱使机械臂猛烈过冲砸向反方向！工程实现中**必须对积分累加器做上下限截断 (`np.clip(integral, -i_max, i_max)`)，并在总输出力矩饱和且误差同号时冻结积分累加**。

**计算力矩法 (Computed Torque Control)**：纯 PID 把机械臂已知的重力 $g(q)$ 和耦合惯性 $M(q)$ 全当成“未知外部干扰”去被动死扛，在手臂伸直（转动惯量剧增）与缩回时表现迥异。结合 Phase 2 的拉格朗日动力学模型 $M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q) = \tau$，引入**逆动力学前馈线性化**：

$$
\tau = M(q)\Big(\ddot{q}_d + K_p e + K_d \dot{e}\Big) + C(q, \dot{q})\dot{q} + g(q)
$$

代入动力学方程消去非线性项，因 $M(q) \succ 0$ 可逆，闭环误差方程奇迹般地退化为**完全解耦的二阶常系数线性系统**：

$$
\ddot{e} + K_d \dot{e} + K_p e = 0
$$

只需按期望自然带宽 $\omega_n$（$\text{rad/s}$）设定 $K_p = \omega_n^2 I$，并取**临界阻尼比 $\zeta = 1 \implies K_d = 2\omega_n I = 2\sqrt{K_p}$**，机械臂就能在全工作空间任意姿态下实现最快且零超调的指数收敛！

### 5.2 操作空间控制 (OSC) 与 7-DoF 机械臂零空间投影

为什么现代协作机械臂（如 Franka Panda、KUKA iiwa）和人形机器人手臂普遍设计成 **7 个自由度 (7-DoF)**，比三维空间刚体位姿 $SE(3)$ 的 6 个自由度多出 1 维？

你可以自己做一个动作验证：右手端稳一杯满水保持杯身在空中**位置与姿态纹丝不动**，你的手肘依然可以绕着“肩—腕连线轴”自由上下摆动！这多出来的 1 维冗余度就是**雅可比零空间 (Null-Space)**——用来在精准执行末端主任务的同时，顺便避开侧面障碍物、远离关节限位和奇异点。

Khatib (1987) 提出的**操作空间控制 (Operational Space Control, OSC)** 直接在笛卡尔末端空间对动力学解耦。定义末端操作空间等效惯性矩阵 $\Lambda(q) = \big(J(q) M^{-1}(q) J^T(q)\big)^{-1} \in \mathbb{R}^{6\times 6}$ 以及动力学一致广义逆 $\bar{J}(q) = M^{-1}(q) J^T(q) \Lambda(q) \in \mathbb{R}^{n\times 6}$（满足 $J\bar{J} = I_6$），总控制力矩写为**主任务与零空间次任务的正交叠加**：

$$
\tau = \underbrace{J^T(q)\, \mathcal{F}_{\text{task}}}_{\text{主任务：驱动末端 6DoF 运动/施力}} \;+\; \underbrace{\Big(I_n - J^T(q)\,\bar{J}^T(q)\Big) \tau_{\text{null}}}_{\text{次任务：纯零空间内力矩（对末端加速度贡献严格为 0！）}} \;+\; g(q)
$$

（注：在低速准静态假设 $M(q) \approx I_n$ 下，$\bar{J}$ 简化为标准 Moore-Penrose 伪逆 $J^\dagger = J^T(J J^T)^{-1}$，力矩投影矩阵即写为 $\big(I_n - J^T J^{\dagger T}\big)$；而若在运动学速度层做冗余分解，则投影算子不带转置：$\dot{q} = J^\dagger \mathcal{V}_{\text{task}} + (I_n - J^\dagger J)\dot{q}_{\text{null}}$——**速度层与力矩层差一个转置，切勿混写！**）

常取零空间次任务力矩为拉向舒适基准姿态 $q_{\text{home}}$ 的弱阻尼弹簧：$\tau_{\text{null}} = -k_{p,\text{null}}(q - q_{\text{home}}) - k_{d,\text{null}}\dot{q}$。这样机械臂无论怎么在桌面穿梭，手肘都会自动保持最舒展、离奇异点最远的优雅姿态。

---

## 6. 具身接触操作的灵魂：笛卡尔阻抗控制

### 6.1 为什么高增益纯位置控制擦黑板、插孔必炸？

算一笔触目惊心的物理账：传统工业焊接/搬运机械臂采用高刚度位置伺服，其折算到末端的等效笛卡尔刚度高达 $K_{\text{pos}} \approx 5\times 10^4\,\text{N/m}$。假设机械臂拿着板擦去擦一块刚性白板，而 Phase 5 的深度相机或标定存在哪怕 **$3\,\text{mm}$ ($0.003\,\text{m}$) 的极微小法向深度误差**（期望轨迹落在了白板表面后方 $3\,\text{mm}$ 处）：

$$
F_{\text{contact}} = K_{\text{pos}} \cdot \Delta z = 50,000\,\text{N/m} \times 0.003\,\text{m} = 150\,\text{N} \ (\text{约 } 15\,\text{公斤死顶力！})
$$

更糟的是，如果此时还开启了积分项 $K_i$，接触受阻产生的 $3\,\text{mm}$ 稳态误差会让力矩每秒钟继续暴涨，瞬间触发机械臂急停保护或压碎力传感器！同理，在孔轴间隙仅 $0.1\,\text{mm}$ 的插孔装配 (Peg-in-Hole) 中，$0.5^\circ$ 的姿态倾角误差就会在纯位置控制下产生横向巨大卡死内力（Wedging / Jamming）。

Neville Hogan (1985) 一针见血地指出：**在物理接触发生时，控制器不可能在同一方向上既独裁位置又独裁力；控制器真正应该编程设定的，是机械臂末端对外展现的“动态机械阻抗”（即位置偏差与接触力之间的虚拟弹簧—阻尼关系）！**

### 6.2 笛卡尔阻抗控制律完整推导（直通 Phase 1 李代数！）

想象我们在机械臂真实末端位姿 $T(q) = (R, p) \in SE(3)$ 与期望虚拟平衡位姿 $T_d = (R_d, p_d) \in SE(3)$ 之间，挂上一组**三维平移弹簧—阻尼器**和一组**三维旋转扭簧—阻尼器**：

```text
                   真实刚性白板表面 (z = z_board)
      ═══════════════════╦═══════════════════════════════
                         ║  ▲ 环境支撑反力 F_ext ≈ 4.5 N (温和贴合，绝不炸机!)
              ┌──────────╨──┴──────────┐
              │    板擦真实位置 z       │  ──▶ 沿 X/Y 切向设高刚度 Kp=1200 N/m (精准走字迹轨迹)
              └──────────┬─────────────┘
                         ⌇  ◀── 法向 Z 设低刚度软弹簧 Kp_z = 150 N/m
                         ⌇      故意把虚拟目标点设在白板后方 3cm (z_d = z_board - 0.03m)
                         ●  虚拟目标点 p_d (即使相机深度偏 ±5mm，接触力仅波动 ±0.75N!)
```

1. **构造基座系下的 6D 位姿误差 $e_x \in \mathbb{R}^6$**：
   - **平移误差**：$e_p = p_d - p \in \mathbb{R}^3$（单位：$\text{m}$）；
   - **旋转误差（调用 [Phase 1](../phase-1-spatial-math/CONCEPT.md) 第 5 节李代数对数映射）**：设在基座系（父系）下施加无穷小旋转轴角 $e_R \in \mathbb{R}^3$ 可将当前姿态 $R$ 转到期望姿态 $R_d$，由左乘法则 $\exp([e_R]_\times) R = R_d \implies \exp([e_R]_\times) = R_d R^T$，取对数即得基座系旋转误差向量 $e_R = \log\big(R_d R^T\big)^\vee \in \mathbb{R}^3$（单位：$\text{rad}$）；
   - 合并为 6D 位姿误差与 6D 旋量速度误差（设基座系几何雅可比为 $J(q) \in \mathbb{R}^{6\times n}$）：

$$
e_x = \begin{bmatrix} p_d - p \\ \log(R_d R^T)^\vee \end{bmatrix} \in \mathbb{R}^6, \qquad \dot{e}_x = \mathcal{V}_d - J(q)\dot{q} \in \mathbb{R}^6
$$

2. **虚拟弹簧力旋量经 $J^T(q)$ 映射为关节力矩**：
   根据虚功原理静力学对偶关系 $\tau = J^T \mathcal{F}$，无需在腕部安装昂易碎的六维力传感器，直接写出工业界最核心的**无力传感器笛卡尔阻抗控制律**：

$$
\tau = J^T(q)\Big( K_p e_x + K_d \dot{e}_x \Big) + C(q, \dot{q})\dot{q} + g(q) + \Big(I_n - J^T(q)\bar{J}^T(q)\Big)\tau_{\text{null}}
$$

（在常规中低速操作中常略去较小的科氏力项，简写为 $\tau = J^T(q)\big(K_p e_x + K_d \dot{e}_x\big) + g(q)$。）

### 6.3 分轴各向异性刚度矩阵设计指南与核心代码

阻抗控制的精髓在于对 $6\times 6$ 刚度矩阵 $K_p$ **分轴差异化赋值**：
- **桌面/白板恒力擦拭**：法向 $Z$ 设软（$K_{p,z} = 150\,\text{N/m}$，将虚拟目标 $z_d$ 沉入表面下方 $3\,\text{cm}$ 即可自然产生约 $4.5\,\text{N}$ 恒定擦拭压力，对深度噪声完全免疫！），切向 $X, Y$ 设硬（$K_{p,xy} = 1200\,\text{N/m}$）以精准跟踪图形轨迹；
- **精密孔轴插装 (Peg-in-Hole)**：插入轴 $Z$ 柔和下压，横向平移 $X, Y$ 与俯仰偏航角设软（如 $K_{p,xy} = 200\,\text{N/m},\ K_{p,\text{rot}} = 15\,\text{N}\cdot\text{m/rad}$），一旦销钉碰到孔口倒角，接触斜面分力会自动把“软绵绵”的销钉顺滑导入孔心！
- **任意倾斜表面接触**：若目标表面局部坐标系相对于基座系的姿态为 $R_s \in SO(3)$，先在表面局部系定义对角矩阵 $K_p^{\text{local}}$，再通过块对角旋转张量 $\tilde{R}_s = \text{blkdiag}(R_s, R_s)$ 变换回基座系：$K_p = \tilde{R}_s K_p^{\text{local}} \tilde{R}_s^T$。

```python
import numpy as np

def so3_log_vec(R: np.ndarray) -> np.ndarray:
    """SO(3) 对数映射: 3x3 旋转矩阵 -> 3D 旋转向量 phi ∈ R^3 (rad)"""
    cos_theta = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-6:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return (theta / (2.0 * np.sin(theta))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]
    )

def cartesian_impedance_torque(
    p: np.ndarray, R: np.ndarray,               # 当前末端位置 [3] (m) 与姿态 [3, 3] (基座系)
    p_d: np.ndarray, R_d: np.ndarray,           # 期望末端位置 [3] (m) 与姿态 [3, 3] (基座系)
    J: np.ndarray, dq: np.ndarray,              # 基座系几何雅可比 [6, n] 与关节角速度 [n] (rad/s)
    bias_torque: np.ndarray,                    # 重力+科氏力补偿项 g(q)+C(q,dq)dq [n] (如 MuJoCo qfrc_bias)
    kp_diag: np.ndarray,                        # 6维对角刚度 [kx, ky, kz, krx, kry, krz]
    v_d: np.ndarray | None = None,              # 期望末端 6D 旋量速度 [6]
) -> np.ndarray:
    """计算 6DoF 笛卡尔阻抗控制关节力矩 τ ∈ R^n (N·m)"""
    e_pos = p_d - p                                         # [3] 平移误差 (m)
    e_rot = so3_log_vec(R_d @ R.T)                          # [3] 基座系李代数旋转误差 (rad)，注意是 R_d @ R.T!
    e_x = np.concatenate([e_pos, e_rot])                    # [6]
    v_curr = J @ dq                                         # [6] 当前末端旋量速度
    de_x = (np.zeros(6) if v_d is None else v_d) - v_curr

    kd_diag = 2.0 * np.sqrt(kp_diag)                        # 经验阻尼设计
    wrench_cmd = kp_diag * e_x + kd_diag * de_x             # [6] 虚拟弹簧阻尼力旋量 [Fx,Fy,Fz,Tx,Ty,Tz]
    return J.T @ wrench_cmd + bias_torque                   # [n] 关节控制力矩 (N·m)
```

---

## 7. 最优控制导论：LQR 与模型预测控制 (MPC)

当系统存在强动力学耦合与欠驱动特性（如倒立摆、双足人形平衡、推挪滑动积木），或必须严格遵守电机饱和力矩与动态避障不等式约束时，手工凑试 PID 参数不再奏效，我们需要把控制升级为**在线数学规划问题**。

### 7.1 线性二次调节器 (LQR)：用黎卡提方程自动权衡误差与能耗

考虑局部线性化后的离散时间状态空间方程（状态 $x_t \in \mathbb{R}^{d_x}$，控制输入 $u_t \in \mathbb{R}^{d_u}$）：

$$
x_{t+1} = A x_t + B u_t, \qquad J = \sum_{t=0}^{\infty} \big( x_t^T Q x_t + u_t^T R u_t \big)
$$

其中半正定矩阵 $Q \succeq 0$ 惩罚状态跟踪偏差，正定矩阵 $R \succ 0$ 惩罚控制能量消耗（避免输出过猛力矩）。通过贝尔曼动态规划向后递推，最优价值函数呈二次型 $V^*(x) = x^T P x$，其中对称正定矩阵 $P$ 满足**离散代数黎卡提方程 (DARE)**：

$$
P = Q + A^T P A - A^T P B \big(R + B^T P B\big)^{-1} B^T P A
$$

求得不动点 $P$ 后，全局最优状态反馈控制律就是一行简洁的矩阵乘法：

$$
u_t^* = -K x_t, \qquad K = \big(R + B^T P B\big)^{-1} B^T P A \in \mathbb{R}^{d_u \times d_x}
$$

工程师不再需要盲调几十个交叉耦合的增益——只需根据物理直觉调节对角权重（例如“位置误差容忍 $1\,\text{cm}$、最大力矩预算 $10\,\text{N}\cdot\text{m}$”，按布赖森法则设 $Q_{ii} = 1 / e_{\max,i}^2,\ R_{jj} = 1 / u_{\max,j}^2$），黎卡提方程就会结合物理模型 $(A, B)$ 自动算出最优全状态反馈矩阵 $K$！

```python
import numpy as np

def solve_discrete_lqr(
    A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray,
    max_iters: int = 500, tol: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """值迭代求解离散代数黎卡提方程 (DARE)，返回最优反馈增益 K [d_u, d_x] 与代价矩阵 P"""
    P = Q.copy()
    for _ in range(max_iters):
        BtP = B.T @ P
        K = np.linalg.solve(R + BtP @ B, BtP @ A)
        P_next = Q + A.T @ P @ (A - B @ K)
        if np.max(np.abs(P_next - P)) < tol:
            P = P_next
            break
        P = P_next
    K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    return K, P
```

然而，经典 LQR 有一个致命软肋：**无法显式处理不等式硬约束**（如 $|u_t| \le \tau_{\max}$、关节限位、障碍物禁区 $g(x_t) \ge 0$）。一旦误差较大算出超限力矩被硬截断，LQR 的最优性与稳定性保证瞬间瓦解。

### 7.2 模型预测控制 (MPC)：滚动时域前瞻优化与现代具身共鸣

**模型预测控制 (Model Predictive Control, MPC)** 在每个控制周期测量当前真实状态 $x_{\text{curr}}$，显式求解一个未来有限 $H$ 步（预测时域 Horizon）的带约束数值优化问题：

$$
\begin{aligned}
\min_{u_{0:H-1},\, x_{0:H}} \quad & \|x_H - x_H^{\text{ref}}\|_{Q_f}^2 + \sum_{k=0}^{H-1} \Big( \|x_k - x_k^{\text{ref}}\|_Q^2 + \|u_k\|_R^2 \Big) \\
\text{s.t.} \quad & x_0 = x_{\text{curr}}, \quad x_{k+1} = f(x_k, u_k) \quad (\forall k = 0, \dots, H-1) \\
& x_{\min} \le x_k \le x_{\max}, \quad u_{\min} \le u_k \le u_{\max}, \quad d_{\text{obs}}(x_k) \ge d_{\text{safe}}
\end{aligned}
$$

```text
  当前时刻 t (测量真实状态 x_curr)
      │
      ├──▶ 在大脑物理模型 f(x,u) 中向前推演 H 步，求解满足力矩上限与避障约束的最优序列 [u₀*, u₁*, ..., u_{H-1}*]
      ├──▶ 【铁律】只下发执行第 1 步动作 u₀*！(丢弃 u₁*..u_{H-1}*)
      ▼
  下一时刻 t+1 (测量包含真实摩擦/外力扰动的新状态 x_{t+1})
      └──▶ 窗口向右平移 1 步 [t+1, t+1+H]，带着最新现实反馈重新规划！ (Receding Horizon 滚动时域闭环)
```

为什么费劲算出 $H$ 步却只执行第 $1$ 步？
- **看 $H$ 步是为了“远见”**：如果不看未来 $H$ 步，高速运动的机械臂或四足机器人等到贴近障碍物再踩刹车，受限于有限减速力矩 $u_{\max}$ 必然撞墙；
- **只走 $1$ 步重算是为了“闭环抗扰”**：内部模型 $f(x, u)$ 永远不可能 100% 等于真实世界，每步用真实传感器测量重置起点 $x_0 = x_{\text{curr}}$，就把开环轨迹优化变成了极强鲁棒性的闭环反馈控制器！

> [!NOTE] 贯穿全课程的深刻架构共鸣：从经典 MPC 到 Diffusion Policy 与世界模型
> 请把这里的滚动时域框图刻在脑海里：
> - 当线性系统配二次代价与线性不等式约束时，MPC 化为一个凸二次规划 (**Convex QP**，四足机器人 MIT Cheetah 用 `OSQP` 每 $2\,\text{ms}$ 解一次足端反力）；非线性平滑动力学用 **iLQR / DDP**；含非连续接触的复杂动力学则用基于 GPU 随机采样的 **MPPI**。
> - 到了 [Phase 9](../phase-9-imitation-learning/CONCEPT.md)，**Diffusion Policy / Flow Matching** 预测 $T_p = 16$ 步动作块、仅执行前 $T_a = 8$ 步便读取新图像重规划——这本质上就是**把昂贵的在线物理优化摊薄蒸馏进了神经网络前向推理的神经滚动时域控制**！
> - 到了 Phase 11，**TD-MPC2** 与具身世界模型把解析公式 $f(x_k, u_k)$ 替换为学出来的深度隐空间状态转移模型 $z_{k+1} = f_\theta(z_k, a_k)$，在潜空间里直接做 MPPI 滚动前瞻规划，完美闭合了现代控制理论与深度生成模型的百年回环！

---

## 8. 工业界高频踩坑指南

| # | 坑 | 典型症状 | 根因与工程解决方案 |
| :---: | :--- | :--- | :--- |
| 1 | **把 RRT 折线路径直接下发高频伺服** | 机械臂在每个拐点发出剧烈“咔哒”撞击声，机身颤抖甚至报错停机 | 折线拐角处速度不连续（加速度脉冲无穷大）；必须先跑捷径剪枝 (`Shortcut`)，再经 `Minimum-Jerk` 或 `TOPP-RA` 时间参数化生成 $500\,\text{Hz}$ 平滑序列 |
| 2 | **采样规划只查节点不查连边内点** | 仿真回放发现机械臂小臂直接“穿模”越过了薄隔板 | 两离散构型无碰撞不代表连线无碰撞；必须以步长 $\le 0.05\,\text{rad}$ 对边做二分连续碰撞校验 |
| 3 | **阻抗姿态误差把 $R_d R^T$ 写反成 $R^T R_d$** | 初始姿态尚正常，末端绕 Z 轴转 $90^\circ$ 后稍微偏离就会疯狂扭转失控 | $R^T R_d$ 的对数落在**末端局部系**，而左乘基座系雅可比转置 $J_{\text{base}}^T$ 要求旋量必须在**基座系**！务必统一坐标系（或改用物体雅可比 $J_{\text{body}}^T$ 配 $R^T R_d$），切勿拿欧拉角直接相减 |
| 4 | **PID 微分项直接用位置一阶差分** | 电机静止时发出刺耳高频电流啸叫并迅速发烫 | 编码器微小量化噪声 $\Delta q$ 除以 $dt=0.001\,\text{s}$ 被放大 1000 倍！应优先读取驱动器底层测速估计值，并对速度信号套一层一阶/二阶巴特沃斯低通滤波 |
| 5 | **接触任务开启高 $K_i$ 或漏写 Anti-Windup** | 擦拭或插孔受阻几秒后，机械臂突然猛烈弹射砸坏夹爪 | 接触约束阻止位置到达虚拟目标，积分项无限膨胀；**接触柔顺控制中一律令 $K_i = 0$**（靠调低虚拟平衡点深度控制法向力），自由空间 PID 必须加积分限幅 |
| 6 | **低频循环下设置过高阻抗刚度 $K_p$** | 夹爪一碰到硬桌面就像拍皮球一样越弹越高直至发散 | 离散采样零阶保持器引入相位滞后，刚度 $K_p$ 与控制周期 $\Delta t$ 乘积超过无源性稳定边界；高刚度阻抗环必须下沉在 $500\text{–}1000\,\text{Hz}$ 实时线程运行，切勿写在 $20\,\text{Hz}$ Python 视觉主循环里 |
| 7 | **动力学重力补偿漏算末端夹爪与抓取物质量** | 一切换到零力拖动或软阻抗模式，机械臂瞬间“低头”砸向桌面 | URDF 默认不含自研夹爪或刚抓起的 $500\,\text{g}$ 保温杯；必须辨识负载质量与质心写入工具负载参数（或叠加在线外部力矩观测器补偿） |
| 8 | **零空间投影矩阵混淆速度层与力矩层** | 想在零空间摆动手肘，结果末端夹爪跟着大幅度晃动跑偏 | 运动学速度层零空间是 $(I - J^\dagger J)$，而**动力学力矩层零空间必须带转置：$(I - J^T \bar{J}^T)$**！写完务必断言检验 `J @ M_inv @ null_torque == 0` |
| 9 | **MPC 预测步数 $H$ 过短引发“短视无解”** | 高速接近障碍物时 QP 求解器突然抛出 `Infeasible` 崩溃 | $H \cdot \Delta t$ 小于物理最短制动时间；需增大预测视野（或采用前密后疏的非均匀时间步长），并在代价中加入软约束松弛变量防崩溃 |
| 10 | **把仿真调好的 $K_p, K_d$ 原封不动搬上真机** | MuJoCo 里丝滑无比，上真机一上电就高频震颤 | 仿真关节默认无静摩擦与谐波柔轮弹性，真机自带较大物理阻尼与关节扭矩滤波延迟；真机上电务必遵循**“先开纯重力补偿手动拖动验证 → 从 1/10 小刚度逐步上调”**的安全铁律 |

---

## 9. 总结与下一阶段衔接

### 核心要点回顾

- ✅ 构型空间 ($\mathcal{C}$-Space) 将 $n$ 自由度机械臂坍缩为一个点 $q \in \mathbb{R}^n$；工程上用连杆多球体/胶囊体近似配 ESDF 查表实现微秒级可微碰撞检测
- ✅ 采样规划（`RRT-Connect` 快速找路 + `RRT*` 重连寻优 + 捷径剪枝）擅长全局复杂绕障；轨迹优化（`CuRobo` GPU 并行多初值）兼顾原生平滑与毫秒级实时性
- ✅ 几何折线必须经时间参数化平滑：`Minimum-Jerk` 五次多项式（`10-15-6` 法则）消除加速度跳变，保护减速器与视觉稳定性
- ✅ 计算力矩法用逆动力学前馈抵消已知的 $M(q), C(q,\dot{q}), g(q)$，将耦合非线性机械臂化为全局临界阻尼线性系统；`OSC` 零空间投影 $(I - J^T \bar{J}^T)$ 解锁 7-DoF 冗余避障与避奇异
- ✅ 物理接触操作严禁纯高增益位置死顶！笛卡尔阻抗控制 $\tau = J^T(K_p e_x + K_d \dot{e}_x) + g(q)$（旋转误差用李代数 $\log(R_d R^T)$）通过“法向软、切向硬”优雅驯服擦拭与精密装配
- ✅ LQR 用黎卡提方程自动导出最优线性状态反馈；MPC 用“预测 $H$ 步带约束未来、只执行第 1 步后滚动重算”奠定了现代滚动时域决策范式

### 与前后阶段的连接

```text
Phase 2 (雅可比/拉格朗日动力学) + Phase 5 (6DoF 抓取位姿与 ESDF 障碍场)
                             │
                             ▼
             Phase 6 (运动规划与现代控制理论)
                             │
     ┌───────────────────────┼───────────────────────┐
     ▼                       ▼                       ▼
 Phase 7 / 8             Phase 9 / 10            Phase 11 / 12
关节 PD / 阻抗层作为    Minimum-Jerk 合成演示；   MPC 滚动优化直接升级为
RL 策略底层动作执行器； 动作分块 Receding Horizon TD-MPC2 隐空间世界模型规划；
全身控制 (WBC) 承接 OSC 与柔顺动作空间一脉相承    阻抗+安全限幅守护真机 HIL-SERL
```

至此，我们已经完全掌握了基于显式几何模型与解析物理方程的感知、规划与柔顺控制闭环。但当面对极度非结构化的接触动态（如四足盲踏碎石、灵巧手在掌心转魔方、揉捏软布料），手工编写物理接触规则变得捉襟见肘——接下来，我们将踏入数据驱动的**强化学习与高并发 GPU 物理训练世界**！

**下一步**：[Phase 7 — 机器人强化学习与高并发训练](../phase-7-robot-rl/CONCEPT.md)

---

## 📖 延伸阅读

- Kevin Lynch & Frank Park, *Modern Robotics: Mechanics, Planning, and Control*, Chapters 9–11（轨迹生成、运动规划与机器人控制）
- Neville Hogan, *Impedance Control: An Approach to Manipulation (Parts I–III)*, ASME Journal of Dynamic Systems, Measurement, and Control, 1985（阻抗控制开山之作）
- Oussama Khatib, *A Unified Approach for Motion and Force Control of Robot Manipulators: The Operational Space Formulation*, IEEE JRA, 1987（操作空间控制与动力学一致零空间经典）
- Karaman & Frazzoli, *Sampling-based Algorithms for Optimal Motion Planning* (RRT\* / PRM\*), IJRR, 2011
- Flash & Hogan, *The Coordination of Arm Movements: An Experimentally Confirmed Mathematical Model*, Journal of Neuroscience, 1985（Minimum-Jerk 轨迹理论源头）
- Sundaralingam et al., *CuRobo: Parallelized Collision-Free Robot Motion Generation*, ICRA, 2023（现代 GPU 并行轨迹优化标杆）
- Russ Tedrake, *Underactuated Robotics* (MIT 6.832 在线教材), Chapters 8 & 10（LQR、轨迹优化与模型预测控制）—— `underactuated.mit.edu`
