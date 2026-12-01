# Phase 3 核心概念：物理仿真引擎核心 (MuJoCo & Gymnasium)

> **一句话定位**：物理仿真器是具身智能的“可回滚沙盒内核”与“无限合成数据工厂”——它将 Phase 2 的连续拉格朗日动力学离散化为毫秒级接触凸优化步进，并向上暴露出标准化的视觉—本体—动作闭环接口。

---

## 目录

1. [章节定位与程序员心智映射](#1-章节定位与程序员心智映射)
2. [主流具身仿真器横评与底层架构](#2-主流具身仿真器横评与底层架构)
3. [MJCF 建模精髓：连杆树、自由度流形与碰撞几何](#3-mjcf-建模精髓连杆树自由度流形与碰撞几何)
4. [驱动器抽象、传感器与刚性积分器选型](#4-驱动器抽象传感器与刚性积分器选型)
5. [接触力学核心：为什么夹爪总是抓不住滑掉？](#5-接触力学核心为什么夹爪总是抓不住滑掉)
6. [视觉仿真：双视角相机、深度反解与坐标系翻转](#6-视觉仿真双视角相机深度反解与坐标系翻转)
7. [标准 Gymnasium 环境封装与遥操作数采状态机](#7-标准-gymnasium-环境封装与遥操作数采状态机)
8. [工业界高频踩坑指南](#8-工业界高频踩坑指南)
9. [总结与下一阶段衔接](#9-总结与下一阶段衔接)

---

## 1. 章节定位与程序员心智映射

在 Phase 1 与 Phase 2 中，我们推导出自由空间中刚体变换链与无接触拉格朗日动力学方程 $M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q) = \tau$。然而，一旦机械臂夹爪触碰桌面上的马克杯，系统就瞬间涌现出几十个**不等式单边接触约束**（不能穿透表面）与**非线性静/动摩擦锥约束**——此时解析闭式解不复存在，必须依靠物理仿真引擎在每个毫秒级时间步内求解带约束的动力学优化问题。

对于熟悉编译器、数据库内核与图形渲染管线的资深程序员，MuJoCo（**Mu**lti-**Jo**int dynamics with **Co**ntact）的底层设计哲学堪称工业级 C 语言系统工程的典范：

| 软件工程 / 系统架构概念 | 物理仿真引擎 (MuJoCo) 对应物 | 说明 |
| :--- | :--- | :--- |
| 编译期 AST / 只读字节码 (`.rodata`) | **`mjModel`（静态编译拓扑）** | XML 解析编译后的连杆树、惯量、几何体、接触参数，仿真全程**只读且可跨线程安全共享** |
| 进程上下文 / 协程栈快照 (`Context`) | **`mjData`（纯动态状态缓冲区）** | 集中存放所有随时间变化的物理量（`qpos`, `qvel`, `ctrl`, `xpos`, `efc_force`），无任何隐藏全局静态变量 |
| 纯函数状态转移 `s' = f(code, s, u)` | **`mujoco.mj_step(model, data)`** | 给定相同的 `mjData` 输入快照，输出比特级 100% 确定性复现；天然契合多核/GPU 并行与在线轨迹回滚 |
| CSS 样式级联继承 (`class` / 默认属性) | **MJCF `<default>` 类继承树** | 统一定义一类电机阻尼、摩擦参数与视觉材质，消除 URDF 上千行重复粘贴的样板代码 |
| 图形学碰撞包围盒与图层掩码 | **`contype` / `conaffinity` 位掩码 + CoACD** | 用按位与过滤无效自碰撞；把凹网格离线分解为凸包集合以加速 GJK/EPA 窄相碰撞检测 |
| OpenGL Framebuffer 与深度缓冲 | **`mujoco.Renderer` + z-buffer 反线性化** | 离屏渲染输出 RGB 与非线性深度缓冲，需结合近远裁剪面还原物理米制深度 |
| 面向接口编程 / 契约测试 (`Interface`) | **`Gymnasium` 标准环境 (`reset`/`step`)** | 屏蔽底层千赫兹物理子步细节，向 RL / 模仿学习暴露统一的 `(obs, reward, terminated, truncated, info)` |

> [!NOTE] 本章单位与符号约定（严格对齐 [CONCEPTS.md](../../CONCEPTS.md)）
> 物理引擎内部全部采用 **SI 国际单位制**：长度用米 ($\text{m}$)、质量用千克 ($\text{kg}$)、时间用秒 ($\text{s}$)、力用牛顿 ($\text{N}$)、力矩用牛·米 ($\text{N}\cdot\text{m}$)；代码中旋转关节状态 `qpos` / `qvel` 一律为**弧度 ($\text{rad}$) 与弧度每秒 ($\text{rad/s}$)**，四元数统一为 **`wxyz`** 顺序（注意：MJCF XML 文本标签默认允许用角度写配置，除非显式声明 `<compiler angle="radian"/>`——本课程强烈建议始终开启 `angle="radian"`！）。

---

## 2. 主流具身仿真器横评与底层架构

### 2.1 两大底层分水岭：坐标系选型与接触求解哲学

为什么游戏引擎（如早期 Unity PhysX 3 / Bullet 默认模式）拿来做多关节机械臂精密插孔和灵巧手抓取时经常“关节脱臼”或“物块穿透抖动”，而机器人学界几乎清一色转向 MuJoCo 与 Isaac Lab？核心差异在于两个底层数学抉择：

1. **笛卡尔最大坐标 (Maximal Coordinates) vs 广义关节坐标 (Generalized Coordinates)**：
   - **最大坐标**：把 $N$ 个连杆全部当作独立的 6 自由度刚体（共 $6N$ 维状态），再用双边代数约束硬拉住相邻连杆。一旦受到剧烈碰撞冲击，约束求解残差会直接表现为**机械臂关节在视觉上裂开错位**。
   - **广义坐标（MuJoCo / SAPIEN / Isaac Lab `Articulation`）**：状态直接定义在最小自由度的关节流形 $q \in \mathcal{Q}$ 上（6 轴机械臂就只有 6 个数），从数据结构根源上**绝对不可能发生关节脱臼**，且能用 $O(N)$ 羽石铰接体算法 (Featherstone ABA / RNEA) 极速求解惯性矩阵 $M(q)$。
2. **硬接触线性互补 (LCP) vs 凸优化软接触模型 (Convex Soft Contact)**：
   - 经典刚体力学假设接触完全刚性，导出带摩擦的非线性互补问题（NP-hard，近似线性化为多面体摩擦锥 LCP 后仍可能无解或在多点接触时高频跳变）。
   - Emanuel Todorov 在 MuJoCo 中开创性地放松了绝对刚性假设：将接触力建模为与微小穿透深度相关的**严格凸二次/锥规划优化问题**。这不仅保证了牛顿法在 3–10 次迭代内全局二次收敛，还赋予了动力学天然的连续可微性与逆动力学可解性。

### 2.2 六大主流具身仿真平台对比矩阵

| 仿真平台 | 坐标表征 | 接触求解器 | 计算后端 | 单机吞吐量级 (Steps/s) | 渲染与视觉保真度 | 工业界核心定位与适用场景 |
| :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **MuJoCo 3 (C++)** | 广义坐标 | 凸优化软接触 | CPU (多线程) | $10^4 \sim 5\times 10^5$ | OpenGL 光栅化（轻量极快） | **算法原型、接触物理基准、模仿学习遥操作与评测事实标准** |
| **MuJoCo MJX** | 广义坐标 | 凸优化软接触 | **JAX GPU/TPU** | **$10^6 \sim 10^7+$** | Madrona / 外部批量渲染 | **Phase 7/8 足式/人形/灵巧手纯状态千级环境 RL 极速训练** |
| **NVIDIA Isaac Lab** | 广义坐标 (PhysX 5) | TGS / PGS 迭代 | **CUDA GPU** | **$10^6+$** | **RTX 实时光线追踪** | 大规模并行视觉 RL、高逼真材质光照 Sim-to-Real 合成数采 |
| **ManiSkill3 (SAPIEN)** | 广义坐标 | PhysX 5 GPU | **CUDA GPU** | **$10^5 \sim 10^6$** | Vulkan 批量并行光栅/光追 | **高吞吐视觉+点云模仿学习/RL 基准**（单卡带相机每秒数万帧） |
| **PyBullet** | 混合/羽石算法 | PGS / LCP | CPU | $10^3 \sim 2\times 10^4$ | TinyRenderer / OpenGL | 早期开源教学常用，接触稳定性较弱，新项目已逐步迁往 MuJoCo 3 |
| **Genesis / Drake** | 广义 + MPM 柔体 | 凸优化 / 严格水密接触 | GPU / CPU | 视刚柔混合而定 | 光追 / 工程可视化 | Genesis 主打刚柔流体统一仿真；Drake（MIT）主打严格控制理论验证 |

### 2.3 `mjModel` 与 `mjData` 分离架构及两阶段步进管线

MuJoCo 最精妙的工程设计是将整个物理世界拆分为**不可变拓扑 `mjModel`** 与**纯状态工作区 `mjData`**，并将单步推进 `mj_step(m, d)` 拆解为依赖于位置的 `mj_step1` 与依赖于控制力矩的 `mj_step2`：

```text
  MJCF XML / URDF ──(mj_loadXML 编译)──▶ ┌────────────────────────────────────┐
                                         │        mjModel (静态只读常量)        │
                                         │ nq, nv, nu, body_mass, geom_size,  │
                                         │ jnt_axis, solref, solimp, cam_fovy │
                                         └─────────────────┬──────────────────┘
                    ┌──────────────────────────────────────┼──────────────────────────────────────┐
                    ▼                                      ▼                                      ▼
        ┌───────────────────────┐              ┌───────────────────────┐              ┌───────────────────────┐
        │   mjData #0 (主环境)   │              │  mjData #1 (MPPI采样)  │     ...      │  mjData #K (并行Worker)│
        │ qpos[nq], qvel[nv],   │              │ 独立内存块，O(1) 克隆   │              │ 共享同一份 mjModel!   │
        │ act[na],  ctrl[nu]    │              └───────────────────────┘              └───────────────────────┘
        └───────────┬───────────┘
                    │  ═══════════════ mujoco.mj_step(model, data) 单步内部流水线 ═══════════════
                    ▼
   ┌─── mj_step1(m, d)：纯位置/速度依赖阶段 ───────────────────────────────────────────────────────────┐
   │ 1. 正运动学 mj_kinematics：由 qpos 解算所有刚体世界坐标 xpos[nbody,3] 与姿态 xquat[nbody,4]       │
   │ 2. 质心与惯量 mj_comPos + mj_crb：组装关节空间对称正定惯性矩阵 M(q)                               │
   │ 3. 碰撞检测 mj_collision：宽相 AABB 包围盒剔除 ──▶ 窄相几何求交，生成激活接触列表 data.contact     │
   │ 4. 约束组装与被动力：计算接触雅可比 J_c、弹簧阻尼被动力与科氏/重力偏置项 C(q,q̇)q̇ + g(q)             │
   └──────────────────────────────────────────────────┬────────────────────────────────────────────────┘
                                                      │ ◀── 外部控制器可在此精确注入 data.ctrl / xfrc_applied
   ┌─── mj_step2(m, d)：力驱动、接触凸优化与数值积分阶段 ──▼───────────────────────────────────────────────┐
   │ 5. 驱动器计算 mj_fwdActuation：由 ctrl、qpos、qvel 计算广义驱动力 τ_act                           │
   │ 6. 接触凸优化求解 mj_fwdConstraint：利用上一步 efc_force 热启动，牛顿法求解带摩擦约束加速度 qacc    │
   │ 7. 流形数值积分：调用 Euler / RK4 / implicitfast 将 (qvel, qacc) 积分更新至下一时刻 (qpos, qvel)    │
   └───────────────────────────────────────────────────────────────────────────────────────────────────┘
```

正因为没有隐藏状态，我们可以用几十行代码实现**比特级确定性的状态快照保存与平行宇宙前瞻推演**（Phase 11 在线轨迹规划 MPPI 的核心原语）：

```python
import mujoco
import numpy as np

def snapshot_state(model: mujoco.MjModel, data: mujoco.MjData) -> dict[str, np.ndarray]:
    """提取完整马尔可夫物理状态快照（含接触求解器热启动加速度 qacc_warmstart）"""
    return {
        "time": np.array(data.time),
        "qpos": data.qpos.copy(),              # [nq] 广义位置 (m, rad, wxyz四元数)
        "qvel": data.qvel.copy(),              # [nv] 广义速度 (m/s, rad/s)
        "act": data.act.copy(),                # [na] 内部电机/肌肉激活状态
        "qacc_warmstart": data.qacc_warmstart.copy(),  # [nv] 保证接触迭代次数比特级一致
    }

def restore_state(model: mujoco.MjModel, data: mujoco.MjData, snap: dict[str, np.ndarray]) -> None:
    """回滚物理宇宙，并调用 mj_forward 立即同步所有派生笛卡尔坐标与传感器读数"""
    data.time = float(snap["time"])
    data.qpos[:] = snap["qpos"]
    data.qvel[:] = snap["qvel"]
    data.act[:] = snap["act"]
    data.qacc_warmstart[:] = snap["qacc_warmstart"]
    mujoco.mj_forward(model, data)             # 关键！不调 mj_forward 则 data.xpos 仍是旧值
```

---

## 3. MJCF 建模精髓：连杆树、自由度流形与碰撞几何

### 3.1 连杆树嵌套结构与 URDF 对比

工业机械臂厂商通常提供 **URDF**（扁平罗列 `<link>` 与 `<joint>`，仅描述单链/树运动学，缺乏摩擦锥、肌腱耦合、灯光相机与多物体场景定义）。MuJoCo 原生格式 **MJCF** 采用直观的 **XML 树状父子嵌套**：子 `<body>` 的 `pos` 与 `quat` 直接定义在父 `<body>` 局部坐标系下，并内建三大核心原语：
- **`<joint>`**：定义该 `<body>` 相对于父节点的运动自由度。**如果一个 `<body>` 内部不写任何 `<joint>`，它就与父节点刚性焊死（零自由度开销）！**
- **`<geom>`**：附着在当前刚体上的几何实体，兼具碰撞检测、自动密度惯量计算 (`density="1000"` 即水密度 $1000\,\text{kg/m}^3$) 与视觉渲染功能。
- **`<site>`**：附着在刚体上的**无质量、无碰撞局部参考系锚点**——专门用于标记末端执行器中心 (`ee_site`)、安装力/触觉传感器或挂接肌腱。

### 3.2 核心数学追问：为什么 `model.nq` 经常不等于 `model.nv`？

初学者打印含桌面抓取物块的场景维度时，总会惊讶地发现 `model.nq = 15`，但 `model.nv = 14`！多出来的 1 维在哪？答案直通 **[Phase 1](../phase-1-spatial-math/CONCEPT.md)** 的旋转流形与李代数理论：

| 关节类型 (`<joint type="...">`) | 物理含义 | 位置维度 `nq` | 速度维度 `nv` | 存储内容与单位 |
| :--- | :--- | :---: | :---: | :--- |
| `hinge`（旋转副） | 绕局部轴单自由度转动 | $1$ | $1$ | $q \in \mathbb{R}\,(\text{rad})$，$\dot{q} \in \mathbb{R}\,(\text{rad/s})$ |
| `slide`（移动副） | 沿局部轴单自由度平移 | $1$ | $1$ | $q \in \mathbb{R}\,(\text{m})$，$\dot{q} \in \mathbb{R}\,(\text{m/s})$ |
| `ball`（球铰副） | 三维旋转 $SO(3)$ | **$4$** | **$3$** | `qpos`: `[qw, qx, qy, qz]`；`qvel`: 局部角速度 $[\omega_x, \omega_y, \omega_z]\,(\text{rad/s})$ |
| **`free` (`<freejoint/>`)** | **空间自由浮动刚体 $SE(3)$** | **$7$** | **$6$** | `qpos`: $[x, y, z, q_w, q_x, q_y, q_z]$；`qvel`: $[v_x, v_y, v_z, \omega_x, \omega_y, \omega_z]$ |

对于桌面上的自由物块（`<freejoint/>`）：
- **位置状态生活在弯曲流形 $\mathbb{R}^3 \times S^3$ 上**：为彻底避开万向节死锁，`qpos` 用 $3\,\text{D}$ 世界坐标平移 $(\text{m}) + 4\,\text{D}$ 单位四元数 **`wxyz`** 共 **7 个浮点数**表征；
- **速度状态生活在平坦切空间（李代数 $\mathfrak{se}(3)$）上**：三维旋转只有 3 个独立瞬时角速度自由度，因此 `qvel` 用 $3\,\text{D}$ 世界系线速度 $(\text{m/s}) + 3\,\text{D}$ **物体局部系**角速度 $(\text{rad/s})$ 共 **6 个浮点数**表征！

因此，在广义坐标下**严禁手写欧氏加法 `qpos + qvel * dt`**！沿着速度旋量在流形上推进位置必须使用李群指数映射积分：

$$
p_{t+1} = p_t + \Delta t \cdot v_t, \qquad q_{t+1} = q_t \otimes \exp\left(\frac{\Delta t}{2} \omega_t\right)
$$

在 MuJoCo 代码中，只需一行内置函数即可安全完成所有关节类型的流形积分：`mujoco.mj_integratePos(model, data.qpos, data.qvel, dt)`。

### 3.3 视觉/碰撞分离、位掩码过滤与凹网格凸分解 (CoACD)

真实机械臂的 CAD 外壳网格动辄数十万个三角面，且充满凹陷结构（如马克杯把手、碗内腔、装配插孔）。工业级 MJCF 建模必须遵守两条铁律：

1. **视觉网格 (`visual`) 与碰撞几何 (`collision`) 彻底分离**：
   利用 `<default>` 定义两套类——视觉网格设 `contype="0" conaffinity="0" group="2"`（仅渲染，零物理开销）；碰撞层优先使用解析原语 (`box` / `capsule` / `cylinder` / `sphere`) 近似连杆，因为解析原语求交只需纳秒级闭式代数运算且法向绝对光滑！
   两几何体 $A, B$ 触发窄相碰撞检测的充要条件是位掩码按位与非零：
   $$\big(\text{contype}_A \ \& \ \text{conaffinity}_B\big) \neq 0 \quad \lor \quad \big(\text{contype}_B \ \& \ \text{conaffinity}_A\big) \neq 0$$
2. **凹体网格必须做离线凸分解 (CoACD)**：
   出于凸优化实时性要求，MuJoCo 的 `<mesh>` 碰撞器默认会**自动计算输入网格的三维凸包 (Convex Hull)**！

```text
  原始凹网格 (碗 / 插孔座)           直接作为单个 <mesh> 碰撞体          经 CoACD 分解为多个凸子网格组合
      ██          ██                  ██████████████████                ██          ██
      ██   空腔   ██      ────▶       ██ 隐形封口凸包! ██      ────▶     ██   空腔   ██  (由 12 个凸块拼接)
      ██████████████                  ██████████████████                ██████████████
    期望物块能落入碗底               物块诡异地悬空浮在碗口上方!           物块正常落入碗内并精确碰撞内壁
```

### 3.4 精炼 MJCF 模板：带对称耦合二指夹爪与自由物块的场景

下面的最小可运行 MJCF 片段展示了 `<default>` 继承、平行夹爪左右指 `<equality>` 对称耦合（1 个控制信号同步驱动两根手指）以及自由物块配置：

```xml
<mujoco model="tabletop_gripper">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" impratio="10" cone="elliptic"/>

  <default>
    <geom solref="0.01 1.0" solimp="0.95 0.99 0.001" condim="4" friction="1.0 0.02 0.001"/>
    <default class="visual"><geom contype="0" conaffinity="0" group="2"/></default>
  </default>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1"/>
    <geom name="table" type="plane" size="0.8 0.8 0.01" rgba="0.9 0.9 0.9 1"/>
    <camera name="table_cam" pos="0.6 0.0 0.55" xyaxes="0 1 0 -0.65 0 0.76" fovy="45"/>

    <body name="gripper_base" pos="0 0 0.25">
      <joint name="lift_z" type="slide" axis="0 0 1" range="-0.22 0.3" damping="5.0"/>
      <geom type="box" size="0.03 0.05 0.02" mass="0.4" rgba="0.3 0.3 0.35 1"/>
      <site name="ee_site" pos="0 0 -0.05" size="0.005"/>
      <camera name="wrist_cam" pos="0.04 0 -0.01" euler="0 0.35 1.5708" fovy="60"/>
      <body name="left_finger" pos="0 0.04 -0.05">
        <joint name="finger_l" type="slide" axis="0 -1 0" range="0 0.038" damping="1.0"/>
        <geom type="box" size="0.01 0.006 0.025" mass="0.05" rgba="0.2 0.6 0.9 1"/>
      </body>
      <body name="right_finger" pos="0 -0.04 -0.05">
        <joint name="finger_r" type="slide" axis="0 1 0" range="0 0.038" damping="1.0"/>
        <geom type="box" size="0.01 0.006 0.025" mass="0.05" rgba="0.2 0.6 0.9 1"/>
      </body>
    </body>

    <body name="target_cube" pos="0 0 0.025">
      <freejoint name="cube_free"/>  <!-- 占用 7D qpos [x,y,z,qw,qx,qy,qz] 与 6D qvel -->
      <geom name="cube_geom" type="box" size="0.02 0.02 0.02" mass="0.08" rgba="0.9 0.2 0.2 1"/>
    </body>
  </worldbody>

  <equality><joint joint1="finger_l" joint2="finger_r" polycoef="0 1 0 0 0"/></equality>
  <actuator>
    <position name="act_lift" joint="lift_z" kp="400" kv="40" ctrlrange="-0.22 0.3" forcerange="-80 80"/>
    <position name="act_grip" joint="finger_l" kp="100" kv="10" ctrlrange="0 0.038" forcerange="-25 25"/>
  </actuator>
</mujoco>
```

---

## 4. 驱动器抽象、传感器与刚性积分器选型

### 4.1 统一驱动器方程：从 `<general>` 到位置/速度/力矩伺服

MuJoCo 底层其实**只有一种通用驱动器 `<general>`**，常用的 `<motor>`、`<position>`、`<velocity>` 全部是它的编译期语法糖。设控制输入为 $u \in \mathbb{R}$，传动长度及其变化率为 $l(q), \dot{l}(q, \dot{q})$（单关节直驱时即 $l = q_i, \dot{l} = \dot{q}_i$），驱动器输出标量广义力 $f_u$（旋转关节为 $\text{N}\cdot\text{m}$，移动关节为 $\text{N}$）遵循仿射限幅模型：

$$
\tilde{u} = \text{clip}(u,\; u_{\min},\; u_{\max}), \qquad f_u = \text{clip}\Big( g_0 \cdot \tilde{u} + b_0 + b_1 l + b_2 \dot{l},\;\; f_{\min},\; f_{\max} \Big)
$$

其中 `[u_min, u_max]` 为 `ctrlrange`，`[f_min, f_max]` 为 `forcerange`，增益 `gainprm` 为 $g_0$，偏置 `biasprm` 为 $[b_0, b_1, b_2]$：

| 快捷标签 | 等价 `gainprm` / `biasprm` | 导出的物理控制律 | 对应真机电机模式 |
| :--- | :--- | :--- | :--- |
| `<motor gear="G"/>` | $g_0 = 1, \ b = [0, 0, 0]$ | $\tau = G \cdot \tilde{u}$ | **纯力矩直驱模式 (MIT Cheetah / Franka Torque)** |
| `<position kp="Kp" kv="Kv"/>` | $g_0 = K_p, \ b = [0, -K_p, -K_v]$ | $\tau = K_p(\tilde{u} - q) - K_v \dot{q}$ | **关节位置 PD 伺服模式 (UR / Dynamixel / SO-100)** |
| `<velocity kv="Kv"/>` | $g_0 = K_v, \ b = [0, 0, -K_v]$ | $\tau = K_v(\tilde{u} - \dot{q})$ | 底盘轮毂电机速度闭环模式 |

> [!WARNING] 永远为 `<position>` 显式配置 `forcerange`！
> 如果漏写 `forcerange`，当夹爪目标设为闭合 `u = 0` 而中间夹住一块宽度 $4\,\text{cm}$ 的刚性木块时，稳态误差 $u - q = -0.02\,\text{m}$ 乘上大增益会产生毫不衰减的巨大夹持力（甚至在仿真扰动下瞬间弹飞物块），导致训练出的策略在有峰值电流保护的真机舵机上彻底失效。

### 4.2 数值积分器选型：为什么高刚度关节 PD 必须用 `implicitfast`？

考虑一个转动惯量为 $I$ ($\text{kg}\cdot\text{m}^2$)、配了高阻尼增益 $K_v$ ($\text{N}\cdot\text{m}\cdot\text{s/rad}$) 的轻量夹爪或手腕关节：$\ddot{q} = -\frac{K_v}{I}\dot{q}$。若使用默认的半隐式欧拉法 (`integrator="Euler"`)，速度更新为 $\dot{q}_{t+1} = \left(1 - \Delta t \frac{K_v}{I}\right)\dot{q}_t$。要使迭代数值稳定（$|1 - \Delta t K_v / I| < 1$），时间步长 $\Delta t$ 必须满足严苛上限：

$$
\Delta t < \frac{2 I}{K_v}
$$

对于惯量仅 $I = 2 \times 10^{-4}\,\text{kg}\cdot\text{m}^2$ 的灵巧手指，一旦设 $K_v = 0.5$，欧拉法在标准 $\Delta t = 2\,\text{ms}$ 下就会算出放大因子 $1 - 5 = -4$，**不到 10 步角速度就会正负交替指数级爆炸到 `NaN`（触发 `MJWARN_BADQACC`）**！

MuJoCo 3 为机器人控制量身打造了 **`integrator="implicitfast"`**：它在速度积分步对关节被动阻尼与驱动器速度阻尼项 $D = \frac{\partial \tau}{\partial \dot{q}} \preceq 0$ 做对称化解析求导，隐式求解线性方程组：

$$
\big(M(q_t) - \Delta t \, D\big)\, \dot{q}_{t+1} = M(q_t)\dot{q}_t + \Delta t \, \tau_{\text{total}}(q_t, \dot{q}_t)
$$

由于 $(M - \Delta t D)$ 严格对称正定，可直接复用 Cholesky 分解，**几乎不增加额外计算耗时，却让任意大阻尼 PD 伺服在 $\Delta t = 2\,\text{ms}$ 下无条件绝对稳定**。除极端能量守恒天体物理场景用 `RK4` 外，具身操作与足式控制一律首选 **`implicitfast`**。

### 4.3 本体感觉、六维力传感器与接触力读取 (`03-actuators-and-sensors.py`)

在具身学习中，需要严格区分**特权地面真值（Privileged State，仅仿真训练期 Teacher 可见）**与**物理可部署传感器读数（Deployable Observation，真机同款）**：
- **声明式传感器 (`<sensor>`)**：在 MJCF 中挂载 `<jointpos>`、`<jointvel>`、`<accelerometer>`、`<gyro>`（IMU 角速度）或手腕 `<force site="ee_site"/>` / `<torque site="ee_site"/>`，支持直接配置高斯噪声 `noise="0.01"` 与截止频率 `cutoff` 模拟真机硬件底噪，统一从一维紧凑数组 `data.sensordata` 按偏移 `model.sensor_adr[id]` 读取。
- **底层接触力解析 (`mj_contactForce`)**：当调试夹爪是否夹紧物块时，遍历激活接触对 `i in range(data.ncon)`，调用 `mujoco.mj_contactForce(model, data, i, wrench_6d)` 即可提取局部接触系下的 6D 力旋量 $[f_n, f_{t1}, f_{t2}, \tau_{\text{tor}}, \tau_{\text{roll1}}, \tau_{\text{roll2}}]$（注意该局部系的第 0 轴为接触法向 `contact.frame[:3]`！）。

---

## 5. 接触力学核心：为什么夹爪总是抓不住滑掉？

“机械臂明明已经对准物块中心合拢了夹爪，可一往上抬，物块就像涂了肥皂一样原地打转滑落！”——这是 99% 具身开发者在搭建第一个抓取环境时都会撞上的高墙。要根治它，必须读懂 `solref`、`solimp` 与 `condim` 的物理本质。

### 5.1 软接触参考加速度：`solref` 与 `solimp` 的物理直觉

当两个几何体发生接触、法向有符号距离 $d(q) < 0$（穿透深度为 $|d|$，法向相对分离速度为 $\dot{d}$）时，MuJoCo 希望约束力产生的法向加速度逼近一个虚拟弹簧—阻尼器的**参考加速度 $a_{\text{ref}}$**，并用**阻抗函数 $d_{\text{imp}}(|d|) \in (0, 1)$** 控制穿透越深接触越硬：

- **`solref="timeconst dampratio"` 即 $(\tau_c, \zeta)$**：
  - **时间常数 $\tau_c > 0$（单位：$\text{s}$，默认 `0.02`）**：接触恢复的特征时间尺度，$\tau_c$ 越小接触越刚硬；**红线铁律：必须满足 $\tau_c \ge 2 \cdot \Delta t$**（奈奎斯特采样极限），否则虚拟弹簧频率高于积分频率，物体一碰桌面就会像炸弹一样弹飞！
  - **阻尼比 $\zeta > 0$（无量纲，默认 `1.0`）**：$\zeta = 1.0$ 为**临界阻尼**（接触不反弹能量耗散最快）；$\zeta < 1$ 欠阻尼有弹性回跳；$\zeta > 1$ 过阻尼像陷入粘泥。
  - 在额定阻抗处，等效接触刚度与阻尼系数满足二阶振荡器标准形式：
    $$a_{\text{ref}} = -b \dot{d} - k d, \qquad k \propto \frac{1}{\tau_c^2 \zeta^2}, \qquad b \propto \frac{2}{\tau_c}$$
- **`solimp="d0 dwidth width midpoint power"`**（默认 `0.9 0.95 0.001 0.5 2`）：
  描述阻抗 $d_{\text{imp}}$ 如何随穿透深度从初始值 `d0` 平滑爬升到硬上限 `dwidth`，过渡区厚度为 `width`（默认 $1\,\text{mm}$）。对于精密刚体抓取，将 `d0 dwidth` 调高至 `0.95 0.99` 可显著减小夹持时的静态果冻穿透感。

### 5.2 摩擦锥维度 `condim` 与双指抓取防滑脱机理

为什么默认 `condim="3"` 抓不住物体？请看双指点接触的静力学自由度分析：

```text
          condim = "3" (仅法向力 f_n + 二维切向摩擦 f_t1, f_t2)            condim = "4" 或 "6" (+ 扭转摩擦 τ_n + 滚动摩擦)
      ┌───────┐                                     ┌───────┐           ┌───────┐                                     ┌───────┐
      │ 左指尖├─── f_n ──▶  ●─────────●  ◀── f_n ───┤ 右指尖│           │ 左指尖├─── f_n + τ_n(抗扭转力矩!) ──▶ █ ◀───┤ 右指尖│
      └───────┘            ╱  质心偏离  ╲            └───────┘           └───────┘                                     └───────┘
                          │    ● mg     │                                    椭球摩擦锥耦合约束:
                          └─── ↻ 打转! ─┘                                    f_t1²/μ_t² + f_t2²/μ_t² + τ_n²/μ_tor² ≤ f_n²
     致命缺陷：绕两指尖连线轴的合成抗扭力矩恒为 0！                           单接触点即可提供绕法向的抗扭转力矩 τ_n，稳稳锁死姿态！
     只要抓取点偏离物块质心哪怕 1mm，重力矩就会让物块在指间旋转滑落！
```

MuJoCo 支持 4 档接触维度 `condim`（配合 `friction="slide_t torsional rolling"` 三个摩擦系数）：
- `condim="1"`：纯光滑无摩擦法向支撑（如理想气垫导轨）；
- `condim="3"`（默认）：$1$ 法向 + $2$ 切向滑动摩擦（系数 $\mu_{\text{slide}}$，无量纲）——点接触无抗扭能力；
- **`condim="4"`（夹爪强烈推荐！）**：额外增加 **$1$ 维绕接触法向的扭转摩擦 (Torsional Friction)**，系数 $\mu_{\text{torsion}}$ 具有长度量纲 ($\text{m}$，物理意义等价于指尖橡胶软垫的接触斑半径，常设 `0.005 ~ 0.02`）；
- **`condim="6"`**：再增加 $2$ 维抗滚动摩擦（防止圆柱/球体在斜面上无限滚动）。

**工业界桌面抓取“稳如泰山”黄金调参配方**：
1. `<option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>`（使用物理更真实的椭球摩擦锥，并将切向与法向阻抗比 `impratio` 从默认 `1` 提升至 `10`，大幅抑制微观切向蠕滑）；
2. 指尖碰撞体设 `condim="4" friction="1.2 0.02 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.001"`，或用 2–4 个小方块排成指腹阵列模拟真实面接触！

---

## 6. 视觉仿真：双视角相机、深度反解与坐标系翻转

### 6.1 内参推导与 OpenGL 非线性深度缓冲 (z-buffer) 反解

在 MJCF 中配置全局第三视角相机 (`table_cam`) 与随夹爪运动的腕部相机 (`wrist_cam`) 时，通过垂直视场角 `fovy`（注意：**即使开启了 `angle="radian"`，`<camera fovy="..."/>` 在 MuJoCo 中始终以角度 $\text{deg}$ 为单位！**）与渲染分辨率 $(W, H)$ 即可精确解析针孔相机内参矩阵 $K \in \mathbb{R}^{3\times 3}$：

$$
f_y = \frac{H / 2}{\tan\left(\frac{\text{fovy} \cdot \pi}{360}\right)}, \qquad f_x = f_y, \qquad K = \begin{bmatrix} f_x & 0 & W / 2 \\ 0 & f_y & H / 2 \\ 0 & 0 & 1 \end{bmatrix}
$$

在底层 OpenGL 光栅化管线中，透视投影矩阵为了在近处分配更高的浮点数精度，将相机前方 $[z_{\text{near}}, z_{\text{far}}]$（单位：$\text{m}$）内的真实正深度 $z_{\text{metric}}$ **非线性压缩**为归一化深度缓冲 $z_{\text{buf}} \in [0, 1]$：

$$
z_{\text{buf}} = \frac{z_{\text{far}} \cdot (z_{\text{metric}} - z_{\text{near}})}{z_{\text{metric}} \cdot (z_{\text{far}} - z_{\text{near}})} \quad \Longleftrightarrow \quad z_{\text{metric}} = \frac{z_{\text{near}} \cdot z_{\text{far}}}{z_{\text{far}} - z_{\text{buf}} \cdot (z_{\text{far}} - z_{\text{near}})}
$$

其中 MuJoCo 的实际裁剪面由场景统计尺度 `extent = model.stat.extent` 动态缩放得到：$z_{\text{near}} = \text{model.vis.map.znear} \cdot \text{extent}$，$z_{\text{far}} = \text{model.vis.map.zfar} \cdot \text{extent}$。

> [!TIP] `mujoco.Renderer` 高层 API vs 底层 `mjr_readPixels`
> 若你直接调用底层 OpenGL 接口 `mujoco.mjr_readPixels(rgb, depth_buf, ...)`，拿到的是原始非线性 $z_{\text{buf}} \in [0, 1]$，**必须套用上式反解**，否则反投影出的三维桌面会弯曲成一口锅！而在现代 `mujoco >= 3.0` 的高层封装 `mujoco.Renderer` 中开启 `enable_depth_rendering()` 时，官方已在内部帮你执行了上述公式，直接返回单位为米 ($\text{m}$) 的 `float32` 真实深度图。

### 6.2 相机外参坐标系翻转陷阱（OpenGL `RUB` vs OpenCV `RDF`）

当你读取 `data.cam_xpos[cam_id]` 与 `data.cam_xmat[cam_id].reshape(3, 3)` 把深度图反投影到世界系点云时，会立刻遇到 **[CONCEPTS.md 第 1.1 节](../../CONCEPTS.md#11-右手坐标系与常见轴向约定)** 警告过的经典轴向冲突：

```text
   MuJoCo / OpenGL 相机系 (cam_xmat 列向量)              OpenCV / 针孔反投影公式相机系
              +Y (图像上方)                                      +Z (光轴朝向被摄物体!)
               ▲                                                 ╱
               │                                                ╱
               └──────▶ +X (图像右方)                           └──────▶ +X (图像右方)
              ╱                                                 │
             ▼ +Z (指向相机背后! 光轴是 -Z!)                     ▼ +Y (图像下方，与像素行号 v 同向)
```

二者同为右手系，相差一个绕自身 $+X$ 轴旋转 $180^\circ$ 的常值正交矩阵 $R_{\text{gl}\leftarrow\text{cv}} = \text{diag}(1, -1, -1)$。因此，将 MuJoCo 相机位姿转换为 Phase 5 标准针孔相机外参 ${}^{\text{world}}T_{\text{cam\_cv}} \in SE(3)$ 的精确代码为：

```python
import mujoco
import numpy as np

R_GL_FROM_CV = np.diag([1.0, -1.0, -1.0])  # 绕 +X 旋转 180°: OpenCV(RDF) -> OpenGL(RUB)

def render_rgbd_and_extrinsics(
    model: mujoco.MjModel, data: mujoco.MjData, renderer: mujoco.Renderer, cam_name: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """离屏渲染指定相机的 RGB [H,W,3]、米制深度图 [H,W] 与标准 OpenCV 相机世界位姿 T_world_cam [4,4]"""
    renderer.update_scene(data, camera=cam_name)
    renderer.disable_depth_rendering()
    rgb = renderer.render()                                    # uint8 [H, W, 3]
    renderer.enable_depth_rendering()
    depth_m = renderer.render()                                # float32 [H, W]，单位：米 (m)

    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    T_world_cam_cv = np.eye(4)
    T_world_cam_cv[:3, :3] = data.cam_xmat[cam_id].reshape(3, 3) @ R_GL_FROM_CV
    T_world_cam_cv[:3, 3] = data.cam_xpos[cam_id]
    return rgb, depth_m, T_world_cam_cv
```

---

## 7. 标准 Gymnasium 环境封装与遥操作数采状态机

### 7.1 物理积分频率 vs 策略控制频率：帧跳步 (`n_substeps`)

物理引擎为了保证接触不穿透、积分不发散，必须以 $\Delta t_{\text{sim}} = 2\,\text{ms}$（$500\,\text{Hz}$）步进；但视觉运动策略网络每次只需在 $\Delta t_{\text{ctrl}} = 50\,\text{ms}$（$20\,\text{Hz}$）或 $20\,\text{ms}$（$50\,\text{Hz}$）观测一次图像并更新目标。这种双时间尺度通过**帧跳步 `n_substeps`（即 `frame_skip`）** 桥接：

$$
n_{\text{substeps}} = \frac{\Delta t_{\text{ctrl}}}{\Delta t_{\text{sim}}} = \frac{1 / f_{\text{ctrl}}}{\Delta t_{\text{sim}}} \in \mathbb{Z}^+ \qquad (\text{例如 } f_{\text{ctrl}}=20\,\text{Hz}, \ \Delta t_{\text{sim}}=0.002\,\text{s} \implies n_{\text{substeps}} = 25)
$$

在每次 `env.step(action)` 中：
1. 将策略输出的归一化动作反映射到物理控制范围写入 `data.ctrl`（若为笛卡尔末端增量动作 $\Delta x$，则先经 Phase 2 的阻尼最小二乘 IK 解算关节目标 $q_{\text{des}}$）；
2. 连续执行 `mujoco.mj_step(model, data, nstep=n_substeps)` 让底层 PD 伺服推进 $50\,\text{ms}$；
3. **仅在第 25 个物理子步结束后调用一次 `Renderer` 渲染双视角图像**——避免在中间子步做无谓渲染浪费 96% 的 GPU 算力！

### 7.2 `terminated` vs `truncated` 的马尔可夫语义边界

`Gymnasium` 将旧版 Gym 的单一 `done` 布尔值严格拆分为两个独立信号，这直接决定了 Phase 7 强化学习价值网络 $V(s)$ 是否在回合末尾截断自举 (Bootstrap)：
- **`terminated`（物理真实终止）**：环境到达任务定义的吸收态（如物块已被稳稳放入目标篮筐并保持静止，或物块掉出桌面不可恢复）。此时未来期望回报严格为 $0$，TD 目标为 $y_t = r_t$。
- **`truncated`（人为时间上限截断）**：仅仅因为步数达到了 `max_episode_steps = 200` 而强行打断回合。若策略换一个更长时限本可继续拿分，因此 RL 算法必须继续自举计算 $y_t = r_t + \gamma V(s_{t+1})$！

```python
import gymnasium as gym
import mujoco
import numpy as np

class TabletopPickPlaceEnv(gym.Env):
    def __init__(self, xml_path: str, control_freq: int = 20, max_steps: int = 200):
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=240, width=320)
        self.n_substeps = round(1.0 / (control_freq * self.model.opt.timestep))
        self.max_steps, self.step_count = max_steps, 0
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(self.model.nu,), dtype=np.float32)

    def step(self, action: np.ndarray):
        ctrl_low, ctrl_high = self.model.actuator_ctrlrange.T
        self.data.ctrl[:] = ctrl_low + 0.5 * (np.clip(action, -1.0, 1.0) + 1.0) * (ctrl_high - ctrl_low)
        mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)
        self.step_count += 1

        obs = self._get_obs()                                  # 仅在控制步末尾渲染一次相机
        is_success = bool(obs["cube_pos"][2] > 0.12)           # 示例：物块被成功抬高超过 12cm
        terminated = is_success
        truncated = (self.step_count >= self.max_steps) and not terminated
        return obs, float(is_success), terminated, truncated, {"is_success": is_success}
```

### 7.3 遥操作数采状态机设计 (`07-keyboard-teleop-recorder.py`)

为 Phase 9 模仿学习采集高质量人类演示时，决不能把人类试错、按错键或物块滑落的失败片段混入训练集。标准遥操作器维护一个显式四状态机：

```text
  [IDLE 待机预览] ──(按 R 重置并开始录制)──▶ [RECORDING 内存缓冲帧序列 (o_t, a_t)]
         ▲                                         │                     │
         │               (任务成功 / 按 S 提交落盘) ┘                     └ (操作失误 / 按 Backspace 丢弃)
         └────── [COMMIT 校验长度并写入 Episode]                           [DISCARD 清空缓冲不污染数据集] ──▶ 回到 IDLE
```

---

## 8. 工业界高频踩坑指南

| # | 坑 | 典型症状 | 根因与工程解决方案 |
| :---: | :--- | :--- | :--- |
| 1 | **CAD 导出 STL/OBJ 未做毫米转米缩放** | 加载后物块比房间还大，或质量高达数吨纹丝不动 | SolidWorks 默认导出单位常为 $\text{mm}$，必须在 `<mesh scale="0.001 0.001 0.001"/>` 中显式缩放为 $\text{m}$ |
| 2 | **惯性张量不合法（违背三角不等式或非正定）** | 编译 URDF/MJCF 报 `Inertia must satisfy A + B >= C` 或动力学诡异发散 | 真实刚体主惯量必须正定且满足 $I_{xx} + I_{yy} \ge I_{zz}$；优先删掉手填错误 `<inertial>` 让 MuJoCo 从碰撞几何密度自动积分，或设 `<compiler balanceinertia="true"/>` |
| 3 | **改写 `data.qpos` 后漏调 `mj_forward`** | `reset()` 随机化物块位置后，首帧相机图像和 `data.xpos` 仍在旧位置 | 直接改 `qpos` 不会自动触发运动学更新，读写派生量或渲染前**必须调用 `mujoco.mj_forward(model, data)`** |
| 4 | **混淆 `<freejoint>` 的 7D `qpos` 与 6D `qvel`** | 切片索引错位，或把 SciPy `xyzw` 四元数塞进 `qpos[3:7]` 导致物体翻滚 | 用 `model.jnt_qposadr[j]` 与 `model.jnt_dofadr[j]` 动态查起始偏移；牢记 MuJoCo 四元数为 **`wxyz`** |
| 5 | **凹网格（碗、插孔）未做凸分解直接碰撞** | 物体悬空浮在碗口或插孔上方，仿佛有一层透明玻璃盖板 | MuJoCo 默认将单个 `<mesh>` 转为凸包；用 **CoACD** 将凹体拆分为多个凸子网格并关闭视觉网格碰撞 |
| 6 | **高刚度 PD 伺服配 `Euler` 积分器** | 机械臂剧烈高频抽搐，几步内报 `MJWARN_BADQACC` 出现 `NaN` | 将 `<option integrator="implicitfast"/>` 设为标配，隐式处理速度阻尼项彻底消除刚性数值发散 |
| 7 | **`solref` 时间常数小于 $2 \cdot \Delta t$** | 物块一碰桌面就像踩了地雷一样以极高初速度弹飞出画面 | 严格遵守奈奎斯特稳定判据：`solref[0] >= 2 * model.opt.timestep`（$\Delta t=2\,\text{ms}$ 时 `timeconst >= 0.004`） |
| 8 | **二指平行夹爪沿用默认 `condim="3"`** | 夹紧圆柱或方块上抬瞬间，物体绕两指尖连线原地打转滑脱 | 指尖与物块设 `condim="4"` 或 `"6"` 开启抗扭转/滚动摩擦，并在 `<option>` 设 `impratio="10" cone="elliptic"` |
| 9 | **`<position>` 驱动器漏写 `forcerange`** | 策略学会用无穷大夹持力“大力出奇迹”，迁移真机舵机立刻过流保护 | 查阅真实电机手册峰值扭矩/推力，在 MJCF 中如实配置 `forcerange` 与关节阻尼 `damping` |
| 10 | **漏乘相机系翻转矩阵或直用非线性 z-buffer** | RGB-D 反投影点云前后倒置、上下颠倒，或平面扭曲成球面 | 外参右乘 $\text{diag}(1,-1,-1)$ 从 OpenGL(`RUB`) 转为 OpenCV(`RDF`)；确认深度已转换为真实米制单位 |
| 11 | **控制频率与物理步长硬编码耦合，或每子步都渲染** | 改 `timestep` 后机械臂运动速度翻倍；或者训练帧率暴跌 20 倍 | 用 `n_substeps = round(1 / (ctrl_freq * sim_dt))` 动态解耦控制周期，且仅在子步循环结束后渲染一次图像 |

---

## 9. 总结与下一阶段衔接

### 核心要点回顾

- ✅ MuJoCo 采用**广义关节坐标 + 凸优化软接触**，并将静态拓扑 `mjModel` 与纯动态状态 `mjData` 彻底分离，天然具备比特级确定性回滚与高并发并行能力
- ✅ 空间自由刚体 `<freejoint>` 在 `qpos` 中占 **7 维 (`[x,y,z, qw,qx,qy,qz]`)**，在 `qvel` 中占 **6 维**，流形积分必须调用 `mj_integratePos`
- ✅ 视觉网格与碰撞几何务必通过 `contype/conaffinity` 解耦，凹体容器与插孔必须经过 **CoACD 凸分解**
- ✅ 带阻尼关节伺服首选 `integrator="implicitfast"`，且 `<position>` 驱动器必须显式限制 `forcerange`
- ✅ 解决夹爪滑脱三大法宝：`condim="4/6"` 扭转摩擦 + `impratio="10"` 椭球摩擦锥 + 满足 $\tau_c \ge 2\Delta t$ 的高阻抗 `solref/solimp`
- ✅ 离屏相机需区分非线性 z-buffer 与米制深度，并通过右乘 $\text{diag}(1, -1, -1)$ 对齐 OpenCV 光学坐标系
- ✅ `Gymnasium` 封装通过 `n_substeps` 解耦高频物理积分与低频策略决策，严格区分 `terminated` 与 `truncated`

### 与前后阶段的连接

```text
Phase 1 (SE(3)/四元数) & Phase 2 (正逆运动学/拉格朗日动力学)
   │
   ▼
Phase 3 (物理仿真引擎核心：MuJoCo & Gymnasium)
   │
   ├──▶ Phase 4: 将本章 07 遥操作器采集的多视角轨迹封装为标准 LeRobotDataset，并用共享内存加速相机流
   ├──▶ Phase 5: 用本章 05 导出的米制 RGB-D 与校正后的相机外参执行三维点云反投影、ICP 与 6DoF 抓取采样
   ├──▶ Phase 6: 在本章桌面环境中闭环测试 RRT* 避障规划与笛卡尔柔顺阻抗擦拭控制
   └──▶ Phase 7/8/9: 作为并行 PPO/MJX、Sim-to-Real 域随机化与 ACT/Flow Matching 策略的统一训练评测场
```

**下一步**：[Phase 4 — 机器人软件工程与中间件 (ROS 2 & LeRobot)](../phase-4-robotics-middleware/CONCEPT.md)

---

## 📖 延伸阅读

- Emanuel Todorov, Tom Erez, Yuval Tassa, *MuJoCo: A physics engine for model-based control*, IROS 2012 —— MuJoCo 开山论文，深刻剖析凸优化软接触动力学
- [MuJoCo 官方文档 (Computation / Modeling / XML Reference)](https://mujoco.readthedocs.io/) —— 工业界写得最清晰的物理引擎技术手册，必读 *Computation* 与 *Solver parameters* 章节
- Wei et al., *Approximate Convex Decomposition for 3D Meshes with Collision-Aware Concavity and Tree Search (CoACD)*, SIGGRAPH 2022 —— 凹网格碰撞分解标准工具
- Tao et al., *ManiSkill3: GPU Parallelized Robotics Simulation and Rendering for Generalizable Embodied AI*, 2024 —— 现代 GPU 并行操作仿真与批量渲染架构参考
- Russ Tedrake, *Robotic Manipulation* (MIT 6.4210 在线讲义) —— 深入探讨操作中的接触几何、摩擦锥与仿真器设计取舍
