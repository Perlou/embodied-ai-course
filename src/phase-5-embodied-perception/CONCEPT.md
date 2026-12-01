# Phase 5 核心概念：具身三维感知与空间智能

> **一句话定位**：互联网计算机视觉回答“图里有什么”，而具身三维感知回答**“它在机器人基座系下的米制三维空间哪里、朝向如何、抓哪个部位不滑脱且不撞桌”**。本章打通从 2D RGB-D 像素到可执行 $SE(3)$ 操作位姿的完整几何与语义链路。

---

## 目录

1. [章节定位与程序员心智映射](#1-章节定位与程序员心智映射)
2. [相机成像几何、畸变与深度传感器物理真相](#2-相机成像几何畸变与深度传感器物理真相)
3. [手眼标定 (AX = XB) 完全拆解](#3-手眼标定-ax--xb-完全拆解)
4. [三维点云几何处理流水线](#4-三维点云几何处理流水线)
5. [视觉基础模型赋能开放词汇 3D 感知](#5-视觉基础模型赋能开放词汇-3d-感知)
6. [6DoF 物体位姿估计与抓取位姿生成](#6-6dof-物体位姿估计与抓取位姿生成)
7. [现代三维场景表征对比矩阵](#7-现代三维场景表征对比矩阵)
8. [工业界高频踩坑指南](#8-工业界高频踩坑指南)
9. [总结与下一阶段衔接](#9-总结与下一阶段衔接)

---

## 1. 章节定位与程序员心智映射

为什么拥有深厚 CV 背景的工程师第一次写机器人抓取程序时，会发现熟悉的 YOLO / Mask R-CNN 远远不够用？

在互联网视觉任务中，模型是一个**旁观者**：输出一个 2D 边界框 `[x1, y1, x2, y2, "mug", 0.99]` 就宣告胜利。但在具身智能中，感知模块直接驱动几公斤重的金属机械臂发生物理接触。2D 框丢失了三个致命维度：
1. **尺度与深度歧义**：图像中同样占 $200\times 200$ 像素的杯子，可能是距离镜头 $0.3\,\text{m}$ 的浓缩咖啡杯，也可能是 $1.2\,\text{m}$ 外的巨型保温桶——差出几厘米，夹爪就会抓空或把桌子砸出坑。
2. **三维旋转与接触几何**：2D 掩码无法区分杯口朝上、朝前还是倒扣，也看不出平行夹爪沿哪个三维方向切入才不会撞到杯壁或邻近杂物。
3. **语义任务可供性 (Affordance)**：同样是识别出“水果刀”，指令“把刀递给我”必须抓刀柄，而把整把刀的 3D 质心喂给机械臂则会直接抓向锋利的刀刃。

因此，具身感知的核心使命是从**图像语义分类**跃迁到**米制三维物理空间中的可交互几何、部件可供性与基座系 6DoF 位姿 ${}^{\text{base}}T_{\text{grasp}} \in SE(3)$**。

| 软件工程 / 2D CV 概念 | 具身三维感知对应物 | 核心工程说明 |
| :--- | :--- | :--- |
| 2D 边界框 `[x1, y1, x2, y2]` | **6DoF 位姿 $T \in SE(3)$ + 3D 包围盒** | 包含米制三维坐标 $(\text{m})$ 与三维姿态旋转矩阵 $R \in SO(3)$ |
| 浏览器 Viewport / DPI 缩放变换 | **针孔相机内参矩阵 $K \in \mathbb{R}^{3\times 3}$** | 物理三维射线与离散像素网格之间的固有硬件映射参数 |
| 分布式节点时钟偏移校准 (NTP) | **手眼标定 $AX = XB$** | 标定相机光学中心与机械臂法兰/基座之间的刚体静态外参 |
| 日志流 ETL（过滤、聚合、去噪） | **点云裁剪、体素下采样与离群点剔除** | 将每帧 30 万个杂乱含噪三维点清洗为均匀稠密的几何表面 |
| AST 树结构 Diff 与对齐合并 | **RANSAC 平面分割 + ICP 配准** | 剥离桌面背景，将局部观测点云与已知模板在 $SE(3)$ 上精确对齐 |
| 多模态向量检索 (`text -> span`) | **开放词汇 3D 锚定与部件可供性** | 用 Grounded-SAM 2 / DINOv2 实现零样本自然语言驱动的部件级定位 |
| 空间索引树 (Octree / BVH) | **TSDF / OctoMap / 3DGS 场景表征** | 分别服务于无碰撞运动规划距离查询与高保真 Sim-to-Real 视觉渲染 |

> [!NOTE] 本章坐标系与单位铁律（与 [CONCEPTS.md](../../CONCEPTS.md) 第 1、5 节严格一致）
> - **相机光学坐标系 (`{cam}`, OpenCV / RealSense 标准 `RDF`)**：原点位于光心，$+X$ 朝图像右侧，$+Y$ 朝图像下方，**$+Z$ 沿光轴朝向场景前方**。
> - **机器人基座系 (`{base}`, ROS 2 / MuJoCo 标准 `FLU`)**：$+X$ 朝正前，$+Y$ 朝正左，$+Z$ 竖直朝上。
> - **物理单位**：三维点云坐标、深度值、焦距物理换算一律采用国际单位制 **米 ($\text{m}$)**；图像像素坐标 $(u, v)$ 单位为 **像素 ($\text{px}$)**，内参焦距 $(f_x, f_y)$ 单位为 $\text{px}$。

---

## 2. 相机成像几何、畸变与深度传感器物理真相

### 2.1 针孔相机模型与内参矩阵 $K$

针孔成像本质上是三维欧氏空间到二维射影平面的透视投影。设空间点在相机光学系 `{cam}` 下的坐标为 $P_c = [X_c, Y_c, Z_c]^T \in \mathbb{R}^3$（单位：$\text{m}$，且 $Z_c > 0$），像平面像素坐标为 $[u, v]^T \in \mathbb{R}^2$（左上角为原点，$u$ 向右对应列号 `col`，$v$ 向下对应行号 `row`）：

```text
          相机光学坐标系 {cam} (RDF: X右 Y下 Z前)
          
                     +Y_c (下, row v)
                       │         ┌─────────────────┐ (u, v) 像素平面
          光心 O_c ●────┼─────────┼──────●──────────┼───▶ +Z_c (光轴, 深度 z)
                      ╱          │  (cx,cy) ╲      │          ● P_c = (X_c, Y_c, Z_c)
                    +X_c         └───────────●─────┘
                  (右, col u)        焦距 f ──┘
```

由相似三角形关系 $\frac{u - c_x}{f_x} = \frac{X_c}{Z_c}$、$\frac{v - c_y}{f_y} = \frac{Y_c}{Z_c}$，写成矩阵形式即为经典针孔投影方程：

$$
Z_c \begin{bmatrix} u \\ v \\ 1 \end{bmatrix} = \underbrace{\begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}}_{K \in \mathbb{R}^{3\times 3}} \begin{bmatrix} X_c \\ Y_c \\ Z_c \end{bmatrix}
$$

其中 $(f_x, f_y)$ 为等效像素焦距（物理焦距除以单个感光像元的米制宽高，单位 $\text{px}$），$(c_x, c_y)$ 为光轴穿过像平面的主点（通常接近 $(W/2, H/2)$）。在 MuJoCo 等物理仿真器中，相机通常由垂直视场角 $\text{fovy}$（弧度）与分辨率 $(W, H)$ 定义，其内参换算公式为：

$$
f_y = f_x = \frac{H}{2 \tan(\text{fovy} / 2)}, \qquad c_x = \frac{W}{2}, \qquad c_y = \frac{H}{2}
$$

> [!IMPORTANT] 图像预处理时内参 $K$ 必须同步变换！
> 深度学习流水线常对图像做 Resize 或 Crop。若图像分辨率缩放 $(s_x, s_y)$ 倍，则 $f_x' = s_x f_x,\ c_x' = s_x c_x,\ f_y' = s_y f_y,\ c_y' = s_y c_y$；若从左上角裁剪掉 $(\Delta u, \Delta v)$ 像素，焦距不变，但主点必须平移：$c_x' = c_x - \Delta u,\ c_y' = c_y - \Delta v$。漏改 $K$ 会导致反投影出的 3D 点云整体偏移数厘米！

### 2.2 径向与切向畸变模型 (Brown-Conrady)

真实工业镜头为增大通光量引入透镜组，导致光线偏离理想直线：
- **径向畸变 ($k_1, k_2, k_3$)**：透镜曲率引起，距离光心越远弯曲越严重（桶形畸变或枕形畸变）；
- **切向畸变 ($p_1, p_2$)**：透镜与 CMOS 感光芯片安装不完全平行导致。

设归一化平面无畸变坐标为 $(x_n, y_n) = (X_c / Z_c,\ Y_c / Z_c)$，径向距离平方 $r^2 = x_n^2 + y_n^2$，则畸变后的归一化坐标 $(x_d, y_d)$ 为：

$$
\begin{aligned}
x_d &= x_n(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + 2p_1 x_n y_n + p_2(r^2 + 2x_n^2) \\
y_d &= y_n(1 + k_1 r^2 + k_2 r^4 + k_3 r^6) + p_1(r^2 + 2y_n^2) + 2p_2 x_n y_n
\end{aligned}
$$

最终落到像素坐标 $u = f_x x_d + c_x,\ v = f_y y_d + c_y$。在桌面边缘区域，未去畸变的像素偏差可达 $5\text{–}15\,\text{px}$，折算到三维空间就是 $4\text{–}10\,\text{mm}$ 的抓取定位误差。工程中通常在图像入口用 `cv2.initUndistortRectifyMap` 预计算映射表一次性去畸变，此后即可严格按理想针孔矩阵 $K$ 处理。

### 2.3 RGB-D 空间对齐与向量化反投影

消费级/工业级 RGB-D 相机（如 Intel RealSense D435i）内部包含一颗彩色传感器与一对红外 (IR) 双目传感器，彩色镜头与左红外镜头之间存在约 $15\,\text{mm}$ 的物理基线外参 ${}^{\text{color}}T_{\text{depth}}$ 且各自内参不同。**原始深度图的像素 $(u, v)$ 与彩色图的 $(u, v)$ 并不对应同一个空间点！**

驱动层的 **Align Depth to Color** 实质上是先用深度内参把深度图反投影为 3D 点，乘外参变换到彩色相机系，再用彩色内参 $K_{\text{color}}$ 重投影回彩色像素网格。对齐完成后，给定彩色图同尺寸的米制深度图 $D \in \mathbb{R}^{H\times W}$，$P_c$ 可由逆映射唯一恢复：

$$
X_c = \frac{(u - c_x) \cdot z}{f_x}, \qquad Y_c = \frac{(v - c_y) \cdot z}{f_y}, \qquad Z_c = z \qquad (z = D[v, u] \text{，单位：}\text{m})
$$

严禁用双层 `for` 循环遍历 $640\times 480 = 307,200$ 个像素（Python 耗时数百毫秒），标准工程实现必须全张量向量化（耗时 $< 2\,\text{ms}$）：

```python
import numpy as np

def rgbd_to_camera_pointcloud(
    rgb: np.ndarray,            # [H, W, 3] uint8
    depth_m: np.ndarray,        # [H, W] float32，已对齐到 RGB 视角且转为米 (m)!
    K: np.ndarray,              # [3, 3] RGB 相机内参矩阵
    mask: np.ndarray | None = None,
    z_range: tuple[float, float] = (0.1, 2.0),
) -> tuple[np.ndarray, np.ndarray]:
    """向量化反投影：返回相机光学系下的 3D 点云 pts_c [N, 3] (m) 与颜色 colors [N, 3] ([0, 1])"""
    H, W = depth_m.shape
    u_grid, v_grid = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))

    valid = (depth_m > z_range[0]) & (depth_m < z_range[1]) & np.isfinite(depth_m)
    if mask is not None:
        valid &= mask.astype(bool)

    z = depth_m[valid]                                      # [N]
    x = (u_grid[valid] - K[0, 2]) * z / K[0, 0]             # (u - cx) * z / fx
    y = (v_grid[valid] - K[1, 2]) * z / K[1, 1]             # (v - cy) * z / fy
    pts_c = np.stack([x, y, z], axis=-1)                    # [N, 3] 单位: m
    colors = rgb[valid].astype(np.float32) / 255.0          # [N, 3]
    return pts_c, colors
```

### 2.4 深度传感器的三大物理缺陷（Sim-to-Real 视觉鸿沟之源）

仿真器（MuJoCo `zbuffer`）渲染出的深度图干净锋利，而真机深度传感器（主动红外散斑双目如 RealSense D435/D405、ToF 如 Orbbec Femto）遵循光学物理定律，天然伴随三大缺陷：

1. **透明玻璃与高反光金属“深度黑洞”**：红外散斑直接穿透透明水杯折射到后方桌面（读出桌面深度而非杯壁），或在抛光不锈钢件表面发生镜面反射导致传感器饱和失效（返回 `z = 0` 空洞）。
2. **遮挡边缘“飞点噪声” (Flying Pixels)**：在前景物体与后景桌面的深度跳变边缘，单个像元同时接收前景与后景反射光子（或因深度图被误用双线性插值），在半空中凭空生成一串连接杯壁与背景墙的虚假悬浮点。
3. **双目基线盲区与最小测量距离 (Min-Z)**：双目深度误差满足 $\sigma_z \propto \frac{z^2}{f \cdot b}$（与距离平方成正比，与基线 $b$ 成反比）。但基线越大，近处左右视图不重叠的盲区越大：D435 基线 $50\,\text{mm}$，小于 $15\text{–}20\,\text{cm}$ 即彻底致盲；因此**腕部相机 (Wrist Cam)** 必须选用短基线近距型号（如 RealSense D405，基线 $18\,\text{mm}$，工作距离 $7\text{–}50\,\text{cm}$，亚毫米精度）。

---

## 3. 手眼标定 (AX = XB) 完全拆解

相机测出了水杯在相机系下的位姿 ${}^{\text{cam}}T_{\text{obj}}$，但机械臂控制器只认基座系 `{base}`。打通二者的唯一桥梁就是**手眼标定 (Hand-Eye Calibration)**。

### 3.1 眼在手上 vs 眼在手外：两种拓扑架构与 $SE(3)$ 闭环推导

工业界有两种标准安装拓扑（现代模仿学习如 ALOHA / $\pi_0$ 常将二者组合使用）：

```text
  范式 A：眼在手上 (Eye-in-Hand / 腕部相机)         范式 B：眼在手外 (Eye-to-Hand / 全局相机)

          {ee} ── X(待求) ──▶ {cam}                       {ee} ── const ──▶ {target}(标定板挂末端)
           ▲                    │                          ▲                      ▲
  正运动学 │                    │ PnP视觉检测     正运动学 │                      │ PnP视觉检测
  (已知)   │                    ▼                 (已知)   │                      │
         {base} ── const ──▶ {target}(标定板固连桌面)     {base} ── X(待求) ───▶ {cam}(固定在支架)
```

直接调用 [Phase 1](../phase-1-spatial-math/CONCEPT.md) 的 **$SE(3)$ 下标消去法则**，利用“刚体固连的相对位姿在多次运动中保持恒定”这一物理不变量，即可零死角推导出两种范式的 $AX = XB$ 方程！

#### 推导一：眼在手上 (Eye-in-Hand)

相机刚性固定在机械臂末端法兰 `{ee}` 上，**待求未知外参为 $X = {}^{\text{ee}}T_{\text{cam}} \in SE(3)$**；棋盘格/ChArUco 标定板 `{target}` 平铺固定在桌面上，故 ${}^{\text{base}}T_{\text{target}}$ 为不随机械臂移动的常量。

控制机械臂运动到任意两个不同位姿 $i$ 和 $j$，在每个位姿下：
- 由机械臂编码器与正运动学读出 ${}^{\text{base}}T_{\text{ee}}^{(i)}$；
- 由相机拍摄标定板通过 PnP 算出 ${}^{\text{cam}}T_{\text{target}}^{(i)}$。

由下标消去律写出闭合链等式：

$$
{}^{\text{base}}T_{\text{ee}}^{(i)} \cdot \underbrace{{}^{\text{ee}}T_{\text{cam}}}_{X} \cdot {}^{\text{cam}}T_{\text{target}}^{(i)} \;=\; {}^{\text{base}}T_{\text{target}} \;=\; {}^{\text{base}}T_{\text{ee}}^{(j)} \cdot \underbrace{{}^{\text{ee}}T_{\text{cam}}}_{X} \cdot {}^{\text{cam}}T_{\text{target}}^{(j)}
$$

等式两边左乘 $\big({}^{\text{base}}T_{\text{ee}}^{(j)}\big)^{-1}$、右乘 $\big({}^{\text{cam}}T_{\text{target}}^{(i)}\big)^{-1}$，立即化为标准型 $A_{ij} X = X B_{ij}$：

$$
\underbrace{\big({}^{\text{base}}T_{\text{ee}}^{(j)}\big)^{-1} \cdot {}^{\text{base}}T_{\text{ee}}^{(i)}}_{A_{ij} \,=\, {}^{\text{ee}_j}T_{\text{ee}_i} \text{（末端相对运动）}} \cdot X \;=\; X \cdot \underbrace{{}^{\text{cam}}T_{\text{target}}^{(j)} \cdot \big({}^{\text{cam}}T_{\text{target}}^{(i)}\big)^{-1}}_{B_{ij} \,=\, {}^{\text{cam}_j}T_{\text{cam}_i} \text{（相机相对运动）}}
$$

标定完成后，任意时刻运行时的三维感知坐标链为：

$$
{}^{\text{base}}T_{\text{obj}} = {}^{\text{base}}T_{\text{ee}}(q) \cdot \underbrace{{}^{\text{ee}}T_{\text{cam}}}_{X} \cdot {}^{\text{cam}}T_{\text{obj}}
$$

#### 推导二：眼在手外 (Eye-to-Hand)

相机固定在桌面支架上，**待求未知外参为 $X = {}^{\text{base}}T_{\text{cam}} \in SE(3)$**；此时把标定板 `{target}` 刚性夹持或粘贴在机械臂末端 `{ee}` 上移动，故 ${}^{\text{ee}}T_{\text{target}}$ 为恒定常量！

在两个不同位姿 $i$ 和 $j$ 下，由 `{ee} → {base} → {cam} → {target}` 写出恒等链：

$$
\big({}^{\text{base}}T_{\text{ee}}^{(i)}\big)^{-1} \cdot \underbrace{{}^{\text{base}}T_{\text{cam}}}_{X} \cdot {}^{\text{cam}}T_{\text{target}}^{(i)} \;=\; {}^{\text{ee}}T_{\text{target}} \;=\; \big({}^{\text{base}}T_{\text{ee}}^{(j)}\big)^{-1} \cdot \underbrace{{}^{\text{base}}T_{\text{cam}}}_{X} \cdot {}^{\text{cam}}T_{\text{target}}^{(j)}
$$

等式两边左乘 ${}^{\text{base}}T_{\text{ee}}^{(j)}$、右乘 $\big({}^{\text{cam}}T_{\text{target}}^{(i)}\big)^{-1}$，同样得到 $A_{ij} X = X B_{ij}$：

$$
\underbrace{{}^{\text{base}}T_{\text{ee}}^{(j)} \cdot \big({}^{\text{base}}T_{\text{ee}}^{(i)}\big)^{-1}}_{A_{ij} \text{（注意求逆位置与眼在手上相反！）}} \cdot X \;=\; X \cdot \underbrace{{}^{\text{cam}}T_{\text{target}}^{(j)} \cdot \big({}^{\text{cam}}T_{\text{target}}^{(i)}\big)^{-1}}_{B_{ij}}
$$

标定完成后，运行时坐标转换无需再读关节角（除非需滤除机械臂自身点云）：

$$
{}^{\text{base}}T_{\text{obj}} = \underbrace{{}^{\text{base}}T_{\text{cam}}}_{X} \cdot {}^{\text{cam}}T_{\text{obj}}
$$

| 对比维度 | 眼在手上 (`Eye-in-Hand`) | 眼在手外 (`Eye-to-Hand`) | OpenCV `cv2.calibrateHandEye` 传参秘诀 |
| :--- | :---: | :---: | :--- |
| **待求量 $X$** | ${}^{\text{ee}}T_{\text{cam}}$ | ${}^{\text{base}}T_{\text{cam}}$ | OpenCV 默认解 `Eye-in-Hand`，输入参数名为 `R_gripper2base`（即 ${}^{\text{base}}T_{\text{ee}}$） |
| **标定板固定处** | 桌面静置 | 刚性装在机械臂末端 | 做 `Eye-to-Hand` 时，只需把传入的第一个参数**求逆**（传入 ${}^{\text{ee}}T_{\text{base}} = ({}^{\text{base}}T_{\text{ee}})^{-1}$），OpenCV 输出结果就直接是 $X = {}^{\text{base}}T_{\text{cam}}$！ |
| **$A_{ij}$ 表达式** | $({}^{\text{base}}T_{\text{ee}}^{(j)})^{-1} \, {}^{\text{base}}T_{\text{ee}}^{(i)}$ | ${}^{\text{base}}T_{\text{ee}}^{(j)} \, ({}^{\text{base}}T_{\text{ee}}^{(i)})^{-1}$ | 对比左列两式：把 ${}^{\text{base}}T_{\text{ee}}$ 替换为它的逆，两式完全等价！ |

### 3.2 Tsai-Lenz 两步法几何直觉与采集姿态多样性铁律

把 $AX = XB$ 按 $SE(3)$ 分块矩阵 $\begin{bmatrix} R & t \\ 0 & 1 \end{bmatrix}$ 展开，得到旋转与平移两组方程：

$$
\begin{cases}
R_A R_X = R_X R_B & \text{① 纯旋转方程（不含 } t_X \text{，先独立解出 } R_X \in SO(3) \text{）} \\
(R_A - I_3)\, t_X = R_X t_B - t_A & \text{② 线性方程组（将已解出的 } R_X \text{ 代入，最小二乘解 } t_X \in \mathbb{R}^3 \text{）}
\end{cases}
$$

这就是经典 **Tsai-Lenz 两步解耦法**的核心（现代方法如 Daniilidis 对偶四元数或非线性重投影束调整 Bundle Adjustment 会进一步联合微调 $R_X, t_X$ 以消除旋转误差向平移的传播）。仔细观察上面两行式子，你就能从数学本质理解**为什么很多新手采了 30 张图却标定失败**：

1. **严禁纯平移运动**：若机械臂在两次采样间只做平移不转手腕，则 $R_A = I_3 \implies R_A - I_3 = 0_{3\times 3}$，式 ② 左端直接归零，对 $t_X$ 提供**零约束**！
2. **至少绕两根不平行轴大角度旋转**：在李代数中，$R_A R_X = R_X R_B$ 等价于 $\omega_A = R_X \omega_B$（旋转轴向量的刚体旋转）。若所有运动都绕同一个轴（例如只转第 6 关节），$R_X$ 绕该轴自身的旋转自由度完全不可观测，方程秩亏！
3. **工业级标定数采黄金清单**：采集 $15\text{–}25$ 组姿态；相邻姿态绕至少两个正交轴产生 $25^\circ\text{–}45^\circ$ 倾角变化；标定板尽量铺满图像不同象限以压制内参耦合误差；每次到位后**静止等待 $0.5\,\text{s}$** 再拍照读编码器，彻底消除机械臂残余微振与卷帘快门运动模糊。

---

## 4. 三维点云几何处理流水线

传感器反投影并变换到 `{base}` 系后的原始点云包含数十万个点、桌面背景与边缘飞点。经典三维几何感知遵循一条高效的漏斗式处理管线：

```text
原始 RGB-D ──▶ 工作空间裁剪 ──▶ 体素网格下采样 ──▶ 统计离群移除 ──▶ PCA 法向估计 ──▶ RANSAC 去桌面 ──▶ 聚类 / ICP 配准
(307,200 点)   (AABB 框过滤)    (Voxel=3~5mm)    (SOR 除飞点)   (+视点朝向对齐)   (分离前景物体簇)   (输出 6DoF 位姿)
```

### 4.1 裁剪、体素下采样与统计离群点剔除

- **直通工作空间裁剪 (AABB Crop)**：既然已知操作台在 `{base}` 系下的物理范围（如 $x \in [0.2, 0.8]\,\text{m},\ y \in [-0.4, 0.4]\,\text{m},\ z \in [-0.05, 0.5]\,\text{m}$），一行布尔掩码即可砍掉 80% 的背景墙壁、地面与实验员身体点云。
- **体素网格下采样 (Voxel Grid Downsampling)**：透视投影导致近处点极密、远处按 $1/Z^2$ 稀疏。将三维空间划分为边长 $v$（桌面抓取常取 $v = 2\text{–}5\,\text{mm}$）的立方体网格，将每个非空体素 $\lfloor p / v \rfloor \in \mathbb{Z}^3$ 内的所有点取质心与平均颜色，既把点数压缩一个数量级，又保证了后续法向与配准权重的空间均匀性。
- **统计离群点移除 (Statistical Outlier Removal, SOR)**：对每个点计算其到最近 $k$ 个邻居（如 $k=20$）的平均距离 $\bar{d}_i$。设全局均值为 $\mu_d$、标准差为 $\sigma_d$，剔除满足 $\bar{d}_i > \mu_d + \alpha \sigma_d$（常取 $\alpha = 1.5\text{–}2.0$）的孤立点——专门克制第 2.4 节提到的遮挡边缘飞点噪声。

### 4.2 PCA 局部表面法向估计与朝向消歧

表面法向量 $n_i \in \mathbb{R}^3$（$\|n_i\|=1$）是决定夹爪切入方向与 ICP 快速收敛的核心几何特征。在点 $p_i$ 的 $k$-NN 邻域 $\mathcal{N}_k(p_i)$ 内构造样本协方差矩阵：

$$
\Sigma_i = \frac{1}{k} \sum_{p_j \in \mathcal{N}_k(p_i)} (p_j - \bar{p}_i)(p_j - \bar{p}_i)^T \in \mathbb{R}^{3\times 3}, \qquad \bar{p}_i = \frac{1}{k}\sum_{p_j \in \mathcal{N}_k(p_i)} p_j
$$

对对称半正定矩阵 $\Sigma_i$ 做特征值分解 $\lambda_1 \ge \lambda_2 \ge \lambda_3 \ge 0$：前两个大特征值张成局部切平面，**最小特征值 $\lambda_3$ 对应的单位特征向量 $v_3$ 即为局部表面法向**（曲率指标 $\lambda_3 / (\lambda_1 + \lambda_2 + \lambda_3)$ 还能直接衡量该处是平坦表面还是尖锐棱角）。

> [!WARNING] 特征向量正负号歧义！
> 若 $v_3$ 是特征向量，$-v_3$ 同样是合法特征向量！未重定向的法向有一半随机指向物体内部。必须利用传感器光心位置 $o_{\text{cam}}$ 做视点一致性翻转：若 $n_i \cdot (o_{\text{cam}} - p_i) < 0$，则令 $n_i \leftarrow -n_i$，确保所有法向统一指向物体外侧（朝向相机）。

### 4.3 RANSAC 桌面支撑面分割

场景点云中往往一半以上属于桌面。最小二乘拟合平面会被桌上的高耸物体严重拉偏，而 **RANSAC (随机抽样一致)** 对高达 50%+ 的外点依然稳如磐石：
1. 随机抽取 3 个不共线点 $p_1, p_2, p_3$，由叉积 $n = \frac{(p_2 - p_1) \times (p_3 - p_1)}{\|(p_2 - p_1) \times (p_3 - p_1)\|}$ 与 $d = -n^T p_1$ 确定候选平面 $n^T p + d = 0$；
2. 统计点云中满足点面距离 $|n^T p_i + d| < \epsilon$（常取 $\epsilon = 3\,\text{mm}$）的内点数量；
3. 重复迭代 $N_{\text{iter}} = \frac{\ln(1 - P)}{\ln(1 - w^3)}$ 次（若桌面内点占比 $w = 0.5$，要求置信度 $P = 0.999$，仅需 $N_{\text{iter}} = 52$ 次采样！），取内点最多的平面再用全部内点重拟合一次；
4. 剔除平面内点，对剩余前景点做欧氏距离聚类 (`DBSCAN`)，桌面上彼此独立的各个物体点云簇就干净地分离出来了。

### 4.4 刚体点云配准：Point-to-Point vs Point-to-Plane ICP

当需要将多视角点云精细拼接，或将已知物体 CAD 模板点云 $\mathcal{P} = \{p_i\}$ 对齐到场景观测点云 $\mathcal{Q} = \{q_i\}$ 时，**迭代最近点 (ICP)** 在“最近邻匹配”与“位姿求解”之间交替迭代：

- **Point-to-Point ICP**：最小化对应点欧氏距离平方和 $\sum_i \| R p_i + t - q_i \|_2^2$。去质心后可通过 **SVD (Kabsch/Umeyama 算法)** 一步求得闭式解（注意需检查 $\det(V U^T) = +1$ 防止镜像反射），但当两片点云在平面上错位滑动时收敛极慢（一阶线性收敛）。
- **Point-to-Plane ICP（工业首选）**：最小化变换后的源点沿目标点**法向**的投影距离平方和：

$$
E(R, t) = \sum_i \Big( \big(R p_i + t - q_i\big) \cdot n_{q_i} \Big)^2
$$

  这允许点云沿平坦表面无阻力切向滑移，同时瞬间锁死法向贴合度！利用 [Phase 1](../phase-1-spatial-math/CONCEPT.md) 小角度李代数近似 $R \approx I + [\delta\phi]_\times$（其中 $\delta\phi \in \mathbb{R}^3$），有 $(R p_i + t - q_i) \cdot n_{q_i} \approx (p_i \times n_{q_i})^T \delta\phi + n_{q_i}^T t + (p_i - q_i)\cdot n_{q_i}$，直接化为关于 $6$ 维增量 $[\delta\phi^T, t^T]^T \in \mathbb{R}^6$ 的线性最小二乘方程（高斯-牛顿法，二阶超线性收敛）。注意 ICP 是局部优化器，初始位姿偏差超过约 $30^\circ$ 时需配合 FPFH 特征 + RANSAC 全局粗配准或视觉基础模型初始化。

---

## 5. 视觉基础模型赋能开放词汇 3D 感知

传统封闭集检测器只能识别训练集中预定义的几十个类别，无法应对真实家庭或柔性产线中千变万化的自然语言指令（如“把最左边的蓝色绝缘胶带递给我”）。现代具身感知采取**“2D 互联网视觉基础模型提取开放语义 + 3D 几何反投影恢复物理空间”**的黄金范式。

### 5.1 开放词汇 3D 锚定：Grounded-SAM 2 + 点云反投影

```text
自然语言指令 "red ceramic mug"
       │
       ▼
Grounding DINO / OWLv2 (开放词汇 2D 检测框) ──▶ SAM 2 (亚像素级实例掩码 M ∈ {0,1}^{H×W})
                                                        │
                     ┌──────────────────────────────────┴──────────────────────────────────┐
                     ▼ (形态学腐蚀 2~3 px 剥离边缘飞点!)                                    ▼
         结合对齐深度图 D 与内参 K 反投影                                      变换至基座系 {base} + SOR 去噪
                     │                                                                     │
                     └────────────────────▶ 目标物体干净 3D 点云簇 P_obj + 3D 包围盒/中位数质心
```

工程关键细节：直接拿 SAM 2 的原始边缘像素去索引深度图，极易把深度跳变处的背景桌面飞点卷进来，导致算出的 3D 包围盒向后拉长几十厘米。**反投影前对 2D 二值掩码做 $3\times 3$ 或 $5\times 5$ 核腐蚀 (`cv2.erode`)，并在反投影后用坐标中位数 (`np.median`) 替代均值计算 3D 锚点**，鲁棒性立竿见影。

### 5.2 DINOv2 稠密特征与零样本跨物体部件可供性 (Part Affordance)

知道物体在哪只是第一步，灵巧操作更关心**部件级功能可供性 (Part-Level Affordance)**：递剪刀要抓塑料指环，倒水要抓壶柄，拧瓶盖要捏住顶部旋钮。

自监督视觉基础模型 **DINOv2** 展现出了惊人的涌现特性：无需任何人工部件标注，其 ViT 输出的稠密图像块特征图 $F \in \mathbb{R}^{H_p \times W_p \times D}$ 在不同形状、颜色甚至跨类别的物体之间，天然对齐了**功能同构的几何部件**（例如马克杯把手、电水壶把手与保温杯把手的余弦相似度极高）。

因此，只需在一张参考图上点击一次“刀柄”像素记录参考特征向量 $f_{\text{ref}} \in \mathbb{R}^D$，即可在全新场景中零样本定位任意刀具的刀柄 3D 区域：

```python
import torch
import torch.nn.functional as F

@torch.no_grad()
def localize_part_affordance_2d(
    patch_tokens: torch.Tensor,   # [1, H_p, W_p, D] DINOv2 稠密特征图
    ref_part_vec: torch.Tensor,   # [D] 单样本参考部件（如“刀柄/杯柄”）归一化特征
    img_hw: tuple[int, int],      # (H, W) 原始 RGB-D 分辨率
) -> tuple[tuple[int, int], torch.Tensor]:
    """计算像素级余弦相似度热力图 [H, W]，返回最佳可供性像素坐标 (u*, v*)"""
    feat_up = F.interpolate(
        patch_tokens.permute(0, 3, 1, 2), size=img_hw, mode="bilinear", align_corners=False
    )[0]                                                          # [D, H, W]
    feat_norm = F.normalize(feat_up, dim=0)
    ref_norm = F.normalize(ref_part_vec, dim=0)[:, None, None]    # [D, 1, 1]
    heatmap = (feat_norm * ref_norm).sum(dim=0)                   # [H, W] ∈ [-1, 1]
    flat_idx = int(heatmap.argmax())
    v_star, u_star = divmod(flat_idx, img_hw[1])                  # 注意行号是 v，列号是 u！
    return (u_star, v_star), heatmap
```

再将高响应区域与目标掩码相交并反投影到 3D 点云，就能精确锁定“只属于杯柄”的三维子点云簇供抓取采样器使用！

---

## 6. 6DoF 物体位姿估计与抓取位姿生成

拿到目标物体的三维观测后，如何生成夹爪的 6DoF 目标位姿 ${}^{\text{base}}T_{\text{grasp}} \in SE(3)$？工业界并存两条互补的技术路线：

### 6.1 路线 A：实例/零样本 6DoF 物体位姿估计（FoundationPose 渲染—比对思想）

当任务要求**高精度功能性操作**（如将方形插头对准插座、将杯子挂到杯架挂钩上）时，我们需要知道物体自身规范坐标系 `{obj}` 在相机中的精确位姿 ${}^{\text{cam}}T_{\text{obj}} \in SE(3)$，再乘以离线定义好的相对抓取/装配偏置 ${}^{\text{obj}}T_{\text{grasp}}$。

以 **FoundationPose (CVPR 2024)** 为代表的现代零样本 6DoF 位姿估计器统一了“有 CAD 模型”与“仅有几张参考图（现场快速重建神经隐式场）”两种设定，其核心引擎是**渲染—比对 (Render-and-Compare)** 闭环：
1. **全局假设采样**：在 2D 掩码与深度中位数确定的 3D 位置附近，按正二十面体均匀离散化 $SO(3)$ 球面生成数百个初始候选位姿 $\{T_k^{(0)}\}$；
2. **并行神经渲染与迭代精修**：在 GPU 上并行渲染所有候选位姿下的合成 RGB-D 块，与真实观测 RGB-D 块一同送入 Transformer 精修网络，直接预测解耦的平移增量 $\Delta t$ 与 [Phase 1](../phase-1-spatial-math/CONCEPT.md) 6D 连续旋转增量 $\Delta R_{\text{6D}}$，迭代更新位姿；
3. **层次化重打分**：通过自注意力对比网络对所有精修后的候选位姿全局排序，输出最优 ${}^{\text{cam}}T_{\text{obj}}$，在新物体上即可达到亚毫米至毫米级精度。

### 6.2 路线 B：无模型直接 6DoF 抓取生成（对偶摩擦锥与夹爪碰撞过滤）

在杂乱分拣、桌面清理等开放场景中，我们根本没有成千上万件未知商品的 CAD 模型或参考图，只需“把它稳稳抓起来”。此时跳过物体坐标系，直接从局部三维几何生成平行夹爪位姿！

#### 物理基石：对偶抓取 (Antipodal Grasp) 与摩擦锥力闭合

```text
         左指内侧       接触点 p₁               接触点 p₂       右指内侧
           ┃            ●───── (-n₁)     (-n₂) ─────●            ┃
           ┃          ╱   ╲                       ╱   ╲          ┃
           ┃────────●───────┼───────────────────┼───────●────────┃  ◀── 连线 v₁₂ 同时落在两侧摩擦锥内!
           ┃          ╲   ╱  半顶角 θ_f=arctan(μ) ╲   ╱          ┃      夹爪闭合力不会把物体挤飞
           ┃            │                           │            ┃
                        └─────────── w ≤ w_max ─────┘
```

设二指平行夹爪最大张开宽度为 $w_{\max}$，手指与物体表面静摩擦系数为 $\mu$（对应摩擦圆锥半顶角 $\theta_f = \arctan\mu$）。若两个表面接触点 $p_1, p_2 \in \mathbb{R}^3$（外法向分别为 $n_1, n_2$，故物体内法向为 $-n_1, -n_2$）之间的单位连线向量 $v_{12} = \frac{p_2 - p_1}{\|p_2 - p_1\|}$ 同时落在两个接触点的摩擦锥内部（**Nguyen 定理**）：

$$
(-n_1) \cdot v_{12} \ge \cos(\arctan\mu), \qquad (-n_2) \cdot (-v_{12}) \ge \cos(\arctan\mu), \qquad \|p_2 - p_1\| \le w_{\max}
$$

则在三维空间中该二指夹持可抵抗沿指间连线的滑脱，配合指垫微形变软接触（抗扭转摩擦）即可构成稳定的**对偶力闭合抓取 (Antipodal Force-Closure Grasp)**！绕指间连线轴 $v_{12}$ 旋转不同切入角 $\gamma \in [0, 2\pi)$，就张成了一族候选 6DoF 夹爪位姿 $T_{\text{grasp}} \in SE(3)$。

#### 深度学习抓取网络与三盒碰撞几何校验

由于单视角相机看不到物体背面的接触点 $p_2$，工业界标准神经网络（如 **Contact-GraspNet**、**AnyGrasp**）将自由空间的 6DoF 搜索锚定在**可见三维点云表面**：对点云中的每个候选接触点 $c \in \mathcal{P}$，网络根据局部三维几何上下文直接预测抓取置信度、闭合轴方向、接近方向与夹爪张开宽度。

无论是几何对偶采样还是神经网络输出，送给机械臂前都必须经过**夹爪几何碰撞与咬合检验**：将全场景（含桌面与邻近杂物！）点云变换到候选夹爪局部坐标系 $P_g = T_{\text{grasp}}^{-1} P_{\text{scene}}$，检查四个轴对齐立方盒 (AABB)：
- **左指盒、右指盒、掌心底座盒**：内部包含的场景点数量必须严格等于 $0$（否则手指下探时会撞桌或撞翻邻物）；
- **两指间闭合咬合盒 (Bite Box)**：内部必须包含足够数量的目标物体点（防止擦边抓空）。

```python
import numpy as np

def filter_collision_free_grasp(
    scene_pts: np.ndarray,      # [N, 3] 全场景点云 (含桌面与邻近障碍, 单位 m)
    T_grasp: np.ndarray,        # [4, 4] 候选夹爪位姿: X=闭合方向, Y=指厚法向, Z=接近方向
    open_width: float = 0.08,   # 夹爪张开内宽 (m)
    finger_thick: float = 0.01, # 单指厚度 (m)
    finger_depth: float = 0.04, # 手指深入长度 (m)
) -> bool:
    """三盒碰撞检测 + 指间咬合非空校验（夹爪局部坐标系原点位于两指尖中心）"""
    R, t = T_grasp[:3, :3], T_grasp[:3, 3]
    p_local = (scene_pts - t) @ R                          # 等价于 R^T (p - t)，[N, 3]
    x, y, z = p_local[:, 0], p_local[:, 1], p_local[:, 2]

    in_y = np.abs(y) < 0.015                               # 指宽方向包络
    in_finger_z = (z > -finger_depth) & (z < 0.0)          # 指尖到指根深度段
    half_w = open_width / 2.0

    left_hit  = np.any((x > -half_w - finger_thick) & (x < -half_w) & in_y & in_finger_z)
    right_hit = np.any((x >  half_w) & (x <  half_w + finger_thick) & in_y & in_finger_z)
    palm_hit  = np.any((np.abs(x) < half_w + finger_thick) & in_y & (z <= -finger_depth) & (z > -finger_depth - 0.05))
    has_bite  = np.sum((np.abs(x) < half_w) & in_y & in_finger_z) >= 15
    return bool((not left_hit) and (not right_hit) and (not palm_hit) and has_bite)
```

| 维度 | 俯视平面抓取 (4DoF Top-Down) | 无模型 6DoF 抓取 (AnyGrasp / 对偶采样) | 物体 6DoF 位姿估计 (FoundationPose) |
| :--- | :---: | :---: | :---: |
| **自由度空间** | $(x, y, z, \text{yaw})$ 垂直向下 | 完整 $SE(3)$ 任意倾斜切入 | 完整 $SE(3)$ 物体规范系位姿 |
| **是否需要物体模型** | ❌ 不需要 | ❌ 不需要（任意未知杂物即插即用） | ⚠️ 需 CAD 模型或数张多视角参考图 |
| **杂乱堆叠/侧面抓取** | ❌ 极易撞盒壁或无法抓扁平物 | **✅ 可从侧面/斜向灵巧避障切入** | ✅ 配合预定义抓取库支持多方向抓取 |
| **下游任务能力** | 仅限抓起丢入料框 (Bin-Picking) | 抓起、递交、配合部件掩码定向抓握 | **支持毫米级精密插装、挂置、倾倒** |

---

## 7. 现代三维场景表征对比矩阵

除了离散点云，机器人该如何把多帧 RGB-D 观测融合为统一的场景三维记忆？不同下游模块对三维表征的诉求截然不同：

- **体素占据栅格与符号距离场 (OctoMap / TSDF / ESDF)**：利用相机光线投射 (Raycasting) 显式区分**占据 (Occupied)**、**自由无障空间 (Free)** 与**视线遮挡未知区 (Unknown)**！其中 **ESDF (欧氏符号距离场)** 在每个三维网格直接存储“到最近障碍物表面的米制距离 $d(x)$ 及其梯度 $\nabla d(x)$”，使 Phase 6 的轨迹优化器能在 $O(1)$ 时间内做碰撞推离。
- **神经辐射场 (NeRF) vs 三维高斯泼溅 (3D Gaussian Splatting, 3DGS)**：NeRF 用隐式 MLP 编码体积密度与颜色，渲染透明反光物体效果好但光线步进极慢且难以随物体移动局部编辑；**3DGS** 用数万个显式三维椭球高斯原语 $\mathcal{G}_i = (\mu_i \in \mathbb{R}^3,\ \Sigma_i = R_i S_i S_i^T R_i^T,\ \alpha_i,\ c_i)$ 表征场景，既能通过 GPU 瓦片光栅化实现 $>100\,\text{FPS}$ 照片级新视角渲染，又能直接对单个物体的高斯簇施加刚体变换 $\mu_i' = R\mu_i + t$——成为构建 **Real-to-Sim 视觉数字孪生**（为 Phase 9/10 策略合成逼真视觉训练数据）的头号利器！

| 表征方式 | 实时构建速度 | 新视角视觉保真度 | 碰撞与距离梯度查询 | 区分“自由空气”与“遮挡盲区” | 局部物体刚体移动编辑 | 具身智能核心定位 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **三维点云 (Point Cloud)** | **极快 ($<5\,\text{ms}$)** | 差（离散孔洞） | 慢（需建 KD-Tree） | ❌ 无法区分 | ✅ 直接乘 $T$ | 单帧高频抓取采样、ICP 配准 |
| **OctoMap (概率八叉树)** | 快（CPU 实时） | 无纹理 | 中（树节点查询） | **✅ 概率占据更新** | ⚠️ 需重投射更新 | 移动操作大尺度导航避障地图 |
| **TSDF / ESDF 体素场** | 快（GPU 毫秒级，如 nvblox） | 中（Marching Cubes 网格） | **✅ $O(1)$ 查表得 $d(x), \nabla d$** | **✅ 射线积分显式截断** | ⚠️ 静态场为主 | **机械臂实时无碰撞运动规划 (CuRobo)** |
| **NeRF (隐式神经场)** | 慢（秒至分钟级） | 极高 | 慢（需查询 MLP 密度） | ⚠️ 隐式低密度近似 | ❌ 耦合在权重中 | 离线高反光/透明物体精细网格重建 |
| **3DGS (三维高斯泼溅)** | 较快（秒级增量优化） | **极高 ($>100\,\text{FPS}$)** | 中（椭球包络近似） | ⚠️ 稀疏区域存在漂浮物 | **✅ 显式椭球直接变换** | **Real-to-Sim 视觉孪生、可微渲染位姿追踪** |

---

## 8. 工业界高频踩坑指南

| # | 坑 | 典型症状 | 根因与工程解决方案 |
| :---: | :--- | :--- | :--- |
| 1 | **深度单位未转米或未对齐 RGB** | 点云膨胀 1000 倍，或扣出的水杯点云混入半张桌面 | RealSense 原始深度为 `uint16`（D435 单位 $1\,\text{mm}$，D405 单位 $0.1\,\text{mm}$），务必乘 `depth_scale` 转 `float32` 米；反投影前必须开启硬件/驱动 `align_depth_to_color` |
| 2 | **OpenCV 与仿真渲染相机系搞混** | 仿真点云上下颠倒且朝相机背后延伸；深度值全挤在 `0.99` 附近 | OpenCV 相机系是 `RDF`（$+X$ 右 $+Y$ 下 $+Z$ 前），MuJoCo/OpenGL 渲染系是 `RUB`（$+X$ 右 $+Y$ 上 $-Z$ 前）；且 MuJoCo `zbuffer` 是非线性透视缓冲 $[0,1]$，必须先用 `z_near, z_far` 线性化再翻转 $Y, Z$ 轴（回顾 Phase 3） |
| 3 | **图像缩放/裁剪后未同步修改 $K$** | 画面中心抓取尚可，越靠近画面四周抓取位置偏差越大 | 封装 `CameraIntrinsics` 类，将 `resize()` 与 `crop()` 绑定在图像与矩阵 $K$ 上原子化同步执行 |
| 4 | **手眼标定只平移或单轴微转** | 标定重投影误差看似很小，换个姿态去抓偏出 $3\text{–}5\,\text{cm}$ | $R_A = I$ 导致 $(R_A - I)t_X = 0$ 彻底退化；采集时必须绕至少两根不平行轴旋转 $>30^\circ$，并用“末端尖探针触碰固定角点”做物理闭环精度验收（目标 $< 2\,\text{mm}$） |
| 5 | **`Eye-to-Hand` 调 OpenCV 传反矩阵** | 标定出的相机位置跑到地下或随机械臂乱跳 | `cv2.calibrateHandEye` 默认求眼在手上；眼在手外模式传入的第一个序列必须是 ${}^{\text{ee}}T_{\text{base}} = ({}^{\text{base}}T_{\text{ee}})^{-1}$，切记用下标消去律写三行单元测试自证 |
| 6 | **2D 分割掩码直接反投影不腐蚀** | 目标 3D 质心总是偏在物体后方半空中，包围盒奇长无比 | 物体轮廓边缘存在前景—背景混合飞点；反投影前对 2D mask 腐蚀 $2\text{–}4\,\text{px}$，反投影后叠加 SOR 滤波并用中位数估计质心 |
| 7 | **PCA 法向未做视点朝向消歧** | Point-to-Plane ICP 发散，或对偶抓取算出“从物体内部向外撑”的诡异姿态 | PCA 特征向量正负号随机；计算完法向立即执行 `normals[dot(normals, cam_pos - pts) < 0] *= -1` |
| 8 | **透明水杯与不锈钢件深度黑洞** | 机械臂无视玻璃杯直接一爪砸向桌面 | 红外结构光被折射/镜面反射；工业对策：① 双目 RGB 输入跑基础模型立体匹配（如 **FoundationStereo**）直接恢复透明物体深度；② 镜头加装线性偏振片压制高光 |
| 9 | **把单视角点云直接当避障全图** | 机械臂绕过水杯时横穿水杯后方的遮挡阴影区，撞翻杯后隐藏药瓶 | 点云里“没有点”不代表“没有障碍物”，可能是被前景挡住了视线！运动规划前必须用 Raycasting 构建占据栅格/ESDF，将遮挡阴影区标记为保守不可通行或主动移动腕部相机补看 |
| 10 | **全局相机支架微碰导致外参静默漂移** | 昨天成功率 95% 的系统今天突然全部抓偏 $2\,\text{cm}$ | 相机离桌面 $1\,\text{m}$ 时，支架被碰偏仅 $1^\circ$ 就会产生 $1 \times \tan 1^\circ \approx 17.5\,\text{mm}$ 平移误差！应在基座贴一枚固定 AprilTag，每次开机 1 秒自动校验外参偏移并报警 |

---

## 9. 总结与下一阶段衔接

### 核心要点回顾

- ✅ 具身感知输出的不是像素框，而是带明确参考系（如 `{base}`）的米制三维几何、功能可供性与 6DoF 位姿 $T \in SE(3)$
- ✅ 针孔内参 $K$ 决定像素射线方向，对齐后的米制深度 $z$ 决定沿射线的物理距离；图像几何变换必须同步更新 $K$
- ✅ 手眼标定无论是 `Eye-in-Hand` ($X={}^{\text{ee}}T_{\text{cam}}$) 还是 `Eye-to-Hand` ($X={}^{\text{base}}T_{\text{cam}}$)，都能用下标消去法则三步导出 $AX=XB$，且标定动作必须具备多轴大幅度旋转激励
- ✅ 点云处理标准管线：工作空间裁剪 → 体素下采样 → SOR 滤飞点 → 朝向一致的 PCA 法向估计 → RANSAC 去平面 → Point-to-Plane ICP 配准
- ✅ Grounded-SAM 2 解决开放词汇物体级 3D 锚定，DINOv2 稠密特征解决零样本跨实例部件级可供性（抓刀柄而非刀刃）
- ✅ 有模型/参考图求精确功能位姿用渲染—比对（FoundationPose），无模型未知杂物抓取用对偶摩擦锥采样或接触锚定网络（AnyGrasp）加三盒碰撞过滤
- ✅ 场景表征各司其职：ESDF/OctoMap 负责显式自由空间与碰撞梯度，3DGS 负责高帧率照片级 Real-to-Sim 视觉数字孪生

### 与前后阶段的连接

```text
Phase 1 (SE(3)/李代数) + Phase 3 (RGB-D 渲染) + Phase 4 (TF2 时间同步)
                        │
                        ▼
           Phase 5 (具身三维感知与空间智能)
                        │
     ┌──────────────────┼──────────────────────┐
     ▼                  ▼                      ▼
  Phase 6            Phase 9 / 10           Phase 11
输出目标 6DoF 抓取位姿  双视角相机配置经验与    开放词汇 3D 目标簇升级为
与 ESDF 障碍物距离场 ──▶ 预训练视觉编码器直通 ──▶ 跨房间分层三维语义场景图
交给 RRT* 与阻抗控制器   ACT / Diffusion / VLA   支撑长程视觉语言导航 (VLN)
```

感知模块已经算出了无碰撞的目标抓取位姿 ${}^{\text{base}}T_{\text{grasp}}$ 与场景障碍物几何——接下来，机械臂如何规划一条绕开所有障碍物的平滑关节轨迹，又如何在接触硬桌面或插孔的瞬间避免刚性碰撞炸机？

**下一步**：[Phase 6 — 运动规划与现代控制理论](../phase-6-planning-control/CONCEPT.md)

---

## 📖 延伸阅读

- Russ Tedrake, *Robotic Manipulation* (MIT 6.4210 在线教材), Chapters 4–6（几何感知、ICP、手眼标定与反投影）—— `manipulation.csail.mit.edu`
- Tsai & Lenz, *A New Technique for Fully Autonomous and Efficient 3D Robotics Hand/Eye Calibration*, IEEE TRA 1989（手眼标定 $AX=XB$ 奠基之作）
- Wen et al., *FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects*, CVPR 2024
- Fang et al., *AnyGrasp: Robust and Efficient Grasp Perception in Spatial and Temporal Domains*, IEEE TRO 2023
- Sundermeyer et al., *Contact-GraspNet: Efficient 6-DoF Grasp Generation in Cluttered Scenes*, ICRA 2021
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024
- Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023
- Wen et al., *FoundationStereo: Zero-Shot Stereo Matching*, CVPR 2025（攻克透明与高反光物体深度黑洞的利器）
