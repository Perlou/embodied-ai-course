# 🤖 具身智能系统课程 (Embodied AI: From Spatial Math to VLA & Real Robots)

> **定制对象**：具备深度学习基础（PyTorch / Transformer / Diffusion / LLM）的资深程序员向具身智能专家转型  
> **核心主线**：三维空间与本体运动学 → MuJoCo 仿真与感知控制 → 机器人 RL 与 Sim-to-Real → 现代模仿学习 (ACT / Diffusion / Flow) → VLA 具身基础模型 ($\pi_0$ / OpenVLA) 与世界模型  
> **硬件适配**：日常学习原生支持 **macOS (Apple Silicon)**，大规模并行训练与 7B+ VLA 微调无缝衔接云端 **Linux + NVIDIA GPU**  
> **预计时长**：22–24 周（每周投入 10–15 小时）

---

## 🚀 快速开始

### 1. 环境准备（macOS / Linux 通用）

推荐使用 Python 3.10–3.12 创建独立虚拟环境（以获得最佳的机器人与仿真轮子兼容性）：

```bash
cd embodied-ai-course

# 创建并激活虚拟环境
python3 -m venv venv
source venv/bin/activate

# 安装核心依赖（NumPy / PyTorch / MuJoCo / Gymnasium 等）
pip install -r requirements.txt

# 验证空间计算与硬件加速状态
python -c "import numpy, torch; print(f'NumPy {numpy.__version__}, PyTorch {torch.__version__}, MPS={torch.backends.mps.is_available()}')"
```

### 2. 按阶段学习（概念先行 + 代码实证）

**每个阶段目录 (`src/phase-X-*/`) 均内置两份核心文档：**
- `README.md`：本阶段学习目标、任务清单、运行指南与通关自检表；
- `CONCEPT.md`：**深入浅出的核心概念长文**（专为资深程序员编写：包含软件架构心智映射、ASCII 几何/系统图解、带维度与物理单位的核心公式、主流方案对比矩阵与工业级避坑指南）。

```bash
# 第一步：阅读第 1 阶段核心概念长文
# 打开 src/phase-1-spatial-math/CONCEPT.md

# 第二步：运行第 1 阶段可交互教学代码（自动保存可视化图表至 outputs/phase-1/）
python src/phase-1-spatial-math/01-3d-vectors-frames.py
python src/phase-1-spatial-math/04-homogeneous-se3.py
python src/phase-1-spatial-math/06-transform-tree.py
```

---

## 📂 项目结构

```text
embodied-ai-course/
├── README.md                                   # 课程介绍、快速开始与总进度表
├── ROADMAP.md                                  # 学习路线图（Mermaid 可视化）与项目矩阵
├── LEARNING_PLAN.md                            # 24 周详细计划、论文阅读清单与职业转型指南
├── CONCEPTS.md                                 # 具身智能全局核心概念与符号速查词典
├── requirements.txt                            # 本地核心依赖与云端进阶扩展说明
├── src/
│   ├── phase-1-spatial-math/                   # Phase 1:  3D 空间数学与刚体变换 (SO3/SE3/四元数/TF树)
│   ├── phase-2-kinematics-dynamics/            # Phase 2:  机器人运动学与动力学 (URDF/MJCF/FK/IK/雅可比)
│   ├── phase-3-physics-simulation/             # Phase 3:  物理仿真引擎核心 (MuJoCo/接触力学/Gymnasium)
│   ├── phase-4-robotics-middleware/            # Phase 4:  机器人软件工程与中间件 (ROS2思想/LeRobot数据)
│   ├── phase-5-embodied-perception/            # Phase 5:  具身三维感知与空间智能 (标定/点云/6DoF/3DGS)
│   ├── phase-6-planning-control/               # Phase 6:  运动规划与现代控制 (RRT*/PID/阻抗控制/MPC)
│   ├── phase-7-robot-rl/                       # Phase 7:  机器人强化学习与高并发训练 (PPO/SAC/MJX)
│   ├── phase-8-locomotion-sim2real/            # Phase 8:  足式与人形控制及 Sim-to-Real (WBC/域随机化/RMA)
│   ├── phase-9-imitation-learning/             # Phase 9:  现代模仿学习 (遥操作/ACT/Diffusion & Flow Policy)
│   ├── phase-10-vla-models/                    # Phase 10: 具身大模型规划与 VLA (RT-2/OpenVLA/Pi-0双系统)
│   ├── phase-11-world-models-navigation/       # Phase 11: 具身世界模型与空间导航 (Dreamer/视频世界模型/VLN)
│   ├── phase-12-capstone-deployment/           # Phase 12: 软硬一体系统集成与毕业设计 (双环部署/HIL-SERL)
│   └── utils/                                  # 通用刚体变换库与三维坐标/轨迹可视化工具
├── notebooks/                                  # Jupyter 交互式推导与可视化实验
├── docs/                                       # 顶会论文精读笔记 (CoRL / RSS / ICRA) 与专题复盘
├── data/                                       # 机器人演示数据集 (LeRobotDataset / HDF5 / Open-X)
└── projects/                                   # 10 大阶段里程碑实战项目
```

**核心导航文档**：

- 🗺️ [ROADMAP.md](./ROADMAP.md) — 三大模块可视化路线图与里程碑实战项目表
- 📅 [LEARNING_PLAN.md](./LEARNING_PLAN.md) — 24 周逐周执行计划、86 个脚本蓝图、必读论文与岗位指南
- 📖 [CONCEPTS.md](./CONCEPTS.md) — 全局核心公式、坐标约定与架构范式速查手册

---

## 🎓 按阶段学习导览

### 第一部分：具身基石——空间数学、本体与仿真 (Phase 1–4)

从纯软件的“二维像素/一维文本 Token”跃迁到“三维刚体物理世界”，打通空间几何、机械臂运动学、MuJoCo 物理引擎与现代机器人中间件。

- **Phase 1: 3D 空间数学与刚体变换** — [README](./src/phase-1-spatial-math/README.md) | [CONCEPT](./src/phase-1-spatial-math/CONCEPT.md)
  ```bash
  python src/phase-1-spatial-math/01-3d-vectors-frames.py
  python src/phase-1-spatial-math/03-quaternions-slerp.py
  python src/phase-1-spatial-math/05-lie-algebra-6d-rot.py
  ```
- **Phase 2: 机器人运动学与动力学基础** — [README](./src/phase-2-kinematics-dynamics/README.md) | [CONCEPT](./src/phase-2-kinematics-dynamics/CONCEPT.md)
  ```bash
  python src/phase-2-kinematics-dynamics/03-poe-screw-theory.py
  python src/phase-2-kinematics-dynamics/06-constrained-qp-ik.py
  python src/phase-2-kinematics-dynamics/07-lagrangian-dynamics.py
  ```
- **Phase 3: 物理仿真引擎核心 (MuJoCo & Gymnasium)** — [README](./src/phase-3-physics-simulation/README.md) | [CONCEPT](./src/phase-3-physics-simulation/CONCEPT.md)
- **Phase 4: 机器人软件工程与中间件 (ROS 2 & LeRobot)** — [README](./src/phase-4-robotics-middleware/README.md) | [CONCEPT](./src/phase-4-robotics-middleware/CONCEPT.md)

### 第二部分：感知、控制与强化学习——身体精准控制与物理适应 (Phase 5–8)

让机器人“看得懂三维几何、摸得准接触柔顺、走得稳复杂地形”，掌握经典控制论与大规模并行强化学习 Sim-to-Real 闭环。

- **Phase 5: 具身三维感知与空间智能** — [README](./src/phase-5-embodied-perception/README.md) | [CONCEPT](./src/phase-5-embodied-perception/CONCEPT.md)
- **Phase 6: 运动规划与现代控制理论** — [README](./src/phase-6-planning-control/README.md) | [CONCEPT](./src/phase-6-planning-control/CONCEPT.md)
- **Phase 7: 机器人强化学习与高并发训练** — [README](./src/phase-7-robot-rl/README.md) | [CONCEPT](./src/phase-7-robot-rl/CONCEPT.md)
- **Phase 8: 足式/人形运动控制与 Sim-to-Real** — [README](./src/phase-8-locomotion-sim2real/README.md) | [CONCEPT](./src/phase-8-locomotion-sim2real/CONCEPT.md)

### 第三部分：具身大脑前沿——模仿学习、VLA 与世界模型 (Phase 9–12)

深入具身智能最前沿核心地带：从 ACT / Diffusion Policy / Flow Matching 灵巧操作策略，到 $\pi_0$ / OpenVLA 双系统端到端 VLA 大模型、具身世界模型与真机数据飞轮。

- **Phase 9: 现代模仿学习与视觉运动策略** — [README](./src/phase-9-imitation-learning/README.md) | [CONCEPT](./src/phase-9-imitation-learning/CONCEPT.md)
- **Phase 10: 具身大模型规划与 VLA 架构深度解析** — [README](./src/phase-10-vla-models/README.md) | [CONCEPT](./src/phase-10-vla-models/CONCEPT.md)
- **Phase 11: 具身世界模型与空间导航前沿** — [README](./src/phase-11-world-models-navigation/README.md) | [CONCEPT](./src/phase-11-world-models-navigation/CONCEPT.md)
- **Phase 12: 软硬一体系统集成与毕业设计实战** — [README](./src/phase-12-capstone-deployment/README.md) | [CONCEPT](./src/phase-12-capstone-deployment/CONCEPT.md)

---

## 🛠️ 技术栈分层

| 层级 | 本地主力 (macOS Apple Silicon 原生) | 云端进阶 / 工业部署扩展 (Linux + NVIDIA GPU) |
| :--- | :--- | :--- |
| **空间数学与运动学** | `NumPy`, `SciPy`, `Pinocchio` | `PyTorch3D`, `CuRobo` (GPU 并行运动规划) |
| **物理仿真引擎** | `MuJoCo 3.x`, `Gymnasium` | `MuJoCo Playground (MJX)`, `NVIDIA Isaac Lab` |
| **三维感知与表征** | `OpenCV`, `Trimesh`, `Open3D`, `DINOv2` | `Grounded-SAM 2`, `FoundationPose`, `gsplat (3DGS)` |
| **机器人学习与 VLA** | `PyTorch 2.x (MPS)`, `Diffusers`, `LeRobot`, `SmolVLA` | `OpenVLA / OpenVLA-OFT`, `openpi (π0 / π0.5)`, `GR00T` |
| **中间件与真机落地** | `Python SharedMemory`, `ZeroMQ`, `LeRobot SO-100 HAL` | `ROS 2 Humble/Jazzy`, `ONNX Runtime`, `TensorRT` |

---

## 📈 学习进度追踪

| 阶段 | 主题 | 核心概念 (`CONCEPT.md`) | 代码进度 | 状态 |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 1** | 3D 空间数学与刚体变换 | ✅ 已就绪 | 6/6 | ✅ 已完成 |
| **Phase 2** | 机器人运动学与动力学基础 | ✅ 已就绪 | 7/7 | ✅ 已完成 |
| **Phase 3** | 物理仿真引擎核心 | ✅ 已就绪 | 0/7 | 🚀 下一阶段 |
| **Phase 4** | 机器人软件工程与中间件 | ✅ 已就绪 | 0/6 | ⏳ 待开始 |
| **Phase 5** | 具身三维感知与空间智能 | ✅ 已就绪 | 0/8 | ⏳ 待开始 |
| **Phase 6** | 运动规划与现代控制理论 | ✅ 已就绪 | 0/7 | ⏳ 待开始 |
| **Phase 7** | 机器人强化学习与高并发训练 | ✅ 已就绪 | 0/8 | ⏳ 待开始 |
| **Phase 8** | 足式/人形运动控制与 Sim-to-Real | ✅ 已就绪 | 0/7 | ⏳ 待开始 |
| **Phase 9** | 现代模仿学习与视觉运动策略 | ✅ 已就绪 | 0/8 | ⏳ 待开始 |
| **Phase 10** | 具身大模型规划与 VLA 架构 | ✅ 已就绪 | 0/8 | ⏳ 待开始 |
| **Phase 11** | 具身世界模型与空间导航前沿 | ✅ 已就绪 | 0/7 | ⏳ 待开始 |
| **Phase 12** | 软硬一体系统集成与毕业设计 | ✅ 已就绪 | 0/7 | ⏳ 待开始 |

---

**Welcome to Physical AI! 🦾**  
资深程序员在系统工程、并发状态管理、抽象解耦与调试排障上的深厚积淀，正是当前具身智能从“实验室 Demo”走向“通用物理智能产品”最稀缺的核心竞争力。
