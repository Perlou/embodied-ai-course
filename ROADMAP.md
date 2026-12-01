# 🗺️ 具身智能系统课程学习路线图

> **当前状态**: 🚀 第 1–2 阶段已完成，即将进入 `Phase 3: 物理仿真引擎核心 (MuJoCo & Gymnasium)`  
> **概念文档覆盖**: 12/12 阶段 `CONCEPT.md` 与 `README.md` 全部就绪  
> **代码实训进度**: Phase 1–2 已就绪并通过验证 (13/86 规划脚本)

---

## 📅 学习路径全景图

```mermaid
graph TD
    classDef done fill:#d4edda,stroke:#28a745,stroke-width:2px;
    classDef current fill:#fff3cd,stroke:#ffc107,stroke-width:4px;
    classDef future fill:#f8f9fa,stroke:#6c757d,stroke-width:2px,stroke-dasharray: 5 5;

    subgraph Part1["第一部分：具身基石——空间数学、本体与仿真 (5-6周)"]
        P1["Phase 1: 3D空间数学与刚体变换"]:::done
        P2["Phase 2: 机器人运动学与动力学"]:::done
        P3["Phase 3: 物理仿真引擎核心 MuJoCo"]:::current
        P4["Phase 4: 机器人软件工程与中间件"]:::future
    end

    subgraph Part2["第二部分：感知、控制与强化学习——身体与物理交互 (8周)"]
        P5["Phase 5: 具身三维感知与空间智能"]:::future
        P6["Phase 6: 运动规划与现代控制理论"]:::future
        P7["Phase 7: 机器人强化学习与并行训练"]:::future
        P8["Phase 8: 足式/人形控制与 Sim-to-Real"]:::future
    end

    subgraph Part3["第三部分：具身大脑前沿——模仿学习、VLA与世界模型 (9-10周)"]
        P9["Phase 9: 现代模仿学习 ACT/Diffusion/Flow"]:::future
        P10["Phase 10: 具身大模型与 VLA 架构 (Pi-0/OpenVLA)"]:::future
        P11["Phase 11: 具身世界模型与空间导航"]:::future
        P12["Phase 12: 软硬一体系统集成与毕业设计"]:::future
    end

    P1 --> P2
    P2 --> P3
    P3 --> P4
    P4 --> P5
    P5 --> P6
    P6 --> P7
    P7 --> P8
    P5 --> P9
    P6 --> P9
    P8 --> P10
    P9 --> P10
    P10 --> P11
    P11 --> P12
```

---

## 📍 详细阶段能力里程碑

### 🏗️ 第一部分：具身基石——空间数学、本体与仿真 (Phase 1–4)

建立三维物理世界的直觉与工程底座，彻底打通坐标系、机械臂几何模型与物理引擎状态机。

#### Phase 1: 3D 空间数学与刚体变换
- [x] 右手定则、正交旋转矩阵 $SO(3)$ 与欧拉角万向节死锁机理
- [x] 单位四元数 (`wxyz` vs `xyzw` 规范) 与球面插值 SLERP
- [x] 齐次变换矩阵 $SE(3)$ 与手眼坐标变换链
- [x] 李群/李代数 ($so(3)/se(3)$) 指数映射与神经网络 6D 连续旋转表征
- [x] **实战**: 迷你版 ROS 2 `TF2` 动态坐标变换树构建与三维可视化

#### Phase 2: 机器人运动学与动力学基础
- [x] 解析 URDF 与 MJCF 机器人连杆—关节树拓扑
- [x] 正运动学：DH 参数法 vs 现代旋量指数积公式 (PoE)
- [x] 空间/物体雅可比矩阵、奇异位形与可操作度椭球
- [x] 数值逆运动学：阻尼最小二乘 (DLS) 与带限位约束的二次规划 (QP-IK)
- [x] 拉格朗日动力学方程 $M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q) = \tau$ 与重力补偿
- [x] **实战**: 6-DoF 工业机械臂通用逆运动学求解器

#### Phase 3: 物理仿真引擎核心
- [ ] 理解 MuJoCo `mjModel`（静态拓扑）与 `mjData`（动态状态）分离架构
- [ ] 掌握位置/速度/力矩伺服执行器、软接触力学与摩擦锥配置
- [ ] 多视角离屏 RGB-D 相机渲染与米制深度还原
- [ ] **实战**: 标准 `Gymnasium` 桌面机械臂抓取环境与键盘遥操作数采器

#### Phase 4: 机器人软件工程与中间件
- [ ] 机器人多频实时分层架构（1kHz 伺服环 / 50Hz 策略环 / 2Hz 规划环）
- [ ] ROS 2 核心设计模式（DDS Pub/Sub、Service、Action、QoS、TF2 时间缓冲）
- [ ] 跨进程零拷贝共享内存图像流与 `HuggingFace LeRobotDataset` 数据规范
- [ ] **实战**: 异步双速率推理—控制解耦中间件框架

---

### 🦾 第二部分：感知、控制与强化学习——身体控制与物理适应 (Phase 5–8)

掌握从三维视觉理解、无碰撞平滑柔顺控制，到大规模并行强化学习与跨越虚实鸿沟的工业方法论。

#### Phase 5: 具身三维感知与空间智能
- [ ] 针孔相机内参反投影与手眼标定 ($AX=XB$：Eye-in-Hand / Eye-to-Hand)
- [ ] RGB-D 点云滤波、RANSAC 平面分割与 ICP 配准
- [ ] 开放词汇三维锚定 (DINOv2 + Grounded-SAM 2) 与 6DoF 位姿/抓取采样
- [ ] 3D Gaussian Splatting (3DGS) 与占据栅格空间表征
- [ ] **实战**: 开放词汇语言驱动的桌面目标 6DoF 抓取点生成系统

#### Phase 6: 运动规划与现代控制理论
- [ ] 构型空间碰撞检测、采样运动规划 (RRT / RRT*) 与 Minimum-Jerk 轨迹生成
- [ ] 关节空间 PID 抗饱和控制与操作空间控制 (OSC)
- [ ] 接触密集型操作灵魂：**笛卡尔阻抗控制 (Impedance Control)**
- [ ] 最优控制导论：LQR 与模型预测控制 (MPC)
- [ ] **实战**: 基于 RRT* 避障与柔顺阻抗控制的桌面擦拭/插孔控制器

#### Phase 7: 机器人强化学习与高并发训练
- [ ] 连续控制 MDP 规范、稠密奖励塑形艺术与防 Reward Hacking
- [ ] On-Policy 王者 PPO (+GAE) 与 Off-Policy 最大熵 SAC 从零实现
- [ ] 目标条件强化学习与事后经验回放 (HER)
- [ ] 基于 `MuJoCo Playground (MJX)` / `Isaac Lab` 的千级环境 GPU 向量化训练
- [ ] **实战**: GPU 并行强化学习训练机械臂灵巧推物/抓取策略

#### Phase 8: 足式/人形运动控制与 Sim-to-Real
- [ ] 四足步态相位与人形双足平衡 (LIPM / ZMP) 及全身控制 (WBC) 通识
- [ ] Sim-to-Real Reality Gap 四大误差源建模（电机延迟 Actuator Net、接触摩擦）
- [ ] 域随机化 (Domain Randomization) 与两阶段特权学习 (Teacher-Student / RMA)
- [ ] **实战**: 抗外力推搡与未知地形自适应的四足/双足鲁棒行走策略及 ONNX 安全导出

---

### 🧠 第三部分：具身大脑前沿——模仿学习、VLA 与世界模型 (Phase 9–12)

将现代生成式 AI 与多模态大模型注入机器人躯体，掌握当前具身智能最核心的工业研发范式。

#### Phase 9: 现代模仿学习与视觉运动策略
- [ ] 剖析单步行为克隆 (BC) 的复合误差与多峰分布平均化崩溃机理
- [ ] 从零实现 **ACT (Action Chunking with Transformers)** 与时序集成平滑
- [ ] 从零实现 **Diffusion Policy** 与 **Flow Matching Policy** 连续流生成策略
- [ ] 腕部+全局多视角视觉融合与动作空间选型（Delta EEF vs Joint Pos）
- [ ] **实战**: 基于 PushT 与双臂精细插拔任务的 ACT vs Flow Policy 对标实验

#### Phase 10: 具身大模型规划与 VLA 架构深度解析
- [ ] 高层具身规划 Agent（Code as Policies / VoxPoser 三维价值场）
- [ ] 离散动作 VLA（RT-2 / OpenVLA 256 桶分词与 FAST DCT 频域分词器）
- [ ] 双系统连续动作 VLA（**$\pi_0$ / $\pi_{0.5}$ / OpenVLA-OFT / SmolVLA / GR00T**：VLM + Flow-Matching Action Expert）
- [ ] 跨本体联合训练规范与云端 LoRA/OFT 微调及异步推理加速
- [ ] **实战**: 在自定义语言条件桌面操作数据集上微调开源 VLA 模型并实现异步闭环推理

#### Phase 11: 具身世界模型与空间导航前沿
- [ ] 隐空间世界模型（RSSM / DreamerV3 / TD-MPC2 在线规划）
- [ ] 动作条件视频世界模型与逆动力学模型 (IDM) 从无标签视频学动作
- [ ] 世界模型作为 VLA 的“安全推演过滤器”（Rollout Value Filtering）
- [ ] 开放词汇 3D 语义场景图与视觉语言导航 (VLN)
- [ ] **实战**: 基于隐空间/视觉世界模型前瞻评估的安全操作规划器

#### Phase 12: 软硬一体系统集成与毕业设计实战
- [ ] 工业级多传感器时间同步、关节速度/力矩安全看门狗与平滑急停机制
- [ ] 真机数据飞轮：DAgger 人在回路纠偏与 HIL-SERL 在线高效强化学习微调
- [ ] 对接 `LeRobot` 标准生态（支持纯仿真闭环或无缝驱动 SO-100 开源真机机械臂）
- [ ] **实战**: 端到端通用桌面具身智能体毕业设计（自然语言指令 → 多模态感知 → VLA/流策略 → 安全闭环执行）

---

## 🏆 10 大阶段实战项目矩阵

| 里程碑项目 | 对应阶段 | 核心技术栈 | 运行算力 | 状态 |
| :--- | :---: | :--- | :---: | :--- |
| **1. 动态机器人坐标变换树引擎** | Phase 1 | $SO(3)/SE(3)$, 四元数 SLERP, Python | Mac 本地 | ✅ 已就绪 |
| **2. 6-DoF 机械臂数值与约束 IK 求解器** | Phase 2 | URDF/MJCF, 雅可比伪逆, DLS, QP-IK | Mac 本地 | ✅ 已就绪 |
| **3. MuJoCo 桌面抓取环境与遥操作数采器** | Phase 3–4 | MuJoCo 3, Gymnasium, LeRobotDataset | Mac 本地 | 🚀 下一阶段 |
| **4. 开放词汇 RGB-D 6DoF 抓取位姿检测器** | Phase 5 | 点云反投影, DINOv2, 法向碰撞采样 | Mac 本地 | ⏳ 待开始 |
| **5. RRT* 避障与柔顺阻抗擦拭控制器** | Phase 6 | RRT*, Minimum-Jerk, 笛卡尔阻抗控制 | Mac 本地 | ⏳ 待开始 |
| **6. GPU 并行强化学习灵巧操作策略** | Phase 7 | PPO/SAC, GAE, MJX / VectorEnv | 本地 / 云端 GPU | ⏳ 待开始 |
| **7. 特权学习 (RMA) 四足鲁棒行走与部署** | Phase 8 | 域随机化, Teacher-Student, ONNX | 云端 GPU / 本地推理 | ⏳ 待开始 |
| **8. ACT 与 Flow Matching 双臂灵巧操作** | Phase 9 | CVAE+Transformer, Conditional Flow Matching | Mac MPS / 云端 GPU | ⏳ 待开始 |
| **9. 开源 VLA ($\pi_0$ / SmolVLA) 指令微调** | Phase 10 | VLM + Flow Expert, LoRA/OFT, 异步推理 | 云端 GPU | ⏳ 待开始 |
| **10. 端到端具身操作闭环系统 (Capstone)** | Phase 11–12 | 世界模型过滤 + VLA + 安全看门狗 + DAgger | 全栈闭环 | ⏳ 待开始 |

---

> _此路线图与 [LEARNING_PLAN.md](./LEARNING_PLAN.md) 保持同步，每完成一个阶段即可将节点样式更新为 `:::done`。_
