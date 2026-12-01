# 📅 具身智能系统课程完整学习计划 (LEARNING PLAN)

> **定制对象**：具备深度学习基础（PyTorch / Transformer / Diffusion / LLM）的资深程序员向具身智能专家转型  
> **学习范式**：概念降维直觉 (`CONCEPT.md`) + 数学/物理仿真代码实证 + 里程碑项目闭环 + 顶会论文精读  
> **预计周期**：24 周（每周投入 10–15 小时，共 12 个阶段、86 个规划实战脚本）  
> **当前进度**：✅ 第 1–2 阶段课件与代码已全部就绪，🚀 下一阶段 `Phase 3: 物理仿真引擎核心`

---

## 📊 转型优势评估与终极目标

### 💡 资深程序员转型具身智能的降维优势
很多转行者误以为具身智能全是机械制图与偏微分方程。实际上，现代具身智能（尤其是通用操作与 VLA 方向）在工业界最大的瓶颈恰恰是**复杂异步分布式系统工程、数据闭环流水线、高并发仿真训练加速、多模态模型架构改造与端侧低延迟安全部署**——这些正是资深程序员的主场！

### 🎯 课程通关五大核心能力目标
1. **三维空间与本体直觉**：看到任意坐标系变换链、四元数、URDF/MJCF 模型、雅可比矩阵与阻抗控制方程，能在脑海中瞬间还原出物理运动与代码张量流。
2. **仿真与感知闭环能力**：熟练使用 MuJoCo 搭建高保真桌面操作环境，打通相机手眼标定、RGB-D 点云处理、开放词汇 3D 锚定与无碰撞运动规划。
3. **强化学习与 Sim-to-Real 掌控力**：掌握 PPO / SAC 在高并发环境下的奖励塑形，深入理解域随机化与两阶段特权学习 (RMA) 跨越虚实鸿沟的工程套路。
4. **现代模仿学习与 VLA 研发能力**：能从零手写 ACT、Diffusion Policy 与 Flow Matching Policy，深入吃透 $\pi_0$ / $\pi_{0.5}$ / OpenVLA 双系统架构并完成微调与异步部署。
5. **工业级全栈系统视野**：建立从遥操作数采、`LeRobotDataset` 数据飞轮、世界模型安全过滤到 DAgger / HIL-SERL 在线进化的端到端专家级视野。

---

## 🗺️ 24 周分阶段详细计划

---

### 第一部分：具身基石——空间数学、本体与仿真 (第 1–6 周)

### 阶段 1：3D 空间数学与刚体变换 (第 1–2 周)

> **目标**：彻底攻克三维刚体位姿表征，消除具身工程中最常见的坐标变换与旋转连续性隐患  
> **核心阅读**：[src/phase-1-spatial-math/CONCEPT.md](./src/phase-1-spatial-math/CONCEPT.md)

#### 第 1 周：三维坐标系、$SO(3)$ 与四元数
- [ ] **向量、坐标系与右手定则**
  - 运行并精读 `01-3d-vectors-frames.py`：三维点积/叉积几何直觉、多刚体局部参考系投影与可视化
- [ ] **特殊正交群 $SO(3)$ 与欧拉角陷阱**
  - 运行并精读 `02-rotations-so3.py`：正交矩阵约束验证、主动旋转 vs 被动坐标变换、万向节死锁 (Gimbal Lock) 秩退化实验
- [ ] **单位四元数与平滑姿态插值**
  - 运行并精读 `03-quaternions-slerp.py`：Hamilton 乘法、双倍覆盖性质、`wxyz` vs `xyzw` 防呆转换、SLERP 球面线性插值

#### 第 2 周：$SE(3)$ 齐次变换、李代数与动态坐标树
- [ ] **齐次变换矩阵与手眼坐标链**
  - 运行并精读 `04-homogeneous-se3.py`：$SE(3)$ 解析求逆、桌面相机检测水杯到机械臂基座抓取目标位姿的完整坐标链解算
- [ ] **李代数与神经网络 6D 连续旋转表征**
  - 运行并精读 `05-lie-algebra-6d-rot.py`：罗德里格斯公式 ($\exp/\log$ 映射)、PyTorch 实验对比回归欧拉角 vs 6D 连续旋转表征的梯度收敛性
- [ ] **实战项目 1：动态机器人坐标变换树**
  - 运行并扩展 `06-transform-tree.py`：实现支持任意两节点相对位姿查询的迷你版 ROS 2 `TF2` 引擎，完成全身多节点骨架三维渲染

---

### 阶段 2：机器人运动学与动力学基础 (第 3–4 周)

> **目标**：打通关节空间与笛卡尔任务空间的双向映射，理解机械臂为什么会奇异、如何做重力补偿  
> **核心阅读**：[src/phase-2-kinematics-dynamics/CONCEPT.md](./src/phase-2-kinematics-dynamics/CONCEPT.md)

#### 第 3 周：本体拓扑描述、正运动学与雅可比
- [ ] **机器人描述格式与正运动学 (FK)**
  - 创建 `01-urdf-mjcf-parser.py`：解析 URDF 与 MJCF 连杆—关节树拓扑结构
  - 创建 `02-forward-kinematics-dh.py`：标准/改进 DH 参数法实现 6-DoF 机械臂正运动学
  - 创建 `03-poe-screw-theory.py`：现代旋量理论与指数积公式 (Product of Exponentials, PoE) 实现
- [ ] **雅可比矩阵与奇异位形**
  - 创建 `04-jacobian-singularity.py`：空间/物体雅可比推导、速度可操作度椭球可视化与奇异点诊断

#### 第 4 周：逆运动学求解与拉格朗日动力学
- [ ] **数值与约束逆运动学 (IK)**
  - 创建 `05-numerical-ik-dls.py`：牛顿-拉夫逊法与阻尼最小二乘 (Damped Least Squares) 抗奇异求解
  - 创建 `06-constrained-qp-ik.py`：带关节角度/速度限位与避障约束的二次规划逆运动学 (QP-IK)
- [ ] **刚体动力学与重力补偿**
  - 创建 `07-lagrangian-dynamics.py`：二连杆机械臂拉格朗日方程 $M(q)\ddot{q} + C(q,\dot{q})\dot{q} + g(q) = \tau$ 仿真与零力拖动重力补偿
- [ ] **实战项目 2**：通用 6-DoF 工业机械臂（UR5e / Franka Panda）高精度实时 IK 求解器

---

### 阶段 3：物理仿真引擎核心 (第 5 周)

> **目标**：熟练掌控 MuJoCo 3 物理引擎，搭建标准化、可采集多视角视觉数据的桌面机械臂操作环境  
> **核心阅读**：[src/phase-3-physics-simulation/CONCEPT.md](./src/phase-3-physics-simulation/CONCEPT.md)

#### 第 5 周：MuJoCo 深潜与 Gymnasium 环境构建
- [ ] **MuJoCo 核心架构与建模**
  - 创建 `01-mujoco-hello-world.py`：`mjModel`（静态编译拓扑）与 `mjData`（动态状态快照）分离哲学与无状态步进回滚
  - 创建 `02-mjcf-robot-modeling.py`：从零编写带二指平行夹爪的桌面机械臂与目标物块 MJCF 场景
- [ ] **驱动、接触物理与视觉传感器**
  - 创建 `03-actuators-and-sensors.py`：位置/速度/力矩伺服电机配置与本体感觉 (`qpos`/`qvel`/接触力) 读取
  - 创建 `04-contact-and-friction.py`：`solref`/`solimp` 软接触参数、椭球摩擦锥与抓取防滑脱实验
  - 创建 `05-offscreen-rgbd-camera.py`：全局相机 + 腕部相机离屏渲染、非线性深度缓冲还原真实米制深度图
- [ ] **标准化交互与遥操作**
  - 创建 `06-gymnasium-pick-place-env.py`：封装符合 `Gymnasium` API 规范的 Pick-and-Place 操作环境
  - 创建 `07-keyboard-teleop-recorder.py`：笛卡尔增量键盘/鼠标遥操作器，采集专家成功演示轨迹

---

### 阶段 4：机器人软件工程与中间件 (第 6 周)

> **目标**：用资深软件工程师视角吃透机器人实时解耦通信架构与现代具身标准数据底座  
> **核心阅读**：[src/phase-4-robotics-middleware/CONCEPT.md](./src/phase-4-robotics-middleware/CONCEPT.md)

#### 第 6 周：ROS 2 架构精髓、零拷贝流与 LeRobot 生态
- [ ] **分布式通信模式与时间同步**
  - 创建 `01-pubsub-realtime-bus.py`：高频传感器 Pub/Sub 总线与环形队列 QoS (Best-Effort vs Reliable) 模拟
  - 创建 `02-rpc-and-action-server.py`：同步 Service 与支持进度反馈/抢占取消的异步 Action 状态机
  - 创建 `03-tf2-time-buffer.py`：带历史时间环形缓冲与 SLERP 位姿内插的多异步传感器坐标对齐器
- [ ] **高性能图像传输与具身数据集规范**
  - 创建 `04-shared-memory-camera.py`：基于 `multiprocessing.shared_memory` 的零拷贝多路相机帧分发
  - 创建 `05-lerobot-dataset-io.py`：深入 `HuggingFace LeRobotDataset` (Parquet 时序表 + MP4 关键帧同步读取)
  - 创建 `06-dual-rate-control-loop.py`：20Hz 慢速策略推理线程 + 500Hz 实时伺服线程无锁动作块队列衔接
- [ ] **实战项目 3**：端到端 MuJoCo 遥操作演示采集并导出标准 `LeRobotDataset` 数据包

---

### 第二部分：感知、控制与强化学习——身体控制与物理适应 (第 7–14 周)

### 阶段 5：具身三维感知与空间智能 (第 7–8 周)

> **目标**：赋予机器人从 2D RGB-D 图像理解三维几何、开放词汇语义与可抓取 6DoF 位姿的空间智能  
> **核心阅读**：[src/phase-5-embodied-perception/CONCEPT.md](./src/phase-5-embodied-perception/CONCEPT.md)

#### 第 7 周：相机几何、手眼标定与三维点云处理
- [ ] **2D 像素向 3D 物理空间映射**
  - 创建 `01-camera-intrinsics-projection.py`：针孔相机内参 $K$、畸变模型与像素射线反投影
  - 创建 `02-hand-eye-calibration.py`：手眼标定方程 $AX=XB$（眼在手上 Eye-in-Hand 与眼在手外 Eye-to-Hand 实操求解）
- [ ] **经典三维几何感知流水线**
  - 创建 `03-rgbd-to-pointcloud.py`：多视角点云融合、体素下采样与统计离群噪点剔除
  - 创建 `04-ransac-icp-registration.py`：RANSAC 桌面支撑面分割与 Point-to-Plane ICP 刚体配准

#### 第 8 周：开放词汇具身语义、6DoF 抓取与三维场表征
- [ ] **视觉基础模型赋能具身操作**
  - 创建 `05-dinov2-dense-affordance.py`：基于 DINOv2 稠密特征的零样本跨物体部件可供性（如“杯柄”、“刀柄”）定位
  - 创建 `06-open-vocab-grounding.py`：自然语言指令驱动的目标掩码分割与三维质心/包围盒锚定
  - 创建 `07-6dof-grasp-pose-sampling.py`：点云表面法向对偶采样 (Antipodal Grasping) 与夹爪碰撞几何打分
  - 创建 `08-3dgs-occupancy-representation.py`：三维高斯泼溅 (3DGS) 与占据栅格在场景重建与碰撞查询中的原理演示
- [ ] **实战项目 4**：输入任意文本指令（如“抓起桌上的红色马克杯”），输出无碰撞最优 6DoF 抓取位姿

---

### 阶段 6：运动规划与现代控制理论 (第 9–10 周)

> **目标**：让机械臂既能绕开复杂障碍平滑运动，又能在接触硬表面时像人类手臂一样柔顺可控  
> **核心阅读**：[src/phase-6-planning-control/CONCEPT.md](./src/phase-6-planning-control/CONCEPT.md)

#### 第 9 周：构型空间避障规划与时间平滑轨迹
- [ ] **无碰撞路径搜索与轨迹生成**
  - 创建 `01-cspace-collision-checking.py`：关节构型空间 (C-Space) 障碍物映射可视化与碰撞检测器
  - 创建 `02-rrt-star-motion-planner.py`：从零实现 RRT、双向快速扩展随机树 Bi-RRT 与渐近最优 RRT*
  - 创建 `03-minimum-jerk-trajectory.py`：五次多项式与最小加加速度 (Minimum-Jerk) 时间参数化平滑器

#### 第 10 周：反馈控制、柔顺阻抗控制与最优控制
- [ ] **从刚性跟踪到柔顺接触控制**
  - 创建 `04-pid-joint-controller.py`：关节 PID 频域/时域调参、抗积分饱和 (Anti-Windup) 与前馈动力学补偿
  - 创建 `05-operational-space-control.py`：操作空间动力学控制 (OSC) 与 7-DoF 机械臂零空间 (Null-Space) 避奇异控制
  - 创建 `06-impedance-compliant-control.py`：**笛卡尔阻抗控制**：虚拟三维弹簧—阻尼器实现白板柔顺恒力擦拭
- [ ] **现代最优控制入门**
  - 创建 `07-lqr-and-mpc-tracking.py`：离散 LQR 黎卡提方程求解与模型预测控制 (MPC) 滚动时域避障跟踪
- [ ] **实战项目 5**：融合 RRT* 全局避障与局部笛卡尔阻抗控制的精密孔轴装配/桌面擦拭控制器

---

### 阶段 7：机器人强化学习与高并发训练 (第 11–12 周)

> **目标**：掌握连续动作机器人强化学习核心算法、防作弊奖励塑形与 GPU 千级环境并行加速训练  
> **核心阅读**：[src/phase-7-robot-rl/CONCEPT.md](./src/phase-7-robot-rl/CONCEPT.md)

#### 第 11 周：连续动作 PPO / SAC 与奖励函数工程
- [ ] **机器人 RL 基石与奖励塑形**
  - 创建 `01-continuous-mdp-envs.py`：运行均值方差观测归一化 (`RunningMeanStd`) 与高斯重参数化/Tanh 动作限幅
  - 创建 `02-reward-shaping-engineering.py`：多阶段引导奖励、动作平滑惩罚 ($\|a_t - a_{t-1}\|^2$) 与典型 Reward Hacking 复现剖析
- [ ] **核心算法从零手写**
  - 创建 `03-ppo-continuous-from-scratch.py`：连续控制 PPO + 广义优势估计 (GAE) 纯 PyTorch 简洁单文件实现
  - 创建 `04-sac-maximum-entropy.py`：最大熵 Off-Policy SAC（自动温度系数调节 + 双 Critic）单文件实现

#### 第 12 周：稀疏奖励破局与 GPU 向量化并行训练
- [ ] **稀疏奖励与并行吞吐革命**
  - 创建 `05-goal-conditioned-her.py`：目标条件策略与事后经验回放 (Hindsight Experience Replay, HER)
  - 创建 `06-vectorized-parallel-envs.py`：异步多进程与 GPU 张量化环境吞吐基准测试
  - 创建 `07-mjx-playground-quickstart.py`：基于 `MuJoCo Playground (MJX)` 在几分钟内并行训练机械臂/灵巧手策略
  - 创建 `08-curriculum-learning-scheduler.py`：基于成功率的自动目标范围扩张课程学习调度器
- [ ] **实战项目 6**：使用并行 PPO 或 SAC + HER 训练机械臂完成随机位置物体的推挪与抓取

---

### 阶段 8：足式/人形运动控制与 Sim-to-Real (第 13–14 周)

> **目标**：建立四足与双足人形全身运动控制通识，掌握工业界让仿真策略零样本落地真机的核心机密  
> **核心阅读**：[src/phase-8-locomotion-sim2real/CONCEPT.md](./src/phase-8-locomotion-sim2real/CONCEPT.md)

#### 第 13 周：足式步态、双足平衡与全身控制通识
- [ ] **从经典运动控制到学习型步态**
  - 创建 `01-quadruped-kinematics-gait.py`：四足机器人单腿逆运动学、Trot/Walk 相位时钟与摆动腿贝塞尔足端轨迹
  - 创建 `02-humanoid-balance-zmp.py`：线性倒立摆模型 (LIPM)、零力矩点 (ZMP) 稳定判据与踝/髋平衡策略直觉
  - 创建 `06-whole-body-control-basics.py`：移动操作与人形全身控制 (WBC) 上下肢分层解耦与协同思想演示

#### 第 14 周：跨越 Sim-to-Real 鸿沟与工业部署
- [ ] **消除虚实鸿沟三大武器**
  - 创建 `03-domain-randomization.py`：摩擦、负载质心偏移、关节阻尼与外部随机推力扰动封装器
  - 创建 `04-actuator-net-delay.py`：采集电机指令—真实力矩响应数据训练 Actuator Net 拟合伺服非线性与通信延迟
  - 创建 `05-teacher-student-rma.py`：**快速电机适应 (RMA)** 两阶段训练：特权编码器蒸馏至本体历史时序卷积自适应模块
  - 创建 `07-onnx-export-safety-guard.py`：PyTorch 策略转 ONNX 毫秒级确定性推理、二阶巴特沃斯低通滤波与安全保护状态机
- [ ] **实战项目 7**：训练具备未知冰面摩擦与背包负重在线自适应能力的鲁棒四足行走策略

---

### 第三部分：具身大脑前沿——模仿学习、VLA 与世界模型 (第 15–24 周)

### 阶段 9：现代模仿学习与视觉运动策略 (第 15–17 周)

> **目标**：彻底吃透并亲手复现引爆现代机器人灵巧操作革命的三代核心算法：ACT、Diffusion Policy 与 Flow Matching Policy  
> **核心阅读**：[src/phase-9-imitation-learning/CONCEPT.md](./src/phase-9-imitation-learning/CONCEPT.md)

#### 第 15 周：行为克隆死穴与 ACT 架构全拆解
- [ ] **为什么传统行为克隆 (BC) 在机器人上必败？**
  - 创建 `01-behavior-cloning-pitfalls.py`：二维绕障仿真直观复现“复合误差漂移”与“多峰演示 MSE 求均值撞墙”两大灾难
- [ ] **ALOHA 核心引擎：ACT (Action Chunking with Transformers)**
  - 创建 `02-action-chunking-ensembles.py`：动作分块预测视野 $k$ 分析与时序指数加权平滑集成器 (`exp(-m * i)`)
  - 创建 `03-act-cvae-transformer.py`：从零完整实现 ACT（训练期 CVAE 编码人类风格隐变量 $z$ + 推理期零先验确定性解码未来动作块）

#### 第 16 周：Diffusion Policy 与 Flow Matching Policy
- [ ] **生成式多模态连续动作策略**
  - 创建 `04-diffusion-policy-unet1d.py`：从零实现 Diffusion Policy（1D 时序条件 U-Net + Cosine 噪声调度 + DDIM 10 步加速采样）
  - 创建 `05-flow-matching-policy.py`：**从零实现条件流匹配策略 (Conditional Flow Matching)**：最优传输直线向量场训练与 5–10 步欧拉积分实时控制（直通 $\pi_0$ 动作专家底座！）

#### 第 17 周：视觉—本体融合与工程细节打磨
- [ ] **决定模仿学习成败的魔鬼工程细节**
  - 创建 `06-visuomotor-film-encoder.py`：双相机（全局 + 腕部）空间 Softmax 关键点提取与 FiLM 条件层融合本体状态
  - 创建 `07-action-space-representations.py`：关节绝对位置 vs 末端相对增量 (Delta EEF + 6D 旋转) 在不同任务上的泛化对标
  - 创建 `08-pusht-aloha-eval-pipeline.py`：标准 PushT / 双臂精细交接闭环评测、多模态轨迹可视化与成功率统计
- [ ] **实战项目 8**：在同一多模态灵巧操作基准上横向对比 MLP-BC、ACT、Diffusion Policy 与 Flow Matching Policy

---

### 阶段 10：具身大模型规划与 VLA 架构深度解析 (第 18–20 周)

> **目标**：从高层语言规划深入到 $\pi_0$ / $\pi_{0.5}$ / OpenVLA / SmolVLA 双系统端到端 VLA 大模型的底层源码级理解与微调实战  
> **核心阅读**：[src/phase-10-vla-models/CONCEPT.md](./src/phase-10-vla-models/CONCEPT.md)

#### 第 18 周：高层具身规划与第一代离散动作 VLA
- [ ] **LLM/VLM 零样本高层规划范式**
  - 创建 `01-code-as-policies-agent.py`：基于视觉语言模型生成结构化机器人控制代码并安全沙箱执行
  - 创建 `02-voxposer-3d-value-map.py`：语言合成三维吸引场与排斥场，免训练引导机械臂绕障操作
- [ ] **离散 Token 自回归 VLA 剖析**
  - 创建 `03-discrete-action-tokenizer.py`：实现 RT-2 / OpenVLA 256 分位数动作分箱器与 **FAST (DCT 频域压缩)** 高效动作分词器，对比压缩率与重构误差
  - 创建 `04-vla-autoregressive-head.py`：剖析 VLM 词表尾部动作 Token 替换映射、自回归逐维解码的延迟瓶颈

#### 第 19 周：双系统连续动作 VLA ($\pi_0$ 范式) 核心实现
- [ ] **现代主流 VLA 架构：System 2 VLM + System 1 Flow Action Expert**
  - 创建 `05-pi0-dual-system-expert.py`：**从零搭建迷你版 $\pi_0$ 双系统架构**——预训练视觉语言主干 + Blockwise 分块注意力掩码（图像文本双向、本体与加噪动作块关注前缀 KV-Cache）+ Flow-Matching 动作专家联合训练与高效去噪推理
  - 创建 `06-cross-embodiment-padding.py`：跨本体数据混合规范（7-DoF 单臂、14-DoF 双臂与灵巧手的统一状态/动作向量掩码对齐及本体统计归一化）

#### 第 20 周：开源 VLA 微调配方与异步低延迟推理
- [ ] **云端微调与端侧丝滑部署**
  - 创建 `07-vla-lora-oft-finetune.py`：基于 HuggingFace `LeRobot` / `PEFT` 使用 LoRA / OFT 微调开源轻量 VLA (`SmolVLA` / `OpenVLA-OFT`)
  - 创建 `08-async-vla-inference-server.py`：客户端—服务端异步动作块流式推理（Real-Time Chunking 思想），消除 100ms+ 大模型推理卡顿
- [ ] **实战项目 9**：在多指令桌面整理任务上微调开源 VLA 模型，测试未见语言指令组合与干扰物泛化能力

---

### 阶段 11：具身世界模型与空间导航前沿 (第 21–22 周)

> **目标**：突破纯反应式策略局限，掌握具身世界模型的物理前瞻推演、无标签视频学习与长程空间导航  
> **核心阅读**：[src/phase-11-world-models-navigation/CONCEPT.md](./src/phase-11-world-models-navigation/CONCEPT.md)

#### 第 21 周：隐空间世界模型与视频—动作世界模型
- [ ] **在大脑中推演物理未来**
  - 创建 `01-latent-dynamics-rssm.py`：实现 Dreamer 风格循环状态空间模型 (RSSM)，在紧凑隐空间做多步轨迹想象
  - 创建 `02-tdmpc2-latent-planning.py`：结合隐空间动力学与 MPPI 交叉熵采样的在线模型预测规划 (TD-MPC2 思想)
  - 创建 `03-action-conditioned-video-pred.py`：动作条件未来视觉特征/图像帧预测网络
  - 创建 `04-inverse-dynamics-model-idm.py`：逆动力学模型 (IDM)：利用少量带标机器人数据训练 IDM，给海量无标签人类操作视频自动打伪动作标签
  - 创建 `05-world-model-rollout-filter.py`：VLA 采样多组候选动作块 → 世界模型并行前瞻推演 → 价值/碰撞打分择优执行

#### 第 22 周：三维语义地图与具身视觉语言导航 (VLN)
- [ ] **跨房间移动与空间记忆**
  - 创建 `06-semantic-scene-graph-nav.py`：构建分层三维开放词汇语义场景图（房间 → 家具 → 物体）支持长时空间记忆查询
  - 创建 `07-vln-waypoint-planner.py`：视觉语言导航 (VLN) 高层语义路点预测与局部动态避障跟踪

---

### 阶段 12：软硬一体系统集成与毕业设计实战 (第 23–24 周)

> **目标**：打通工业级安全防线、真机后训练数据飞轮，完成可展示、可复现的专家级毕业设计闭环  
> **核心阅读**：[src/phase-12-capstone-deployment/CONCEPT.md](./src/phase-12-capstone-deployment/CONCEPT.md)

#### 第 23 周：工业安全防线与真机在线进化飞轮
- [ ] **从 Demo 90% 成功率迈向工业 99.9% 可靠性**
  - 创建 `01-sensor-timestamp-sync.py`：多相机与高频关节编码器的时间戳软同步、时钟漂移补偿与丢帧监控面板
  - 创建 `02-safety-watchdog-limiter.py`：关节位置/速度/加加速度限幅器、异常接触力矩急停与奇异区阻尼保护层
  - 创建 `03-dagger-human-in-the-loop.py`：人在回路纠偏数据飞轮 (HG-DAgger)：人工随时接管修正策略失误并高权重回流重训
  - 创建 `04-hil-serl-online-finetune.py`：演示数据先验 + 在线人工干预边界的极速样本高效强化学习微调流程

#### 第 24 周：硬件抽象对接与毕业设计封箱
- [ ] **评测基准与端到端闭环交付**
  - 创建 `05-policy-benchmark-harness.py`：多维度评测套件（分布内成功率、未见物体/背景/光照 OOD 泛化率、控制平滑度指标）
  - 创建 `06-lerobot-so100-bridge.py`：统一硬件抽象层 (`RobotHAL`)——一行配置无缝切换 MuJoCo 仿真机械臂与 `SO-100/SO-101` 真实串口舵机臂
  - 创建 `07-capstone-end2end-pipeline.py`：**毕业设计总成**：自然语言多步指令 → 开放词汇感知/VLM 子任务分解 → 双系统 VLA / Flow Policy 生成动作块 → 世界模型安全校验 → 阻抗/安全伺服闭环执行

---

## 📚 配套学习资源精选

### 必读圣经教材与神级公开课
- [ ] **《Modern Robotics: Mechanics, Planning, and Control》** (Kevin Lynch & Frank Park) — 现代旋量法机器人学最清晰的教材（配套免费视频与 `ModernRobotics` Python 库，对应 Phase 1–2 & 6）
- [ ] **MIT 6.4210: Robotic Manipulation** (Russ Tedrake, 在线互动讲义 `manipulation.csail.mit.edu`) — 具身操作领域含金量最高的课程，涵盖几何感知、手眼标定、运动规划与接触控制（对应 Phase 3, 5, 6）
- [ ] **Stanford CS224R: Deep Reinforcement Learning & Robot Learning** (Chelsea Finn) — 深度聚焦离线 RL、模仿学习、目标条件学习与机器人大模型（对应 Phase 7, 9, 10）
- [ ] **HuggingFace LeRobot 官方教程与代码库** (`github.com/huggingface/lerobot`) — 最适合工程师上手现代模仿学习与轻量 VLA 的工业级开源代码库

### 分阶段核心必读论文清单

| 阶段 | 必读里程碑论文 | 核心贡献点 | 必读星级 |
| :---: | :--- | :--- | :---: |
| **Phase 1** | *On the Continuity of Rotation Representations in Neural Networks* (CVPR 2019) | 提出 6D 连续旋转表征，解决姿态回归不连续问题 | ⭐⭐⭐⭐ |
| **Phase 5** | *FoundationPose* (CVPR 2024) / *AnyGrasp* (TRO 2023) | 零样本新物体 6DoF 姿态估计与高成功率几何抓取生成 | ⭐⭐⭐⭐ |
| **Phase 8** | *RMA: Rapid Motor Adaptation for Legged Robots* (RSS 2021) | 奠定 Teacher-Student 两阶段特权学习 Sim-to-Real 工业范式 | ⭐⭐⭐⭐⭐ |
| **Phase 8** | *Learning Agile Humanoid Locomotion / Expressive Whole-Body Control* | 人形机器人大规模并行 RL 与全身运动控制 | ⭐⭐⭐⭐ |
| **Phase 9** | *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ALOHA / ACT)* (RSS 2023) | 提出 ACT (CVAE + Action Chunking + 时序集成)，引爆低成本灵巧模仿 | ⭐⭐⭐⭐⭐ |
| **Phase 9** | *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* (RSS 2023) | 将视觉运动控制建模为条件去噪扩散过程，解决复杂多峰动作分布 | ⭐⭐⭐⭐⭐ |
| **Phase 10** | *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control* (CoRL 2023) | 开创 VLA 概念，证明互联网多模态知识可迁移为物理控制常识 | ⭐⭐⭐⭐⭐ |
| **Phase 10** | *OpenVLA* (CoRL 2024) & *OpenVLA-OFT* (2025) | 7B 开源 VLA 基线，以及正交微调+连续动作块带来的吞吐与精度飞跃 | ⭐⭐⭐⭐⭐ |
| **Phase 10** | *$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control* & *$\pi_{0.5}$* (Physical Intelligence) | 确立 **VLM + Flow-Matching Action Expert** 双系统跨本体通用策略与异构协同训练长程泛化标杆 | ⭐⭐⭐⭐⭐ |
| **Phase 10** | *FAST: Efficient Action Tokenization for Vision-Language-Action Models* (2025) | 基于 DCT 频域变换解决高频灵巧动作自回归分词冗余问题 | ⭐⭐⭐⭐ |
| **Phase 11** | *DreamerV3* (Nature 2025) / *TD-MPC2* (ICLR 2024) | 通用隐空间世界模型想象训练与在线潜空间模型预测控制 | ⭐⭐⭐⭐ |
| **Phase 12** | *HIL-SERL: Precise and Dexterous Robotic Manipulation via Human-in-the-Loop RL* (2024) | 结合少量演示与人在回路干预，在真机上 1–2 小时实现近 100% 精密装配成功率 | ⭐⭐⭐⭐⭐ |

---

## 💼 资深程序员转型具身智能职业发展指南

### 1. 你的核心差异化定位：做“懂物理控制直觉的系统级具身算法工程师”
纯算法科班出身的候选人往往擅长调网络结构，但在**多传感器硬/软时间同步、高吞吐训练数据引擎、仿真资产自动化生成管线、双环异步推理无抖动衔接、端侧 TensorRT/ONNX 量化加速与真机安全状态机**上存在明显短板。把“扎实算法复现能力 + 资深系统架构功底”结合起来，你在面试中具备极强的稀缺性。

### 2. 高含金量 GitHub 作品集四件套建议
1. **`embodied-ai-course`**（系统化学习仓库 + 12 篇深度原创笔记与手撕算法实现，证明自驱力与全栈视野）
2. **MuJoCo 双臂灵巧操作模仿学习对比基准**（复现 ACT vs Diffusion Policy vs Flow Matching Policy，包含多模态分析、推理耗时对比与消融实验报告）
3. **开源 VLA 微调与异步低延迟推理引擎**（基于 `SmolVLA` / `OpenVLA` / `openpi` 完成自定义多语言指令微调，并实现异步 Real-Time Chunking 推理服务）
4. **（加分王炸）SO-100 低成本桌面真机闭环视频 Demo**（投入约 ¥1000–¥1500 组装一套 `LeRobot SO-100` 主从双臂，录制一段真机听懂自然语言分拣/整理桌面物品的一镜到底视频放进 README，面试转化率翻倍！）

### 3. 简历核心技术关键词参考
- **机器人与仿真基座**：`SO(3)/SE(3)` 空间变换、正逆运动学 (PoE / DLS / QP-IK)、笛卡尔阻抗控制、`MuJoCo / MJX`、`Isaac Lab`、`ROS 2 (DDS / TF2)`
- **三维感知**：手眼标定 (`Eye-in-Hand/Eye-to-Hand`)、RGB-D 点云配准、开放词汇 3D Grounding (`DINOv2 / Grounded-SAM 2`)、6DoF 抓取姿态生成
- **具身智能核心算法**：`ACT`、`Diffusion Policy`、`Conditional Flow Matching`、并行 `PPO / SAC`、`Sim-to-Real` 域随机化与特权学习 (`RMA`)
- **具身基础模型与系统**：`VLA` 双系统架构 ($\pi_0$ / `OpenVLA-OFT` / `SmolVLA`)、`LeRobotDataset` 数据飞轮、`DAgger / HIL-SERL` 真机后训练、双速率异步实时推理加速

### 4. 目标岗位方向
- **具身智能 / VLA 大模型算法工程师**（机器人独角兽、大厂具身实验室、自动驾驶转型具身团队）
- **机器人学习工程师 (Robot Manipulation / Imitation Learning / RL Engineer)**
- **具身数据闭环与仿真基础设施架构师 (Embodied Data & Simulation Infra Engineer)**（资深软件工程师高薪平迁切入口！）
- **具身系统集成与端侧推理部署专家**

---

## 📊 周度进度追踪总表

| 周次 | 阶段 | 主题 | 概念文档 | 代码完成数 | 里程碑实战项目 | 状态 |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- |
| **1–2** | Phase 1 | 3D 空间数学与刚体变换 | ✅ | 6/6 | 动态机器人坐标变换树引擎 | ✅ 已完成 |
| **3–4** | Phase 2 | 机器人运动学与动力学基础 | ✅ | 7/7 | 6-DoF 机械臂数值与约束 IK 求解器 | ✅ 已完成 |
| **5** | Phase 3 | 物理仿真引擎核心 | ✅ | 0/7 | MuJoCo 桌面抓取环境构建 | 🚀 下一阶段 |
| **6** | Phase 4 | 机器人软件工程与中间件 | ✅ | 0/6 | 遥操作数采与 LeRobotDataset 管线 | ⏳ 待开始 |
| **7–8** | Phase 5 | 具身三维感知与空间智能 | ✅ | 0/8 | 开放词汇 RGB-D 6DoF 抓取检测器 | ⏳ 待开始 |
| **9–10** | Phase 6 | 运动规划与现代控制理论 | ✅ | 0/7 | RRT* 避障与柔顺阻抗擦拭控制器 | ⏳ 待开始 |
| **11–12** | Phase 7 | 机器人强化学习与高并发训练 | ✅ | 0/8 | GPU 并行强化学习灵巧操作策略 | ⏳ 待开始 |
| **13–14** | Phase 8 | 足式/人形运动控制与 Sim-to-Real | ✅ | 0/7 | 特权学习 (RMA) 四足鲁棒行走与部署 | ⏳ 待开始 |
| **15–17** | Phase 9 | 现代模仿学习与视觉运动策略 | ✅ | 0/8 | ACT 与 Flow Matching 双臂灵巧操作 | ⏳ 待开始 |
| **18–20** | Phase 10 | 具身大模型规划与 VLA 架构 | ✅ | 0/8 | 开源 VLA 指令微调与异步实时推理 | ⏳ 待开始 |
| **21–22** | Phase 11 | 具身世界模型与空间导航前沿 | ✅ | 0/7 | 世界模型前瞻安全过滤规划器 | ⏳ 待开始 |
| **23–24** | Phase 12 | 软硬一体系统集成与毕业设计 | ✅ | 0/7 | 端到端通用桌面具身智能体 (Capstone) | ⏳ 待开始 |
