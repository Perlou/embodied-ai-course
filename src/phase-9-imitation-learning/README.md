# Phase 9: 现代模仿学习与视觉运动策略

> **目标**：彻底吃透并亲手复现引爆现代机器人灵巧操作革命的三代核心算法：ACT、Diffusion Policy 与 Flow Matching Policy  
> **预计时长**：3 周（第 15–17 周）  
> **前置条件**：Phase 1（$SE(3)$ 变换与 6D 连续旋转）、Phase 3–4（MuJoCo 环境与 `LeRobotDataset` 数据规范）、PyTorch 生成模型基础

---

## 🎯 学习目标

完成本阶段后，你将能够：

1. 从数学与几何直觉上解释传统单步行为克隆 (BC) 的两大死穴：**协变量偏移复合误差 $O(\epsilon T^2)$** 与 **多峰演示 MSE 平均撞墙**
2. 深刻理解 **动作分块 (Action Chunking)** 的四大动机，熟练对比 **Temporal Ensembling** 与 **Receding Horizon** 两种闭环执行范式
3. 从零完整实现 **ACT (Action Chunking with Transformers)**：理解为什么训练期需要 CVAE 编码动作风格隐变量 $z$，而推理期强制令 $z = \mathbf{0}$
4. 从零实现 **Diffusion Policy**：掌握观测/预测/执行三视野 ($T_o, T_p, T_a$)、1D 时序条件 U-Net + FiLM 调制与 DDIM 10 步加速采样
5. 从零实现 **Conditional Flow Matching Policy**：用三行核心公式构建最优传输直线向量场与 5–10 步欧拉积分实时控制器（直通 Phase 10 $\pi_0$ 动作专家底座）
6. 打磨决定真机成败的工程细节：双视角相机（全局 + 腕部）`Spatial Softmax` 特征提取、`GroupNorm` 替换 `BatchNorm`、增量动作参考系选择与归一化统计量版本绑定
7. 建立科学严谨的闭环评测流程：在多模态操作基准上横向对比四大算法，给出多种子成功率均值与二项置信区间

---

## 📚 核心概念

**👉 请先精读 [CONCEPT.md](./CONCEPT.md)**，内容包括：

- 模仿学习定位与软件工程心智映射（从监督学习到闭环多峰时序生成）
- 四大主流演示采集范式对比（ALOHA 同构主从臂 / UMI 手持夹爪 / VR 遥操作 / 仿真脚本）
- 单步行为克隆的两大死穴：复合误差 $O(\epsilon T^2)$ 与多峰 MSE 条件期望陷阱
- 动作分块 (Action Chunking) 的时序建模机理与开环代价权衡
- ACT 架构全拆解（CVAE 隐变量 $z$、L1 重建损失、时序指数加权集成 `Temporal Ensembling`）
- Diffusion Policy 架构全拆解（$T_o/T_p/T_a$ 三视野、DDPM 训练、DDIM 加速采样、1D U-Net + FiLM）
- Flow Matching Policy 原理与最小 PyTorch 实现（直线插值路径、恒定速度场回归、时间方向防坑约定）
- 视觉编码与多模态观测融合（ResNet + `Spatial Softmax`、Random Crop、`GroupNorm`）
- 动作空间选型（关节绝对位置 vs 基座系/末端系/块起点增量位姿）与归一化统计量管理
- 评测协议、主流仿真基准（PushT / ALOHA Sim / RoboMimic / LIBERO）与数据采集经验法则
- 12 条工业界高频踩坑指南

---

## 📁 文件列表

| 文件 | 描述 | 状态 |
| :--- | :--- | :---: |
| `CONCEPT.md` | 核心概念深度解析（ACT / Diffusion Policy / Flow Matching / 工程细节） | ✅ |
| `01-behavior-cloning-pitfalls.py` | 二维绕障仿真直观复现“复合误差漂移”与“多峰演示 MSE 求均值撞墙”两大灾难 | ⏳ |
| `02-action-chunking-ensembles.py` | 动作分块预测视野 $k$ 分析与时序指数加权平滑集成器 (`exp(-m * i)`) | ⏳ |
| `03-act-cvae-transformer.py` | 从零完整实现 ACT（训练期 CVAE 编码人类风格隐变量 $z$ + 推理期零先验确定性解码未来动作块） | ⏳ |
| `04-diffusion-policy-unet1d.py` | 从零实现 Diffusion Policy（1D 时序条件 U-Net + Cosine 噪声调度 + DDIM 10 步加速采样） | ⏳ |
| `05-flow-matching-policy.py` | 从零实现条件流匹配策略 (Conditional Flow Matching)：最优传输直线向量场训练与 5–10 步欧拉积分实时控制 | ⏳ |
| `06-visuomotor-film-encoder.py` | 双相机（全局 + 腕部）空间 Softmax 关键点提取与 FiLM 条件层融合本体状态 | ⏳ |
| `07-action-space-representations.py` | 关节绝对位置 vs 末端相对增量 (Delta EEF + 6D 旋转) 在不同任务上的泛化对标 | ⏳ |
| `08-pusht-aloha-eval-pipeline.py` | 标准 PushT / 双臂精细交接闭环评测、多模态轨迹可视化与成功率统计（里程碑实战项目 8） | ⏳ |

依赖的工具库与上游模块：[`src/utils/transforms.py`](../utils/transforms.py)、Phase 4 `LeRobotDataset` 数据读取接口

---

## 🚀 运行方式（规划脚本）

```bash
# 在仓库根目录执行（待对应实战脚本实现后运行）
python src/phase-9-imitation-learning/01-behavior-cloning-pitfalls.py
python src/phase-9-imitation-learning/02-action-chunking-ensembles.py
python src/phase-9-imitation-learning/03-act-cvae-transformer.py
python src/phase-9-imitation-learning/04-diffusion-policy-unet1d.py
python src/phase-9-imitation-learning/05-flow-matching-policy.py
python src/phase-9-imitation-learning/06-visuomotor-film-encoder.py
python src/phase-9-imitation-learning/07-action-space-representations.py
python src/phase-9-imitation-learning/08-pusht-aloha-eval-pipeline.py
```

所有轨迹对比图、损失曲线与评测录像将保存至 `outputs/phase-9/`。

---

## 📖 推荐资源

- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware (ALOHA / ACT)*, RSS 2023
- Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023
- Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023 & Liu et al., *Rectified Flow*, ICLR 2023
- Chi et al., *Universal Manipulation Interface (UMI): In-The-Wild Robot Teaching Without In-The-Wild Robots*, RSS 2024
- Mandlekar et al., *What Matters in Learning from Offline Human Demonstrations for Robot Manipulation (RoboMimic)*, CoRL 2021
- [Stanford CS224R: Deep Reinforcement Learning & Robot Learning](https://cs224r.stanford.edu/)（模仿学习与生成式策略专题）
- [HuggingFace LeRobot 官方代码库](https://github.com/huggingface/lerobot)（工业级 ACT / Diffusion Policy 标杆实现）

---

## ✅ 完成检查

- [ ] 能推导单步 BC 复合误差 $O(\epsilon T^2)$ 上界，并说清 DAgger 与动作分块各自如何缓解它
- [ ] 能画出对称绕障场景下 MSE 回归均值撞墙的几何示意，并列举至少 3 种多峰建模机制
- [ ] 能默写 ACT 的训练与推理数据流，解释为什么推理时令 $z=\mathbf{0}$ 且不能在强多峰分叉处滥用 Temporal Ensembling
- [ ] 能说清 Diffusion Policy 中 $T_o, T_p, T_a$ 三个视野的作用，以及为什么用 `GroupNorm` + EMA 权重替代 `BatchNorm`
- [ ] 能不查资料写出条件流匹配 (CFM) 的三行核心公式（线性插值、恒定速度场回归、欧拉积分），并警惕 $\tau=0/1$ 方向约定陷阱
- [ ] 能实现 `Spatial Softmax` 层并解释为什么它比 `GlobalAvgPool` 更适合桌面精细操作定位
- [ ] 能区分“基座系增量”、“末端工具系增量”与“相对块起点增量”在手眼配合与泛化性上的优劣
- [ ] 完成实战项目 8：在同一多模态操作基准上跑通 MLP-BC、ACT、Diffusion Policy 与 Flow Matching Policy 的公平对比评测
