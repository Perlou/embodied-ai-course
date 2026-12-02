# Phase 7: 机器人强化学习与高并发训练

> **目标**：掌握连续动作机器人强化学习核心算法、防作弊奖励塑形与 GPU 千级环境并行加速训练  
> **预计时长**：2 周（第 11–12 周）  
> **前置条件**：Phase 3 MuJoCo 物理仿真基础、Phase 6 关节 PD 反馈控制直觉、PyTorch 深度学习基础

---

## 🎯 学习目标

完成本阶段后，你将能够：

1. 构建符合工业规范的连续控制机器人强化学习环境（在线 `RunningMeanStd` 观测归一化、Tanh 压缩高斯雅可比修正、相对默认姿态位置偏移 + 底层高频 PD 控制架构）
2. 独立设计多阶段指数核引导奖励与物理平滑正则项，识别并根治“开局自杀”、“穿模弹射”、“高频抖动”等典型 Reward Hacking 陷阱
3. 从零用纯 PyTorch 单文件手写连续动作 **PPO + GAE**（含非对称 Actor-Critic 与自适应 KL 学习率）与 **SAC**（含双 Q 防过估计与自动温度系数对偶调节）
4. 根据物理采样成本与硬件约束，在 PPO 与 SAC / RLPD 之间做出清晰的工程技术选型
5. 运用目标条件策略 + **事后经验回放 (HER)** 与自动课程学习攻克三维空间稀疏奖励操作难题
6. 理解 GPU 原生张量化物理引擎（`MuJoCo Playground / MJX`、`Isaac Lab`）消灭 PCIe 瓶颈的系统原理，在单卡上体验数千机器人并行几分钟收敛的吞吐飞跃

---

## 📚 核心概念

**👉 请先精读 [CONCEPT.md](./CONCEPT.md)**，内容包括：

- 程序员心智映射（LLM 离散 Token RLHF vs 机器人连续物理闭环 RL）
- 连续控制 MDP 工程规范：`RunningMeanStd` 在线归一化、Tanh-Squashed Gaussian 与 $q_{\text{des}} = q_0 + \sigma_a a_t$ 动作空间物理原理
- 机器人奖励函数解剖学、存活奖励自杀漏洞推导与奇葩 Reward Hacking 案例馆
- On-Policy 工业主力：广义优势估计 (GAE)、PPO-Clip 与非对称 Actor-Critic
- Off-Policy 样本效率王者：最大熵 SAC、Clipped Double-Q、自动温度调节与 PPO vs SAC 黄金选型矩阵
- 稀疏奖励破局：事后经验回放 (HER `future` 采样策略) 与成功率驱动自动课程学习
- GPU 向量化仿真吞吐革命：`Gymnasium VectorEnv` 多进程瓶颈 vs `MJX / Isaac Lab` 全显存流水线
- 10 条工业界高频踩坑指南（`terminated` vs `truncated` 自举错误、统计量冻结等）

---

## 📁 文件列表

| 文件 | 描述 | 状态 |
| :--- | :--- | :---: |
| `CONCEPT.md` | 核心概念深度解析 | ✅ |
| `01-continuous-mdp-envs.py` | 运行均值方差观测归一化 (`RunningMeanStd`) 与高斯重参数化/Tanh 动作限幅 | ✅ |
| `02-reward-shaping-engineering.py` | 多阶段引导奖励、动作平滑惩罚 ($\|a_t - a_{t-1}\|^2$) 与典型 Reward Hacking 复现剖析 | ✅ |
| `03-ppo-continuous-from-scratch.py` | 连续控制 PPO + 广义优势估计 (GAE) 纯 PyTorch 简洁单文件实现 | ✅ |
| `04-sac-maximum-entropy.py` | 最大熵 Off-Policy SAC（自动温度系数调节 + 双 Critic）单文件实现 | ✅ |
| `05-goal-conditioned-her.py` | 目标条件策略与事后经验回放 (Hindsight Experience Replay, HER) | ✅ |
| `06-vectorized-parallel-envs.py` | 异步多进程与 GPU 张量化环境吞吐基准测试 | ✅ |
| `07-mjx-playground-quickstart.py` | 基于 `MuJoCo Playground (MJX)` 在几分钟内并行训练机械臂/灵巧手策略 | ✅ |
| `08-curriculum-learning-scheduler.py` | 基于成功率的自动目标范围扩张课程学习调度器 | ✅ |

**里程碑实战项目 6**：使用并行 PPO 或 SAC + HER 训练机械臂完成随机位置物体的推挪与抓取。

---

## 🚀 运行方式

```bash
# 在仓库根目录执行（待脚本实现后运行）
python src/phase-7-robot-rl/01-continuous-mdp-envs.py
python src/phase-7-robot-rl/02-reward-shaping-engineering.py
python src/phase-7-robot-rl/03-ppo-continuous-from-scratch.py
python src/phase-7-robot-rl/04-sac-maximum-entropy.py
python src/phase-7-robot-rl/05-goal-conditioned-her.py
python src/phase-7-robot-rl/06-vectorized-parallel-envs.py
python src/phase-7-robot-rl/07-mjx-playground-quickstart.py
python src/phase-7-robot-rl/08-curriculum-learning-scheduler.py
```

所有训练曲线、策略轨迹动画与吞吐基准图保存至 `outputs/phase-7/`。

---

## 📖 推荐资源

- Stanford CS224R: *Deep Reinforcement Learning* (Chelsea Finn) —— 目标条件 RL、离线/在线 RL 讲义
- [CleanRL 官方仓库](https://github.com/vwxyzjn/cleanrl) —— 精读 `ppo_continuous_action.py` 与 `sac_continuous_action.py` 单文件工业参考实现
- [MuJoCo Playground 官方文档与教程](https://playground.mujoco.org/) —— 体验 JAX `MJX` 分钟级训练机械臂、灵巧手与四足机器人
- Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, ICLR 2016
- Andrychowicz et al., *Hindsight Experience Replay*, NeurIPS 2017

---

## ✅ 完成检查

- [ ] 能从梯度尺度与非平稳分布两个角度解释为什么缺失 `RunningMeanStd` 会训崩 PPO
- [ ] 能默写 Tanh-Squashed Gaussian 的对数概率雅可比修正项，并解释为什么动作通常输出相对默认姿态偏移 $q_{\text{des}} = q_0 + \sigma_a a_t$
- [ ] 能清晰阐述为什么必须区分 `terminated` 与 `truncated`，并在 GAE 代码中正确处理超时价值自举
- [ ] 能独立默写 GAE 反向递推、PPO-Clip 目标函数以及 SAC 双 Critic + 自动温度 $\alpha$ 更新逻辑
- [ ] 能说清什么场景该选高并发 PPO、什么场景必须选 Off-Policy SAC / RLPD
- [ ] 能用 `future` 策略实现 HER 事后目标重标记，并规避“未触碰物块误判成功”陷阱
- [ ] 能画出 CPU 多进程仿真与 `MJX / Isaac Lab` 全显存流水线的架构差异图
- [ ] 完成机械臂随机目标推挪与抓取里程碑实战项目
