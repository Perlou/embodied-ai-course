# Phase 11: 具身世界模型与空间导航前沿

> **目标**：突破纯反应式策略局限，掌握具身世界模型的物理前瞻推演、无标签人类视频动作挖掘，以及跨房间三维语义场景图导航规划  
> **预计时长**：2 周（第 21–22 周）  
> **前置条件**：Phase 5（三维点云与开放词汇感知）、Phase 7（强化学习价值估计）、Phase 10（双系统流匹配 VLA）

---

## 🎯 学习目标

完成本阶段后，你将能够：

1. 从概率建模本质阐明反应式策略 $p(a \mid o, l)$ 与正向物理世界模型 $p(o', r, c \mid o, a)$ 的互补关系及四大工程落地形态
2. 从零实现 **DreamerV3 风格循环状态空间模型 (RSSM)**：掌握确定性循环路径 $h_t$、离散分类随机隐状态 $z_t$、直通梯度估计器 (STE) 与非对称 KL 平衡损失
3. 实现 **TD-MPC2 思想的无解码器隐空间在线规划器**：用 MPPI（模型预测路径积分）在隐空间每步并行推演数百条轨迹并滚动择优执行
4. 构建动作条件未来视觉/DINOv2 特征预测模型，并用反事实动作干预实验诊断视频世界模型的“因果混淆”病灶
5. 实现 **逆动力学模型 (IDM)** 与理解 **潜在动作预训练 (LAPA)**，掌握从无动作标签人类操作视频中自动提取伪动作先验的数据引擎原理
6. 打通 **VLA + World Model 测试时算力扩展闭环**：对 VLA 并行采样的多模态候选动作块做前瞻碰撞否决与不确定性打分
7. 构建 **开放词汇分层 3D 语义场景图**（楼层 $\to$ 房间 $\to$ 家具 $\to$ 物体），结合 VLM 语义前沿探索实现跨房间视觉语言导航 (VLN)

---

## 📚 核心概念

**👉 请先精读 [CONCEPT.md](./CONCEPT.md)**，内容包括：

- 程序员心智映射（沙盒事务回滚 / MCTS 搜索 / 图数据库索引 ↔ 世界模型想象推演与三维场景图）
- 纯反应式 VLA 的三大天花板与世界模型的正向因果互补性
- 流派一：紧凑隐空间世界模型（DreamerV3 离散 RSSM 防坍缩设计、TD-MPC2 无解码器自监督与在线 MPPI 规划）
- 流派二：动作条件视频与特征世界模型（UniSim / Cosmos 神经交互仿真器与 DINO-WM 高速特征规划）
- 流派三：逆动力学模型 (IDM) 与潜在动作模型 (LAPA / Genie) 挖掘千万小时无标签人类视频及防信息泄漏准则
- World Model + VLA 协同闭环：多候选并行采样、前瞻碰撞硬约束否决与集成模型不确定性惩罚
- 具身长时空间记忆：分层 3D 开放词汇语义场景图构建、动态物体射线清理与 VLM 引导前沿探索 (Frontier Exploration)
- 9 条工业界高频踩坑指南（复合幻觉误差、动作忽略症、模型漏洞钻空子、幽灵过期物体等）

---

## 📁 文件列表

| 文件 | 描述 | 状态 |
| :--- | :--- | :---: |
| `CONCEPT.md` | 核心概念深度解析（三大世界模型流派、VLA 前瞻过滤与分层 3D 语义场景图导航） | ✅ |
| `01-latent-dynamics-rssm.py` | 实现 Dreamer 风格循环状态空间模型 (RSSM)，在紧凑隐空间做多步轨迹想象 | ⏳ |
| `02-tdmpc2-latent-planning.py` | 结合隐空间动力学与 MPPI 交叉熵采样的在线模型预测规划 (TD-MPC2 思想) | ⏳ |
| `03-action-conditioned-video-pred.py` | 动作条件未来视觉特征/图像帧预测网络 | ⏳ |
| `04-inverse-dynamics-model-idm.py` | 逆动力学模型 (IDM)：利用少量带标机器人数据训练 IDM，给海量无标签人类操作视频自动打伪动作标签 | ⏳ |
| `05-world-model-rollout-filter.py` | VLA 采样多组候选动作块 → 世界模型并行前瞻推演 → 价值/碰撞打分择优执行（里程碑实战项目） | ⏳ |
| `06-semantic-scene-graph-nav.py` | 构建分层三维开放词汇语义场景图（房间 → 家具 → 物体）支持长时空间记忆查询 | ⏳ |
| `07-vln-waypoint-planner.py` | 视觉语言导航 (VLN) 高层语义路点预测与局部动态避障跟踪 | ⏳ |

---

## 🚀 运行方式（规划脚本）

```bash
# 在仓库根目录执行（待对应实战脚本实现后运行）
python src/phase-11-world-models-navigation/01-latent-dynamics-rssm.py
python src/phase-11-world-models-navigation/02-tdmpc2-latent-planning.py
python src/phase-11-world-models-navigation/03-action-conditioned-video-pred.py
python src/phase-11-world-models-navigation/04-inverse-dynamics-model-idm.py
python src/phase-11-world-models-navigation/05-world-model-rollout-filter.py
python src/phase-11-world-models-navigation/06-semantic-scene-graph-nav.py
python src/phase-11-world-models-navigation/07-vln-waypoint-planner.py
```

所有隐空间推演对比图、候选轨迹安全打分可视化与三维场景图拓扑渲染将保存至 `outputs/phase-11/`。

---

## 📖 推荐资源

- Hafner et al., *Mastering Diverse Control Tasks through World Models (DreamerV3)*, Nature 2025
- Hansen et al., *TD-MPC2: Scalable, Robust World Models for Continuous Control*, ICLR 2024
- Zhou et al., *DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning*, 2024
- Yang et al., *Learning Interactive Real-World Simulators (UniSim)*, ICLR 2024
- Ye et al., *Latent Action Pretraining from Videos (LAPA)*, ICLR 2025
- Gu et al., *ConceptGraphs: Open-Vocabulary 3D Scene Graphs for Perception and Planning*, ICRA 2024

---

## ✅ 完成检查

- [ ] 能清晰区分 RSSM 中后验模型 $q_\psi(z_t \mid h_t, o_t)$ 与先验模型 $p_\psi(\hat{z}_t \mid h_t)$ 分别在何时调用，并解释 1% Unimix 与非对称 KL 平衡的作用
- [ ] 能实现 MPPI 在线规划循环，并解释为什么无解码器潜空间世界模型 (TD-MPC2) 不会坍缩为常数输出
- [ ] 能设计反事实干预单测验证动作条件视频世界模型是否患有“动作忽略症 (Causal Confusion)”
- [ ] 能解释潜在动作模型 (LAPA / Genie) 为什么必须采用极窄离散 VQ 码本防止未来画面直接泄漏
- [ ] 能在 VLA + 世界模型闭环中引入 Ensemble 不确定性惩罚，防止规划器钻模型盲区漏洞
- [ ] 能构建支持开放词汇余弦相似度检索与射线空洞过期清理的分层 3D 语义场景图
