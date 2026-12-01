# Phase 10: 具身大模型规划与 VLA 架构深度解析

> **目标**：从零样本高层语言规划深入到 $\pi_0$ / $\pi_{0.5}$ / OpenVLA-OFT / SmolVLA 双系统端到端 VLA 大模型的底层源码级实现、微调与异步实时部署  
> **预计时长**：3 周（第 18–20 周）  
> **前置条件**：Phase 9（ACT / Flow Matching 动作分块生成）、Transformer 注意力机制与 KV-Cache 原理、HuggingFace `PEFT` 基础

---

## 🎯 学习目标

完成本阶段后，你将能够：

1. 厘清具身大模型三代演进脉络，实现 **Code as Policies** 与 **VoxPoser 三维价值场** 零样本高层规划基线，并明确模块化规划与端到端 VLA 的工程选型边界
2. 实现 RT-2 / OpenVLA 的 256 分位数动作分箱器与 **FAST (DCT 频域变换 + BPE)** 高效动作分词器，从数学与信号处理角度解释高频动作块自回归坍缩的原因与解法
3. **从零手写迷你版 $\pi_0$ 双系统架构**：彻底吃透异构宽度双专家路由、**Blockwise 分块因果注意力掩码** 与视觉语言前缀 KV-Cache 复用带来 `<30ms` 50Hz 推理加速的核心机理
4. 掌握 $\pi_0$ 偏向高噪声端的 Beta 时间步采样与 **$\pi_{0.5}$ 异构数据协同训练 (Co-training)** 实现陌生环境开放世界长程泛化的训练配方
5. 实现跨本体联合训练管线：统一最大维度零填充、`action_mask` 屏蔽噪声损失以及按 `embodiment_id` 独立隔离分位数统计量
6. 使用 LoRA / OFT 在消费级 GPU 上高效微调开源轻量 VLA（`SmolVLA` / `OpenVLA-OFT`），并搭建基于 **Real-Time Chunking (RTC)** 思想的异步流式推理服务消除延迟顿挫

---

## 📚 核心概念

**👉 请先精读 [CONCEPT.md](./CONCEPT.md)**，内容包括：

- 程序员心智映射与具身大模型三代演进谱系（高层规划 $\to$ 离散自回归 VLA $\to$ 双系统连续流 VLA）
- 第一代高层规划深潜：SayCan 可供性乘积、Code as Policies 沙箱代码生成与 VoxPoser 3D 吸引/排斥势场
- 离散动作分词器深度剖析：1%–99% 分位数 256 分箱、高频动作自相关抄袭灾难、FAST 离散余弦变换 (DCT) 频域压缩
- $\pi_0$ 与 $\pi_{0.5}$ 源码级拆解：System 2 VLM + System 1 Flow Expert 异构权重、Blockwise 分块注意力掩码、Prefix KV-Cache 极速欧拉积分、Beta 噪声时间步采样与异构协同训练
- 主流现代 VLA 全景对比矩阵（`RT-2` / `OpenVLA` / `OpenVLA-OFT` / `π0 & π0.5` / `SmolVLA` / `GR00T N1`）
- 跨本体联合训练规范：异构自由度对齐、`masked_flow_matching_loss` 与按本体隔离统计量
- 云端 LoRA / OFT 微调模块选择策略与端侧异步动作块流式推理 (Real-Time Chunking)
- 10 条工业界高频踩坑指南

---

## 📁 文件列表

| 文件 | 描述 | 状态 |
| :--- | :--- | :---: |
| `CONCEPT.md` | 核心概念深度解析（VLA 三代谱系、FAST 分词、$\pi_0/\pi_{0.5}$ 双系统架构与 RTC 异步部署） | ✅ |
| `01-code-as-policies-agent.py` | 基于视觉语言模型生成结构化机器人控制代码并安全沙箱执行 | ⏳ |
| `02-voxposer-3d-value-map.py` | 语言合成三维吸引场与排斥场，免训练引导机械臂绕障操作 | ⏳ |
| `03-discrete-action-tokenizer.py` | 实现 RT-2 / OpenVLA 256 分位数动作分箱器与 FAST (DCT 频域压缩) 高效动作分词器，对比压缩率与重构误差 | ⏳ |
| `04-vla-autoregressive-head.py` | 剖析 VLM 词表尾部动作 Token 替换映射、自回归逐维解码的延迟瓶颈 | ⏳ |
| `05-pi0-dual-system-expert.py` | 从零搭建迷你版 $\pi_0$ 双系统架构（预训练视觉语言主干 + Blockwise 分块注意力掩码 + Flow-Matching 动作专家联合训练与高效去噪推理） | ⏳ |
| `06-cross-embodiment-padding.py` | 跨本体数据混合规范（7-DoF 单臂、14-DoF 双臂与灵巧手的统一状态/动作向量掩码对齐及本体统计归一化） | ⏳ |
| `07-vla-lora-oft-finetune.py` | 基于 HuggingFace `LeRobot` / `PEFT` 使用 LoRA / OFT 微调开源轻量 VLA (`SmolVLA` / `OpenVLA-OFT`) | ⏳ |
| `08-async-vla-inference-server.py` | 客户端—服务端异步动作块流式推理（Real-Time Chunking 思想），消除 100ms+ 大模型推理卡顿（里程碑实战项目 9） | ⏳ |

---

## 🚀 运行方式（规划脚本）

```bash
# 在仓库根目录执行（待对应实战脚本实现后运行）
python src/phase-10-vla-models/01-code-as-policies-agent.py
python src/phase-10-vla-models/02-voxposer-3d-value-map.py
python src/phase-10-vla-models/03-discrete-action-tokenizer.py
python src/phase-10-vla-models/04-vla-autoregressive-head.py
python src/phase-10-vla-models/05-pi0-dual-system-expert.py
python src/phase-10-vla-models/06-cross-embodiment-padding.py
python src/phase-10-vla-models/07-vla-lora-oft-finetune.py
python src/phase-10-vla-models/08-async-vla-inference-server.py
```

所有可视化掩码热力图、分词重构对比图与评测日志将保存至 `outputs/phase-10/`。

---

## 📖 推荐资源

- Black et al., *$\pi_0$: A Vision-Language-Action Flow Model for General Robot Control* & [Official `openpi` Repo](https://github.com/Physical-Intelligence/openpi)
- Physical Intelligence, *$\pi_{0.5}$: A Vision-Language-Action Model with Open-World Generalization*, 2025
- Pertsch et al., *FAST: Efficient Action Tokenization for Vision-Language-Action Models*, 2025
- Kim et al., *OpenVLA* (CoRL 2024) & *OpenVLA-OFT: Optimizing Speed and Success* (RSS 2025)
- Black et al., *Real-Time Execution of Action Chunking Flow Policies (RTC)*, 2025
- Shukor et al., *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics*, HuggingFace 2025

---

## ✅ 完成检查

- [ ] 能说清模块化规划（VoxPoser）与端到端 VLA 各自的适用边界与瓶颈
- [ ] 能解释为什么 256 分箱在 50Hz 动作块上会遭遇延迟爆炸与自相关抄袭坍缩，以及 FAST 如何用 DCT 频域稀疏性化解它
- [ ] 能徒手画出 $\pi_0$ 的 $3\times 3$ 分块注意力掩码矩阵，并算清为什么 10 步欧拉积分期间 3B VLM 主干是 0 FLOPs
- [ ] 能解释为什么流匹配训练时间步 $\tau$ 要向高噪声端做 Beta 偏置采样，并能在阅读 `openpi` 源码时正确转换 $\tau$ 方向
- [ ] 能写出带 `action_mask` 的跨本体流匹配损失函数，并解释为什么不同本体不能共用一套归一化统计量
- [ ] 能解释微调 VLA 时为什么严禁对图像做未经文本改写的随机水平翻转，以及为什么必须训练投影层与动作头
- [ ] 能画出异步流式推理的时序图，说清为什么必须截断耗时对应的过期头 $d$ 步动作
- [ ] 完成实战项目 9：微调开源 VLA 模型并测试未见语言指令组合与干扰物泛化能力
