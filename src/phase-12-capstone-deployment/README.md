# Phase 12: 软硬一体系统集成与毕业设计实战

> **目标**：打通多传感器时间同步、四层工业级安全护栏、真机人在回路在线进化飞轮 (HG-DAgger / HIL-SERL) 与统一硬件抽象层 (`RobotHAL`)，完成可展示、可评测的端到端通用桌面具身智能毕业设计  
> **预计时长**：2 周  
> **前置条件**：完成 Phase 1–11 核心模块（特别是双速率中间件、阻抗控制、流匹配策略、VLA 与世界模型过滤）

---

## 🎯 学习目标

完成本阶段后，你将能够：

1. 实现多路相机与高频关节编码器的时间戳软同步、内插对齐与掉帧断流监控面板
2. 构建包含笛卡尔电子围栏、关节速度/加速度/加加速度限幅与外力矩碰撞急停的四层安全看门狗
3. 搭建 **HG-DAgger** 人在回路交互接管数采与加权回流微调飞轮，精准攻克协变量偏移长尾失误
4. 掌握 **HIL-SERL**（离线演示热启动 + RLPD 在线交互 + 人工安全接管）极速提升精细操作成功率的工程方法
5. 使用包含 5 大泛化维度与 Wilson 置信区间的标准化评测套件量化策略表现与失败归因
6. 基于 `RobotHAL` 协议实现一套代码无缝切换 MuJoCo 仿真与 `LeRobot SO-100/SO-101` 真机机械臂
7. 交付全栈毕业设计：自然语言多步指令 → 高层规划 → VLA/流策略 → 世界模型安全过滤 → 实时安全闭环执行

---

## 📚 核心概念

**👉 请先精读 [CONCEPT.md](./CONCEPT.md)**，内容包括：

- 从 Demo 85% 到工业级 99%+ 可靠性的长尾失效漏斗拆解
- 多传感器单调时钟对齐、手动曝光铁律与在线健康监控
- 四层纵深机器人安全防线架构与实时平滑限幅器源码
- 真机数据飞轮双王牌：HG-DAgger 交互纠偏 vs HIL-SERL 在线强化微调
- 五维泛化评测协议 (L0–L4)、Wilson 置信区间与失败归因分类学
- `RobotHAL` 统一仿真/真机硬件抽象与毕业设计端到端全栈架构图
- 8 条真机集成与长程部署高频踩坑指南

---

## 📁 文件列表

| 文件 | 描述 | 状态 |
| :--- | :--- | :---: |
| `CONCEPT.md` | 核心概念深度解析与全课程总复盘 | ✅ |
| `01-sensor-timestamp-sync.py` | 多相机与高频关节编码器时间戳软同步、漂移补偿与丢帧监控面板 | ⏳ |
| `02-safety-watchdog-limiter.py` | 笛卡尔电子围栏、关节位置/速度/加速度限幅器与异常力矩急停保护层 | ⏳ |
| `03-dagger-human-in-the-loop.py` | 人在回路纠偏数据飞轮 (HG-DAgger)：人工接管修补 OOD 边界并加权回流重训 | ⏳ |
| `04-hil-serl-online-finetune.py` | 演示先验 + RLPD 在线对称采样 + 人工干预边界的高效强化学习微调仿真 | ⏳ |
| `05-policy-benchmark-harness.py` | 五维泛化评测套件（Wilson 95% 置信区间、控制平滑度与失败归因统计） | ⏳ |
| `06-lerobot-so100-bridge.py` | 统一硬件抽象层 (`RobotHAL`)：无缝切换 MuJoCo 仿真臂与 `SO-100` 真机串口总线 | ⏳ |
| `07-capstone-end2end-pipeline.py` | **毕业设计总成**：多步语言指令 → 子任务规划 → VLA/流策略 → 世界模型过滤 → 安全闭环执行 | ⏳ |

---

## 🚀 运行方式

```bash
# 在仓库根目录执行
python src/phase-12-capstone-deployment/01-sensor-timestamp-sync.py
python src/phase-12-capstone-deployment/02-safety-watchdog-limiter.py
python src/phase-12-capstone-deployment/03-dagger-human-in-the-loop.py
python src/phase-12-capstone-deployment/04-hil-serl-online-finetune.py
python src/phase-12-capstone-deployment/05-policy-benchmark-harness.py
python src/phase-12-capstone-deployment/06-lerobot-so100-bridge.py
python src/phase-12-capstone-deployment/07-capstone-end2end-pipeline.py
```

所有评测报表与可视化输出保存到 `outputs/phase-12/`。

---

## 📖 推荐资源

- Luo et al., *HIL-SERL: Precise and Dexterous Robotic Manipulation via Human-in-the-Loop RL*, 2024（[项目主页与开源代码](https://hil-serl.github.io/)）
- Kelly et al., *HG-DAgger: Interactive Imitation Learning with Human Experts*, ICRA 2019
- HuggingFace [`lerobot` SO-100/SO-101 官方硬件与训练指南](https://github.com/huggingface/lerobot)

---

## ✅ 完成检查

- [ ] 知道真机采集前为什么必须锁死相机手动曝光与白平衡，并能实现以视觉帧为锚点的本体状态内插同步
- [ ] 能从零实现带速度、加速度限幅与笛卡尔桌面防撞边界的 500Hz 安全限幅器
- [ ] 能清楚解释为什么在策略达到 70% 成功率后，跑 HG-DAgger 接管 50 次远比从头再录 500 条普通演示有效
- [ ] 能说明 HIL-SERL 中二值成功分类器、RLPD 50/50 混合采样与底层阻抗控制三者为何缺一不可
- [ ] 能用 L0–L4 五维评测协议与 Wilson 置信区间产出专业级策略评估报告
- [ ] **终极里程碑项目 10 (Capstone)**：跑通从自然语言长程指令到安全伺服闭环的端到端桌面具身操作全栈系统！
