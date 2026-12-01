# Phase 4: 机器人软件工程与中间件 (ROS 2 & LeRobot)

> **目标**：用资深软件工程师视角吃透机器人多频实时解耦通信架构、零拷贝视觉管道与现代具身标准数据底座  
> **预计时长**：1 周（第 6 周）  
> **前置条件**：[Phase 1 TF 坐标树与四元数 SLERP](../phase-1-spatial-math/CONCEPT.md)、[Phase 3 MuJoCo 桌面操作环境](../phase-3-physics-simulation/CONCEPT.md)、Python 多进程/多线程并发基础

---

## 🎯 学习目标

完成本阶段后，你将能够：

1. 从抖动 (Jitter)、最坏延迟 (WCET) 与相位裕度损失视角，定量解释为什么严禁把相机读取、大模型推理和底层伺服写在同一个同步循环里
2. 熟练区分并手写模拟 ROS 2 三大通信原语（Topic / Service / Action），掌握 DDS QoS 选型法则并秒级定位发布/订阅端 QoS 不兼容引发的“静默失联”
3. 实现带历史时间环形缓冲与 `LERP + SLERP` 精确内插的 `TF2` 异步传感器时空对齐器，理解为什么严禁向未来时间戳外推位姿
4. 基于 `multiprocessing.shared_memory` 与多槽顺序锁构建微秒级零拷贝多路相机分发总线，彻底绕开 Python `pickle` 序列化与 GIL 瓶颈
5. 深入拆解 `HuggingFace LeRobotDataset` (v2/v3) 的 `Apache Parquet + 短 GOP MP4 + stats.json` 架构，实现跨 `episode_index` 边界绝对安全的动作块切片器
6. 构建桥接 `20Hz` 慢速策略推理与 `500Hz` 硬实时伺服的双速率控制环，完成推理延迟时间轴补偿、新旧动作块交叉淡入淡出与超时阻尼看门狗保护

---

## 📚 核心概念

**👉 请先精读 [CONCEPT.md](./CONCEPT.md)**，内容包括：

- 后端系统工程原语（Kafka / gRPC / Temporal / `mmap` / Parquet 数仓）与机器人中间件心智映射
- 机器人三层异步实时架构（1–5Hz 规划 + 20–50Hz 策略 + 500–1000Hz 伺服）与延迟相移分析
- ROS 2 三大通信原语状态机与 DDS QoS (`BEST_EFFORT` vs `RELIABLE`, `TRANSIENT_LOCAL`) 契约防坑
- 硬件曝光时间戳 vs 接收时间戳、`TF2` 时间环形缓冲内插公式与禁外推安全哲学
- 4 路 RGB-D 带宽账本与 `shared_memory` 四槽环形无锁零拷贝总线实现
- `LeRobotDataset` 目录拓扑、视频 GOP 关键帧随机解码加速与 `episode_index` 防越界机制
- 双速率动作块缓冲 (`RealTimeChunkBuffer`)、延迟跳过、交叉混合与安全看门狗
- 10 条工业界高频踩坑指南

---

## 📁 文件列表

| 文件 | 描述 | 状态 |
| :--- | :--- | :---: |
| `CONCEPT.md` | 核心概念深度解析 | ✅ |
| `01-pubsub-realtime-bus.py` | 高频传感器 Pub/Sub 总线与环形队列 QoS (Best-Effort vs Reliable) 模拟 | ✅ |
| `02-rpc-and-action-server.py` | 同步 Service 与支持进度反馈/抢占取消的异步 Action 状态机 | ✅ |
| `03-tf2-time-buffer.py` | 带历史时间环形缓冲与 SLERP 位姿内插的多异步传感器坐标对齐器 | ✅ |
| `04-shared-memory-camera.py` | 基于 `multiprocessing.shared_memory` 的零拷贝多路相机帧分发 | ✅ |
| `05-lerobot-dataset-io.py` | 深入 `HuggingFace LeRobotDataset` (Parquet 时序表 + MP4 关键帧同步读取) | ✅ |
| `06-dual-rate-control-loop.py` | 20Hz 慢速策略推理线程 + 500Hz 实时伺服线程无锁动作块队列衔接 | ✅ |

**🏆 里程碑实战项目 3**：结合 Phase 3 的 `07-keyboard-teleop-recorder.py` 与本阶段组件，完成端到端 MuJoCo 多视角遥操作演示采集并导出符合官方规范的 `LeRobotDataset` 数据包（可直接喂入 Phase 9 模仿学习管线训练）。

依赖的工具库：[`src/utils/transforms.py`](../utils/transforms.py)

---

## 🚀 运行方式

```bash
# 在仓库根目录执行（脚本实现后可直接运行，无需预装沉重的 ROS 2 系统镜像即可验证全部核心机制）
python src/phase-4-robotics-middleware/01-pubsub-realtime-bus.py
python src/phase-4-robotics-middleware/02-rpc-and-action-server.py
python src/phase-4-robotics-middleware/03-tf2-time-buffer.py
python src/phase-4-robotics-middleware/04-shared-memory-camera.py
python src/phase-4-robotics-middleware/05-lerobot-dataset-io.py
python src/phase-4-robotics-middleware/06-dual-rate-control-loop.py
```

测试输出图表（延迟抖动直方图、零拷贝吞吐对比、双速率轨迹平滑曲线）及示例数据集保存至 `outputs/phase-4/`。

---

## 📖 推荐资源

- [ROS 2 官方概念文档 (Jazzy)](https://docs.ros.org/en/jazzy/Concepts.html)（重点阅读 *QoS Settings*、*Actions* 与 *TF2*）
- [HuggingFace LeRobot 官方仓库与数据集教程](https://github.com/huggingface/lerobot)
- Macenski et al., *Robot Operating System 2: Design, architecture, and uses in the wild*, Science Robotics 2022
- Black et al., *Real-Time Execution of Action Chunking Flow Policies*, Physical Intelligence 2025

---

## ✅ 完成检查

- [ ] 能算出 $80\,\text{ms}$ 推理延迟在 $8\,\text{Hz}$ 接触谐振频率下引起的相位滞后，并解释正反馈振荡机理
- [ ] 能脱口说出高频相机流、急停指令、静态 URDF 外参各自应该搭配什么 DDS QoS 组合
- [ ] 能秒答“为什么 `ros2 topic list` 能看到相机话题但订阅回调一个字都不打印”的排查步骤
- [ ] 能从零写出基于 `bisect` + `LERP` + 最短路径 `SLERP` 的带时间戳位姿内插器，并拦截外推请求
- [ ] 能独立实现 `multiprocessing.shared_memory` 多槽无锁图像共享并正确处理异常退出时的 `unlink()`
- [ ] 能解释 `LeRobotDataset` 为什么要求 MP4 视频使用短 GOP 编码，以及动作块跨 Episode 边界如何安全填充
- [ ] 能实现带推理延迟跳过、$20\,\text{ms}$ 交叉混合过渡与看门狗保护的 `20Hz -> 500Hz` 动作块缓冲区
