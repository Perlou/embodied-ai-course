# 实战项目库 (Milestone Projects)

配合 12 个学习阶段设计的 10 个综合性里程碑实战项目。建议每完成对应阶段的基础脚本后，在此目录下创建独立子工程进行系统化整合。

## 规划项目列表

| 目录名称 | 对应阶段 | 项目定位与验收目标 |
| :--- | :---: | :--- |
| `01-tf-tree-engine/` | Phase 1 | 支持多刚体运动链拓扑查询、时间插值与三维可视化的动态坐标树 |
| `02-ur5-ik-solver/` | Phase 2 | 支持 DLS 与带关节限位 QP-IK 的 6-DoF 机械臂实时运动学求解器 |
| `03-mujoco-teleop-collector/` | Phase 3–4 | MuJoCo 桌面操作 Gymnasium 环境 + 遥操作录制导出 `LeRobotDataset` |
| `04-open-vocab-grasp/` | Phase 5 | RGB-D 点云反投影 + 开放词汇目标分割 + 6DoF 无碰撞抓取位姿生成 |
| `05-compliant-wiper/` | Phase 6 | RRT* 全局无碰撞路径规划 + 笛卡尔阻抗控制柔顺表面擦拭与装配 |
| `06-parallel-rl-manipulation/` | Phase 7 | 基于 PPO / SAC + HER 的高并发机械臂推物与抓取训练管线 |
| `07-rma-quadruped-sim2real/` | Phase 8 | 融合域随机化与 Teacher-Student 特权自适应的四足鲁棒行走与 ONNX 部署 |
| `08-act-vs-flow-bimanual/` | Phase 9 | 在 PushT 与双臂协同基准上系统对比 MLP-BC、ACT、Diffusion 与 Flow Policy |
| `09-vla-finetune-serving/` | Phase 10 | 微调开源 VLA (`SmolVLA` / `OpenVLA` / `openpi`) 并构建异步动作块推理服务 |
| `10-embodied-capstone/` | Phase 11–12 | 集成世界模型安全前瞻过滤、VLA 推理、看门狗保护与 DAgger 纠偏的全栈具身系统 |
