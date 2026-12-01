# Phase 8: 足式/人形运动控制与 Sim-to-Real

> **目标**：建立四足与双足人形全身运动控制通识，彻底掌握工业界让仿真策略零样本落地真机的核心机密（域随机化、电机网络与 RMA 特权自适应）  
> **预计时长**：2 周  
> **前置条件**：完成 Phase 2（刚体动力学）、Phase 6（PD 控制）与 Phase 7（连续控制 PPO 与并行仿真）

---

## 🎯 学习目标

完成本阶段后，你将能够：

1. 写出浮动基座欠驱动动力学方程，实现四足单腿逆运动学、Trot/Walk 步态时钟与零冲击摆动足端轨迹
2. 用线性倒立摆 (LIPM)、零力矩点 (ZMP) 与捕获点 (Capture Point) 解释双足平衡及迈步抗推搡机理
3. 理解移动操作与人形全身控制 (WBC) 中上下肢分层解耦与协同的系统思想
4. 系统设计物理域随机化（摩擦、负载偏心、电机增益、通信延迟与外力脉冲）
5. 训练 Actuator Net 拟合真实伺服电机非线性与延迟响应
6. 完整实现 **RMA (Rapid Motor Adaptation)** 两阶段特权学习与历史时序自适应蒸馏
7. 将 PyTorch 策略连同归一化统计量一键导出为 ONNX，并加上巴特沃斯低通滤波与安全保护状态机

---

## 📚 核心概念

**👉 请先精读 [CONCEPT.md](./CONCEPT.md)**，内容包括：

- 浮动基座欠驱动结构与四足步态相位时序
- 双足人形 LIPM、ZMP 判据、捕获点与三大平衡策略
- 全身控制 (WBC)：分层 QP vs 学习型上下肢解耦
- Sim-to-Real 虚实鸿沟四大物理根源剖析
- 跨越虚实鸿沟三大武器：Domain Randomization、Actuator Net、Teacher-Student RMA
- 真机部署最后一公里：ONNX 静态推理、滤波与三级保护状态机
- 8 条足式/人形真机上电高频血泪踩坑指南

---

## 📁 文件列表

| 文件 | 描述 | 状态 |
| :--- | :--- | :---: |
| `CONCEPT.md` | 核心概念深度解析 | ✅ |
| `01-quadruped-kinematics-gait.py` | 四足单腿解析逆运动学、Trot/Walk 相位时钟与五次贝塞尔摆动足轨迹 | ⏳ |
| `02-humanoid-balance-zmp.py` | 线性倒立摆 (LIPM)、零力矩点 (ZMP) 判据与捕获点迈步恢复仿真 | ⏳ |
| `03-domain-randomization.py` | 摩擦、负载质心偏移、关节阻尼、延迟队列与随机外力推搡封装器 | ⏳ |
| `04-actuator-net-delay.py` | 采集电机指令—实测力矩历史训练 Actuator Net 拟合伺服非线性与延迟 | ⏳ |
| `05-teacher-student-rma.py` | 快速电机适应 (RMA) 两阶段训练：特权编码器蒸馏至 1D 时序卷积自适应模块 | ⏳ |
| `06-whole-body-control-basics.py` | 移动操作与人形全身控制 (WBC) 上下肢分层解耦与重心协同演示 | ⏳ |
| `07-onnx-export-safety-guard.py` | 策略 + 归一化联合导出 ONNX、二阶巴特沃斯低通滤波与防倾覆急停状态机 | ⏳ |

---

## 🚀 运行方式

```bash
# 在仓库根目录执行
python src/phase-8-locomotion-sim2real/01-quadruped-kinematics-gait.py
python src/phase-8-locomotion-sim2real/02-humanoid-balance-zmp.py
python src/phase-8-locomotion-sim2real/03-domain-randomization.py
python src/phase-8-locomotion-sim2real/04-actuator-net-delay.py
python src/phase-8-locomotion-sim2real/05-teacher-student-rma.py
python src/phase-8-locomotion-sim2real/06-whole-body-control-basics.py
python src/phase-8-locomotion-sim2real/07-onnx-export-safety-guard.py
```

所有图像与评估报告保存到 `outputs/phase-8/`。

---

## 📖 推荐资源

- Kumar et al., *RMA: Rapid Motor Adaptation for Legged Robots*, RSS 2021
- Hwangbo et al., *Learning agile and dynamic motor skills for legged robots*, Science Robotics 2019
- ETH RSL [`legged_gym`](https://github.com/leggedrobotics/legged_gym) / `MuJoCo Playground` 四足与人形开源训练代码
- Russ Tedrake, *Underactuated Robotics*, Chapter 4 (Simple Models of Walking and Running)

---

## ✅ 完成检查

- [ ] 能解释为什么浮动基座机器人动力学矩阵前 6 行驱动力为零，以及摩擦锥约束的物理含义
- [ ] 能推导 LIPM 下捕获点 $\xi = x_c + \dot{x}_c/\omega_0$ 并解释迈步恢复条件
- [ ] 能说清为什么 20ms 未建模通信延迟会在真机上引发高频自激振荡
- [ ] 能解释纯域随机化范围过大为什么会导致“过度保守策略”，以及 RMA 是如何破局的
- [ ] 能不看文档画出 RMA 第一阶段特权训练与第二阶段历史序列蒸馏的数据流图
- [ ] 牢记真机上电前必须在吊架上逐一校验**关节序号映射表**与**机身重力投影向量符号**
- [ ] **里程碑实战项目 7**：训练具备未知冰面摩擦与背包负重在线自适应能力的鲁棒四足行走策略并导出安全 ONNX 包
