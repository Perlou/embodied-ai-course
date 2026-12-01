# Phase 5: 具身三维感知与空间智能

> **目标**：赋予机器人从 2D RGB-D 图像理解三维几何、开放词汇语义与可抓取 6DoF 位姿的空间智能  
> **预计时长**：2 周（对应学习计划第 7–8 周）  
> **前置条件**：[Phase 1: 3D 空间数学与刚体变换](../phase-1-spatial-math/CONCEPT.md)、[Phase 3: 物理仿真引擎核心](../phase-3-physics-simulation/CONCEPT.md)、NumPy / OpenCV / PyTorch 基础

---

## 🎯 学习目标

完成本阶段后，你将能够：

1. 精通针孔相机内参矩阵 $K$、畸变模型与对齐深度图的向量化三维反投影，彻底规避相机坐标系与深度单位陷阱
2. 用 $SE(3)$ 下标消去法则独立推导并实操求解手眼标定方程 $AX = XB$（涵盖 `Eye-in-Hand` 腕部相机与 `Eye-to-Hand` 全局相机）
3. 搭建工业级三维点云几何处理管线：工作空间裁剪、体素下采样、SOR 飞点剔除、朝向一致的 PCA 法向估计、RANSAC 桌面分割与 Point-to-Plane ICP 配准
4. 结合视觉基础模型（Grounded-SAM 2 / DINOv2）实现自然语言驱动的开放词汇 3D 目标锚定与零样本跨物体部件可供性（如区分“刀柄”与“刀刃”）定位
5. 实现对偶摩擦锥 (Antipodal Grasping) 6DoF 抓取位姿采样与夹爪三盒碰撞几何过滤
6. 理解点云、OctoMap、TSDF/ESDF 与三维高斯泼溅 (3DGS) 在碰撞查询与 Real-to-Sim 视觉数字孪生中的选型取舍

---

## 📚 核心概念

**👉 请先精读 [CONCEPT.md](./CONCEPT.md)**，内容包括：

- 从 2D BBox 到米制三维可交互几何的程序员心智映射
- 针孔相机内参 $K$、径向/切向畸变、RGB-D 对齐反投影与传感器物理缺陷（反光/透明黑洞、飞点、基线盲区）
- 手眼标定 ($AX = XB$) 双拓扑完整推导、Tsai-Lenz 两步法直觉与采集姿态多样性铁律
- 三维点云几何处理全链路与 Point-to-Point / Point-to-Plane ICP 配准
- 视觉基础模型赋能开放词汇 3D 锚定与 DINOv2 部件级可供性
- 6DoF 物体位姿估计 (FoundationPose) vs 无模型 6DoF 抓取生成 (AnyGrasp / 对偶采样)
- 现代三维场景表征对比矩阵（Point Cloud / OctoMap / TSDF-ESDF / NeRF / 3DGS）
- 10 条工业界高频踩坑指南

---

## 📁 文件列表

| 文件 | 描述 | 状态 |
| :--- | :--- | :---: |
| `CONCEPT.md` | 核心概念深度解析 | ✅ |
| `01-camera-intrinsics-projection.py` | 针孔相机内参 $K$、畸变模型与像素射线反投影 | ✅ |
| `02-hand-eye-calibration.py` | 手眼标定方程 $AX=XB$（眼在手上 Eye-in-Hand 与眼在手外 Eye-to-Hand 实操求解） | ✅ |
| `03-rgbd-to-pointcloud.py` | 多视角点云融合、体素下采样与统计离群噪点剔除 | ✅ |
| `04-ransac-icp-registration.py` | RANSAC 桌面支撑面分割与 Point-to-Plane ICP 刚体配准 | ✅ |
| `05-dinov2-dense-affordance.py` | 基于 DINOv2 稠密特征的零样本跨物体部件可供性（如“杯柄”、“刀柄”）定位 | ✅ |
| `06-open-vocab-grounding.py` | 自然语言指令驱动的目标掩码分割与三维质心/包围盒锚定 | ✅ |
| `07-6dof-grasp-pose-sampling.py` | 点云表面法向对偶采样 (Antipodal Grasping) 与夹爪碰撞几何打分 | ✅ |
| `08-3dgs-occupancy-representation.py` | 三维高斯泼溅 (3DGS) 与占据栅格在场景重建与碰撞查询中的原理演示 | ✅ |

依赖的工具库：[`src/utils/transforms.py`](../utils/transforms.py)、[`src/utils/viz_3d.py`](../utils/viz_3d.py)

---

## 🚀 运行方式

```bash
# 在仓库根目录执行（待脚本实现后依次运行）
python src/phase-5-embodied-perception/01-camera-intrinsics-projection.py
python src/phase-5-embodied-perception/02-hand-eye-calibration.py
python src/phase-5-embodied-perception/03-rgbd-to-pointcloud.py
python src/phase-5-embodied-perception/04-ransac-icp-registration.py
python src/phase-5-embodied-perception/05-dinov2-dense-affordance.py      # 需要 PyTorch
python src/phase-5-embodied-perception/06-open-vocab-grounding.py
python src/phase-5-embodied-perception/07-6dof-grasp-pose-sampling.py
python src/phase-5-embodied-perception/08-3dgs-occupancy-representation.py
```

所有可视化结果保存到 `outputs/phase-5/`。

---

## 📖 推荐资源

- Russ Tedrake, *Robotic Manipulation* (MIT 6.4210 在线互动讲义, 第 4–6 章) —— `manipulation.csail.mit.edu`
- Wen et al., *FoundationPose: Unified 6D Pose Estimation and Tracking of Novel Objects*, CVPR 2024
- Fang et al., *AnyGrasp: Robust and Efficient Grasp Perception in Spatial and Temporal Domains*, IEEE TRO 2023
- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, TMLR 2024
- Kerbl et al., *3D Gaussian Splatting for Real-Time Radiance Field Rendering*, SIGGRAPH 2023

---

## ✅ 完成检查

- [ ] 能在图像 Resize 与 Crop 后准确写出更新后的内参矩阵 $K'$
- [ ] 能不查资料用下标消去律推导出 `Eye-in-Hand` 与 `Eye-to-Hand` 的 $AX = XB$ 矩阵定义，并解释为什么纯平移运动无法标定手眼外参
- [ ] 能解释 PCA 表面法向估计为何存在符号歧义，并写出视点一致性翻转代码
- [ ] 能对比 Point-to-Point ICP 与 Point-to-Plane ICP 的目标函数及收敛速度差异
- [ ] 能解释为什么 2D 实例分割掩码在反投影到 3D 前必须先做形态学腐蚀
- [ ] 能写出二指平行夹爪对偶摩擦锥 (Antipodal Grasp) 的几何判据与三盒碰撞过滤逻辑
- [ ] 能说明为什么避障规划器偏爱 ESDF/OctoMap 而 Real-to-Sim 视觉合成偏爱 3DGS
- [ ] **里程碑实战项目 4**：输入任意文本指令（如“抓起桌上的红色马克杯”），输出基座系下无碰撞最优 6DoF 抓取位姿
