# Phase 3: 物理仿真引擎核心 (MuJoCo & Gymnasium)

> **目标**：熟练掌控 MuJoCo 3 物理引擎，搭建标准化、可采集多视角视觉数据的桌面机械臂操作环境  
> **预计时长**：1 周（第 5 周）  
> **前置条件**：[Phase 1 空间变换与四元数](../phase-1-spatial-math/CONCEPT.md)、[Phase 2 机器人运动学与动力学](../phase-2-kinematics-dynamics/CONCEPT.md)、`mujoco >= 3.0`、`gymnasium`

---

## 🎯 学习目标

完成本阶段后，你将能够：

1. 深刻理解 MuJoCo 的 `mjModel`（静态编译拓扑）与 `mjData`（动态状态快照）分离架构，实现比特级确定性的状态快照保存与平行宇宙回滚
2. 熟练使用 MJCF 从零搭建含对称耦合二指夹爪、桌面与自由浮动目标物块 (`<freejoint/>`) 的操作场景，透彻区分 `nq`（7D 四元数位姿）与 `nv`（6D 旋量速度）
3. 掌握视觉网格与碰撞原语位掩码解耦 (`contype`/`conaffinity`) 以及凹体网格离线凸分解 (CoACD) 的工业规范
4. 正确选配 `<position>` / `<velocity>` / `<motor>` 伺服增益、`forcerange` 力矩限幅与 `implicitfast` 隐式阻尼积分器
5. 从软接触动力学 (`solref`/`solimp`) 与椭球扭转摩擦锥 (`condim="4/6"`, `impratio`) 根源解决“二指夹爪抓物打滑脱落”难题
6. 配置全局第三视角相机 + 腕部第一视角相机离屏渲染，完成 OpenGL 非线性 z-buffer 到真实米制深度图的转换及 OpenGL/OpenCV 相机系对齐
7. 封装符合 `Gymnasium` 标准的桌面抓取环境（解耦物理步长与控制频率，严格区分 `terminated` 与 `truncated`），并编写遥操作轨迹采集器

---

## 📚 核心概念

**👉 请先精读 [CONCEPT.md](./CONCEPT.md)**，内容包括：

- 物理仿真器内核与系统工程心智映射（AST/字节码 vs 协程上下文）
- 六大主流具身仿真平台横评（MuJoCo 3 / MJX / Isaac Lab / ManiSkill3 / PyBullet / Genesis）
- MJCF 连杆树、`nq != nv` 流形根源、碰撞位掩码与 CoACD 凸分解
- `<general>` 统一驱动器方程、本体/接触力传感器与 `implicitfast` 刚性积分器稳定性推导
- 软接触模型 (`solref`/`solimp`) 与多维摩擦锥 (`condim=1/3/4/6`) 防滑脱调参配方
- 双视角离屏渲染、非线性深度反线性化公式与相机外参 $\text{diag}(1, -1, -1)$ 翻转修正
- 标准 `Gymnasium` 帧跳步 (`n_substeps`) 封装规范与遥操作数采四状态机
- 11 条工业界高频踩坑指南

---

## 📁 文件列表

| 文件 | 描述 | 状态 |
| :--- | :--- | :---: |
| `CONCEPT.md` | 核心概念深度解析 | ✅ |
| `01-mujoco-hello-world.py` | `mjModel`（静态编译拓扑）与 `mjData`（动态状态快照）分离哲学与无状态步进回滚 | ✅ |
| `02-mjcf-robot-modeling.py` | 从零编写带二指平行夹爪的桌面机械臂与目标物块 MJCF 场景 | ✅ |
| `03-actuators-and-sensors.py` | 位置/速度/力矩伺服电机配置与本体感觉 (`qpos`/`qvel`/接触力) 读取 | ✅ |
| `04-contact-and-friction.py` | `solref`/`solimp` 软接触参数、椭球摩擦锥与抓取防滑脱实验 | ✅ |
| `05-offscreen-rgbd-camera.py` | 全局相机 + 腕部相机离屏渲染、非线性深度缓冲还原真实米制深度图 | ✅ |
| `06-gymnasium-pick-place-env.py` | 封装符合 `Gymnasium` API 规范的 Pick-and-Place 操作环境 | ✅ |
| `07-keyboard-teleop-recorder.py` | 笛卡尔增量键盘/鼠标遥操作器，采集专家成功演示轨迹 | ✅ |

依赖的工具库：[`src/utils/transforms.py`](../utils/transforms.py)

---

## 🚀 运行方式

```bash
# 在仓库根目录执行（脚本实现后可直接运行）
python src/phase-3-physics-simulation/01-mujoco-hello-world.py
python src/phase-3-physics-simulation/02-mjcf-robot-modeling.py
python src/phase-3-physics-simulation/03-actuators-and-sensors.py
python src/phase-3-physics-simulation/04-contact-and-friction.py
python src/phase-3-physics-simulation/05-offscreen-rgbd-camera.py
python src/phase-3-physics-simulation/06-gymnasium-pick-place-env.py
python src/phase-3-physics-simulation/07-keyboard-teleop-recorder.py
```

所有离屏渲染图像、接触力曲线与演示片段默认保存至 `outputs/phase-3/`（macOS 交互式查看器若需主线程 OpenGL 上下文，可使用 `mjpython` 启动）。

---

## 📖 推荐资源

- [MuJoCo 官方文档](https://mujoco.readthedocs.io/en/stable/overview.html)（重点精读 *Computation* 与 *XML Reference*）
- [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) —— DeepMind 官方维护的高质量工业机械臂/灵巧手/人形机器人 MJCF 资产库（UR5e、Franka Emika Panda、ALOHA、SO-100 等标准写法参考）
- Todorov et al., *MuJoCo: A physics engine for model-based control*, IROS 2012
- [Gymnasium 官方环境构建指南](https://gymnasium.farama.org/tutorials/gymnasium_basics/environment_creation/)

---

## ✅ 完成检查

- [ ] 能不查文档解释为什么直接赋值 `data.qpos` 后必须调用 `mujoco.mj_forward(model, data)`
- [ ] 能说清楚 `<freejoint>` 为什么在 `qpos` 占 7 维而在 `qvel` 占 6 维，以及四元数的存储顺序
- [ ] 能解释为什么把凹形的碗直接作为单个 `<mesh>` 导入会导致物块悬空浮在碗口
- [ ] 能推导显式欧拉积分在刚性阻尼关节上的步长上限，并理解 `implicitfast` 的优势
- [ ] 能独立调出一套抓取圆柱/方块不打转、不穿透、不弹飞的 `condim + impratio + solref` 参数
- [ ] 能将 MuJoCo 离屏渲染出的深度图与相机外参无偏转换为标准 OpenCV 相机系下的三维点云
- [ ] 能向强化学习同事清晰解释 `terminated=True` 与 `truncated=True` 对价值自举的不同影响
