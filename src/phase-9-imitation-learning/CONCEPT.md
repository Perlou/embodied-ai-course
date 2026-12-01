# Phase 9 核心概念：现代模仿学习与视觉运动策略

> **一句话定位**：模仿学习就是把"人类演示数据集"编译成"观测 → 动作块"的条件生成模型。本章拆解引爆现代灵巧操作的三代算法——**ACT、Diffusion Policy、Flow Matching Policy**——它们是 Phase 10 中所有 VLA 的"动作头"底座。

---

## 目录

1. [章节定位与程序员心智映射](#1-章节定位与程序员心智映射)
2. [数据从哪来：演示采集范式](#2-数据从哪来演示采集范式)
3. [行为克隆的两大死穴：复合误差与多峰平均](#3-行为克隆的两大死穴复合误差与多峰平均)
4. [动作分块 (Action Chunking)：为什么一次预测 k 步](#4-动作分块-action-chunking为什么一次预测-k-步)
5. [ACT 完整拆解](#5-act-完整拆解)
6. [Diffusion Policy 完整拆解](#6-diffusion-policy-完整拆解)
7. [Flow Matching Policy：直线更快](#7-flow-matching-policy直线更快)
8. [视觉编码与多模态观测融合](#8-视觉编码与多模态观测融合)
9. [动作空间选择、归一化与统计量](#9-动作空间选择归一化与统计量)
10. [评测方法与数据经验法则](#10-评测方法与数据经验法则)
11. [工业界高频踩坑指南](#11-工业界高频踩坑指南)
12. [总结与下一阶段衔接](#12-总结与下一阶段衔接)

---

## 1. 章节定位与程序员心智映射

Phase 7 的强化学习靠"试错 + 奖励"学习，需要海量交互，真机上几乎不可承受。模仿学习换了一个思路：**不定义奖励，直接拷贝专家行为**。这在工程上类似于"从生产日志中学习一个服务的行为"——你没有规格说明书，只有大量 `(request, response)` 对。

形式化地，给定演示数据集 $\mathcal{D} = \{(o_t, a_t)\}$，学习策略 $\pi_\theta(a_t \mid o_t)$。听起来就是监督学习，但机器人场景有三个让它"不只是监督学习"的特点：**输出会改变下一个输入**（闭环）、**同一输入可能有多个正确输出**（多峰）、**输出必须是高频平滑的物理信号**（时序相关）。本章所有设计都围绕这三点展开。

| 软件工程 / 深度学习概念 | 模仿学习对应物 | 说明 |
| :--- | :--- | :--- |
| 训练集 / 测试集分布偏移 | **协变量偏移 (Covariate Shift)** | 策略犯的小错把系统带到演示中从未出现的状态，误差像滚雪球 |
| 回归到均值 (Regression to the mean) | **多峰演示 MSE 平均化** | 左绕和右绕的平均是"直直撞上去" |
| 批处理 / 预取 (Prefetch) | **动作分块 Action Chunking** | 一次推理产出 k 步动作，摊薄推理延迟，同时让输出具备时序一致性 |
| 指数移动平均 / 多副本投票 | **Temporal Ensembling** | 多个历史预测对同一时刻投票，用指数权重平滑 |
| VAE / 扩散 / 流匹配生成模型 | **生成式策略** | 把 $p(A_t \mid o_t)$ 当作条件生成问题，而不是点估计 |
| Feature Store 的统计量版本管理 | **动作/状态归一化统计量** | 训练与部署必须使用同一份 `mean/std/min/max`，否则静默出错 |
| 功能测试的随机种子与置信区间 | **多种子成功率评测** | 50 次 rollout 的 80% 和 90% 可能在统计上没有差别 |

> [!NOTE] 本章的记号约定（与 [CONCEPTS.md](../../CONCEPTS.md) 第 8 节一致）
> 观测 $o_t$（图像 + 本体状态 $q_t$），单步动作 $a_t \in \mathbb{R}^{d_a}$，动作块 $A_t = a_{t:t+k} \in \mathbb{R}^{k \times d_a}$。生成模型的"去噪时间"统一记为 $\tau \in [0,1]$，与环境时间步 $t$ 严格区分；流匹配中 $A^{(0)}$ 为噪声、$A^{(1)}$ 为专家动作块。

---

## 2. 数据从哪来：演示采集范式

模仿学习的上限由数据决定。目前主流的四种采集范式各有取舍：

```text
① 同构主从臂 (ALOHA / GELLO / SO-100 Leader)       ② 手持夹爪 (UMI)
   人手 ──▶ 主臂(Leader) ──关节角1:1映射──▶ 从臂(Follower)     人手 ──▶ 带鱼眼相机的手持夹爪
   ✔ 关节空间直映射，无需 IK，力感直观                       ✔ 无需机器人在场，可去任何场景采集
   ✔ 动作即从臂关节角，数据"零转换"                           ✔ 采集成本极低，规模化容易
   ✘ 每个本体需配一套主臂                                     ✘ 需 SLAM 恢复夹爪轨迹；需做本体可达性过滤

③ VR / 手部追踪遥操作 (Quest / Vision Pro)           ④ 仿真脚本 / 规划器生成
   人手姿态 ──▶ 重定向(Retarget) ──▶ IK ──▶ 机器人         状态机 + 运动规划 ──▶ 仿真中自动生成演示
   ✔ 适合灵巧手、人形全身                                     ✔ 无限量、带完美标签、可做域随机化
   ✘ 缺乏力反馈，精细接触任务难操作                           ✘ 动作风格单一 (单峰)；存在 sim-to-real 差距
   ✘ 重定向与 IK 引入延迟和误差
```

| 维度 | 主从臂 (ALOHA) | 手持夹爪 (UMI) | VR / 手部追踪 | 仿真脚本 |
| :--- | :---: | :---: | :---: | :---: |
| 单条演示成本 | 中 | 低 | 中 | 极低 |
| 动作质量 / 平滑性 | 高 | 中（依赖 SLAM） | 中 | 高但单一 |
| 是否需要真机在场 | 是 | 否 | 是 | 否 |
| 灵巧手 / 人形适配 | 差 | 差 | **好** | 视仿真而定 |
| 典型问题 | 主臂成本、操作疲劳 | 视觉-本体不一致 | 延迟、无力反馈 | 多样性不足 |

> [!TIP] 本课程的路径
> Phase 3 的键盘遥操作器 + 仿真脚本即可生成 PushT / 抓取演示；真机路径推荐 `LeRobot + SO-100/SO-101` 主从臂，正好是范式 ①，数据直接存成 `LeRobotDataset`。

---

## 3. 行为克隆的两大死穴：复合误差与多峰平均

### 3.1 复合误差：$O(\epsilon T^2)$ 的直觉

假设策略在**专家状态分布**上每一步犯错的概率是 $\epsilon$。一旦犯错，系统就进入演示中从没见过的状态，此后策略基本"瞎猜"，在剩余步数里持续付出代价。

```text
专家轨迹 :  s0 ──▶ s1 ──▶ s2 ──▶ s3 ──▶ ... ──▶ sT   (训练数据只覆盖这条"窄带")
策略轨迹 :  s0 ──▶ s1 ──▶ s2'╲
                              ╲──▶ s3'' ──▶ s4''' ──▶ ...  (偏离后再无监督信号)
                                  ↑ 小误差把状态推出分布 → 误差更大 → 更远
```

粗略推导：第 $t$ 步首次犯错的概率约 $\epsilon$，此后最多损失 $T - t$ 步，总期望损失：

$$
J(\pi_{\text{BC}}) - J(\pi^*) \;\lesssim\; \sum_{t=1}^{T} \epsilon \cdot (T - t) \;=\; O(\epsilon T^2)
$$

而在训练中**主动收集策略自己访问状态上的专家标签**（DAgger，Ross et al. 2011），可将界降为 $O(\epsilon T)$：

```text
DAgger 循环：
  1. 用 D 训练 π_i
  2. 让 π_i 在环境中运行，记录它访问的状态 {s}
  3. 请专家为这些状态标注正确动作 a* = π*(s)
  4. D ← D ∪ {(s, a*)}，回到 1
```

> [!NOTE] DAgger 的真机变体
> 标准 DAgger 需要专家"事后为每个状态打标签"，对真机不现实。工业界用 **HG-DAgger**：策略执行时人随时接管，只记录接管片段——这是 Phase 12 数据飞轮的核心。

除了 DAgger，现代方法还通过三种手段间接缓解复合误差：**动作分块**（减少决策次数，见第 4 节）、**更好的状态覆盖**（演示中刻意包含"纠错"片段）、**更强的生成模型**（减小 $\epsilon$）。

### 3.2 多峰分布与 MSE 平均化

绕过障碍物时，专家有时左绕、有时右绕。用 MSE 回归时，最优解是条件期望：

$$
\hat{a}^*(o) = \arg\min_{\hat a}\ \mathbb{E}_{a \sim p(a \mid o)}\|a - \hat a\|_2^2 = \mathbb{E}[a \mid o]
$$

```text
                   障碍物
     专家A: ↖     ████     专家B: ↗
              ╲   ████   ╱
               ╲  ████  ╱
                ╲ ████ ╱
                  ●  ← 起点
       MSE 策略: ↑ (左右平均 = 直线撞墙!)
```

MSE 隐含假设了 $p(a \mid o)$ 是单峰高斯。机器人演示中多峰无处不在：抓杯子从左抓还是右抓、先放 A 还是先放 B、人类操作者的停顿习惯……**解决方案是把策略建模为能表达多峰的分布**：

| 方法 | 多峰建模机制 | 代表 |
| :--- | :--- | :--- |
| 混合高斯 (GMM) 输出头 | 显式 $K$ 个模态 | BC-RNN (RoboMimic) |
| 离散化 + 交叉熵 | 每维分桶为类别分布 | RT-1、OpenVLA（Phase 10）|
| 隐变量模型 (CVAE) | 隐变量 $z$ 选择模态 | **ACT** |
| 能量模型 | 隐式 $\arg\min_a E(o,a)$ | Implicit BC |
| 扩散 / 流匹配 | 从噪声迭代生成，表达任意分布 | **Diffusion Policy、π0** |

---

## 4. 动作分块 (Action Chunking)：为什么一次预测 k 步

策略不再输出单步 $a_t$，而是输出未来 $k$ 步的动作块：

$$
\pi_\theta(A_t \mid o_t), \qquad A_t = a_{t:t+k} \in \mathbb{R}^{k \times d_a}
$$

**动机一：缩短有效决策视野。** 若每 $k$ 步才决策一次，复合误差中的有效步数从 $T$ 降到 $T/k$。

**动机二：建模时序相关的非马尔可夫行为。** 人类演示常有停顿（例如"等夹爪合上再抬起"），单步策略看到同一个观测时无法判断"已经等了多久"；一次输出整段动作则天然包含这种时序结构。

**动机三：时序一致性 = 隐式承诺一个模态。** 在多峰场景下，单步策略可能这一步选左、下一步选右，来回抖动（mode switching）。一次生成整段轨迹，就承诺了一个模态。

**动机四：摊薄推理延迟。** 大模型推理 100ms，控制频率 50Hz——一次产出 50 步动作，配合异步执行（Phase 4 双速率循环、Phase 10 RTC）即可平滑运行。

```text
k 的取舍
 k 太小 (1~4)  : 退化为单步 BC，抖动、复合误差大
 k 适中        : ACT 在 50Hz 下常用 k≈100 (2 秒)；Diffusion Policy 常用 T_p=16, T_a=8
 k 太大        : 开环时间过长，对扰动反应迟钝；预测远期动作越来越难
```

> [!IMPORTANT] 分块的代价：开环
> 执行动作块期间策略是"闭眼"的。缓解方案有两种：**Temporal Ensembling**（每步都推理，多块加权平均，ACT）和 **Receding Horizon**（预测 $T_p$ 步只执行前 $T_a$ 步就重新规划，Diffusion Policy）。

---

## 5. ACT 完整拆解

ACT（Action Chunking with Transformers，Zhao et al., RSS 2023）随 ALOHA 低成本双臂平台提出，用约 50 条演示就能学会穿扎带、装电池等精细双臂任务。

### 5.1 整体架构

```text
                         ┌──────────── 仅训练时使用 ────────────┐
                         │      CVAE 编码器 (BERT-like)          │
   专家动作块 A_t [k,14] ─▶│  [CLS] + q_t + a_t..a_{t+k-1}         │──▶ μ, logσ² ──▶ z [32]
   关节状态 q_t   [14]   ─▶│  Transformer Encoder → 取 [CLS] 输出   │     (重参数化采样)
                         └──────────────────────────────────────┘
                                                                     推理时: z = 0 (先验均值)
   ┌──────────────────────────── CVAE 解码器 = 策略本体 ───────────────────────────┐
   │                                                                               │
   │  4 路相机 [4,3,480,640] ─▶ ResNet18 ─▶ 特征图 [4,512,15,20] ─▶ 展平+2D 正弦位置编码 │
   │                                         ↓ 共 4×300 = 1200 个视觉 token          │
   │  q_t ─▶ Linear ─▶ 1 token     z ─▶ Linear ─▶ 1 token                          │
   │                     └──────────┬──────────┘                                  │
   │                                ▼                                              │
   │              Transformer Encoder (融合所有 token)                              │
   │                                │ memory                                       │
   │                                ▼                                              │
   │   k 个可学习 query ─▶ Transformer Decoder (cross-attn 到 memory)               │
   │                                │                                              │
   │                                ▼                                              │
   │                       Linear ─▶ Â_t [k, 14]  (双臂 2×(6 关节 + 1 夹爪))          │
   └───────────────────────────────────────────────────────────────────────────────┘
```

（具体层数、隐变量维度、图像分辨率以原论文与官方代码为准；上图给出的是常见配置。）

### 5.2 为什么要 CVAE？

人类演示的多峰性和"风格"差异（快慢、停顿）如果直接用 L1 回归，会被平均掉。CVAE 引入隐变量 $z$ 来"解释"这些差异：

- **训练时**：编码器看到**真实答案** $A_t$，把"这条演示的风格"压缩进 $z$；解码器在 $z$ 的提示下重建动作，任务变得接近单峰。
- **推理时**：没有真实答案，直接令 $z = \mathbf{0}$（先验 $\mathcal{N}(0, I)$ 的均值），得到确定性输出。
- **KL 项**：迫使后验 $q_\phi(z \mid A_t, q_t)$ 贴近先验，保证推理时 $z=0$ 落在解码器"见过"的区域。

> [!NOTE] 编码器没有图像输入
> ACT 的 CVAE 编码器只看关节状态和动作序列，不看图像——这是为了训练速度做的简化。因此 $z$ 主要编码的是"动作风格"，而不是场景信息。

### 5.3 损失函数

$$
\mathcal{L}_{\text{ACT}} = \underbrace{\big\| A_t - \hat{A}_t \big\|_1}_{\text{L1 重建, } A_t \in \mathbb{R}^{k\times d_a}} \;+\; \beta \cdot \underbrace{D_{\text{KL}}\big(q_\phi(z \mid A_t, q_t)\,\|\,\mathcal{N}(0, I)\big)}_{z \in \mathbb{R}^{d_z}}
$$

- **L1 而非 L2**：L1 对应拉普拉斯似然，倾向中位数而非均值，对离群演示更鲁棒，原论文发现精细任务上效果更好。
- **$\beta$**：原论文使用较大的 $\beta$（量级为 10），压缩 $z$ 的信息量，防止解码器过度依赖 $z$ 而推理时 $z=0$ 失效。

### 5.4 Temporal Ensembling

ACT 每个时间步都推理一次，所以在时刻 $t$，有多个历史动作块都包含"对 $a_t$ 的预测"：

```text
时间步 →        t-3   t-2   t-1    t    t+1   t+2
块 A_{t-3}:     ●     ●     ●     ◉     ●     ...
块 A_{t-2}:           ●     ●     ◉     ●     ●
块 A_{t-1}:                 ●     ◉     ●     ●
块 A_t   :                        ◉     ●     ●
                                  ↑ 对 a_t 的 4 个预测，加权平均后执行
```

$$
a_t^{\text{exec}} = \frac{\sum_i w_i \, \hat{a}_t^{(i)}}{\sum_i w_i}, \qquad w_i = \exp(-m \cdot i)
$$

其中 $i = 0$ 对应**最旧**的预测。$m$ 越小，越平均地融合新预测；$m$ 越大，越信任旧预测（更平滑但反应更慢）。

```python
from collections import deque
import torch

class TemporalEnsembler:
    """ACT 时序集成：每步输入新预测的动作块 [k, d_a]，输出当前时刻要执行的动作 [d_a]"""
    def __init__(self, k: int, m: float = 0.01):
        self.k, self.m = k, m
        self.chunks: deque = deque()                       # 元素: (起始步 s, 动作块 [k, d_a])

    def step(self, t: int, chunk: torch.Tensor) -> torch.Tensor:
        self.chunks.append((t, chunk))
        while t - self.chunks[0][0] >= self.k:              # 丢弃不再覆盖时刻 t 的旧块
            self.chunks.popleft()
        preds = torch.stack([c[t - s] for s, c in self.chunks])            # [n, d_a]，从旧到新
        w = torch.exp(-self.m * torch.arange(len(preds), dtype=preds.dtype))  # w_0 = 最旧
        return (w[:, None] * preds).sum(0) / w.sum()
```

> [!WARNING] Temporal Ensembling 不是万能的
> 它本质是对多个预测做平均——如果不同时刻的块落在不同模态（一个左绕一个右绕），平均会重新引入"撞墙"问题。生成式策略（Diffusion/Flow）通常改用 receding horizon 或 RTC。

---

## 6. Diffusion Policy 完整拆解

Diffusion Policy（Chi et al., RSS 2023）把视觉运动策略建模为**条件去噪扩散过程**：从高斯噪声出发，以观测为条件迭代去噪出动作块。

### 6.1 三个视野：$T_o$、$T_p$、$T_a$

```text
时间轴 ─────────────────────────────────────────────────────▶
        │◀─ T_o ─▶│
        [o_{t-1}, o_t]                 观测视野 T_o = 2（取最近两帧）
                  │◀────────────── T_p = 16 ──────────────▶│
                  [a_t a_{t+1} ... a_{t+7} | a_{t+8} ... a_{t+15}]
                  │◀──── T_a = 8 ────▶│  执行视野：只执行前 8 步
                                      └─▶ 然后用新观测重新规划 (Receding Horizon)
```

| 参数 | 含义 | 典型值 | 调大的效果 |
| :--- | :--- | :---: | :--- |
| $T_o$ | 观测历史帧数 | 2 | 可推断速度，但增加计算、易过拟合 |
| $T_p$ | 预测视野 | 16 | 时序一致性更好，但远期预测更难 |
| $T_a$ | 执行视野 | 8 | 更平滑、模态更一致；但反应变慢 |

### 6.2 训练：DDPM 噪声预测

对专家动作块 $A^0$（**扩散惯例**：上标 0 为干净数据，与流匹配相反），采样扩散步 $n \sim \mathcal{U}\{1, N\}$ 与噪声 $\epsilon \sim \mathcal{N}(0, I)$：

$$
A^{n} = \sqrt{\bar\alpha_n}\, A^0 + \sqrt{1 - \bar\alpha_n}\, \epsilon, \qquad
\mathcal{L}_{\text{DP}} = \mathbb{E}_{n, \epsilon}\big\| \epsilon - \epsilon_\theta(A^{n}, O_t, n) \big\|_2^2
$$

其中 $A^n, \epsilon \in \mathbb{R}^{T_p \times d_a}$，$O_t$ 为 $T_o$ 帧观测特征。噪声调度通常用 **cosine schedule**（squaredcos），训练 $N=100$ 步。

```python
def diffusion_policy_loss(eps_net, scheduler, A0, obs_cond):
    """A0: [B, T_p, d_a] 归一化到 [-1,1] 的专家动作块; obs_cond: [B, D_obs]"""
    B = A0.shape[0]
    noise = torch.randn_like(A0)
    n = torch.randint(0, scheduler.config.num_train_timesteps, (B,), device=A0.device)
    A_noisy = scheduler.add_noise(A0, noise, n)              # 前向加噪 (diffusers DDPMScheduler)
    return F.mse_loss(eps_net(A_noisy, n, obs_cond), noise)
```

### 6.3 推理：DDIM 少步采样

DDPM 逐步采样需要 100 步，真机控制太慢。**DDIM** 把采样变成确定性 ODE 式更新，可跳步到 10 步左右，延迟降一个数量级：

```python
@torch.no_grad()
def sample_actions(eps_net, ddim, obs_cond, T_p, d_a, steps=10):
    A = torch.randn(obs_cond.shape[0], T_p, d_a, device=obs_cond.device)
    ddim.set_timesteps(steps)
    for n in ddim.timesteps:                                 # 例如 [900, 800, ..., 0]
        eps = eps_net(A, n.expand(A.shape[0]), obs_cond)
        A = ddim.step(eps, n, A).prev_sample
    return A                                                 # 反归一化后取前 T_a 步执行
```

### 6.4 去噪网络：1D 时序 U-Net vs Transformer

```text
1D 时序条件 U-Net (CNN 版，默认推荐)
  A^n [B, d_a, T_p]  (把时间当作 1D 序列，动作维度当通道)
     │
  Conv1D 下采样 ─▶ Conv1D 下采样 ─▶ 中间层 ─▶ 上采样 + skip ─▶ 上采样 + skip ─▶ ε̂
     ▲                ▲              ▲            ▲                ▲
     └──── FiLM: cond = [观测特征 O_t ; 扩散步嵌入 emb(n)] ──▶ (γ, β) 调制每个残差块 ────┘
```

**FiLM (Feature-wise Linear Modulation)**：条件向量经 MLP 生成逐通道的缩放与偏移，$h' = \gamma(c) \odot h + \beta(c)$。比拼接更高效地把条件注入每一层。

| 维度 | CNN (1D U-Net) | Transformer (时序扩散 Transformer) |
| :--- | :--- | :--- |
| 条件注入 | FiLM | 观测 token 作为 cross-attention 的 memory |
| 超参敏感度 | **低，开箱即用** | 较高，需仔细调参 |
| 动作变化剧烈的任务 | 可能过平滑（卷积的低通偏置） | 更好 |
| 推荐 | 新任务首选 baseline | CNN 效果不佳时尝试 |

### 6.5 Diffusion Policy 的关键工程发现

- **位置控制优于速度控制**：预测绝对位置目标时，多峰性更明显、对延迟更鲁棒，扩散模型正好擅长处理多峰。
- **视觉编码器端到端训练**：ResNet-18 + spatial softmax + GroupNorm（BatchNorm 与 EMA 冲突），见第 8 节。
- **权重 EMA**：推理使用 EMA 权重，显著提升稳定性。
- **动作归一化到 $[-1, 1]$**：扩散模型的噪声尺度假设数据在单位区间附近。

---

## 7. Flow Matching Policy：直线更快

### 7.1 从扩散到流匹配

扩散模型的去噪轨迹是弯曲的，需要较多步数；**条件流匹配 (Conditional Flow Matching, Lipman et al. 2023; Rectified Flow, Liu et al. 2023)** 直接构造一条从噪声到数据的**直线路径**，网络回归沿路径的速度场。这正是 π0 动作专家的训练目标。

```text
      噪声空间 A^(0) ~ N(0,I)                     数据空间 A^(1) = 专家动作块
            ●  ───────────── 直线插值 ──────────────▶  ●
            ●  ~~~~~~~ 扩散的弯曲去噪轨迹 ~~~~~~~~~▶  ●
               流匹配: 速度恒定 v = A^(1) - A^(0)，5–10 步欧拉积分即可走完
```

### 7.2 三行公式

$$
A^{(\tau)} = (1-\tau)\,A^{(0)} + \tau\, A^{(1)}, \qquad A^{(0)} \sim \mathcal{N}(0, I),\ \tau \in [0,1]
$$

$$
\mathcal{L}_{\text{CFM}} = \mathbb{E}_{\tau, A^{(0)}, A^{(1)}}\Big\| v_\theta\big(A^{(\tau)}, o_t, \tau\big) - \big(A^{(1)} - A^{(0)}\big) \Big\|_2^2, \qquad v_\theta: \mathbb{R}^{k \times d_a} \to \mathbb{R}^{k \times d_a}
$$

$$
A^{(\tau + \Delta\tau)} = A^{(\tau)} + \Delta\tau \cdot v_\theta\big(A^{(\tau)}, o_t, \tau\big), \qquad \Delta\tau = 1/N
$$

### 7.3 最小代码：训练与采样

```python
import torch, torch.nn.functional as F

def flow_matching_loss(v_net, A1, obs_emb):
    """A1: [B, k, d_a] 归一化后的专家动作块; obs_emb: [B, D]"""
    B = A1.shape[0]
    A0 = torch.randn_like(A1)                                  # 噪声端
    tau = torch.rand(B, device=A1.device)                      # π0 实际使用偏向噪声端的 Beta 分布采样 τ
    t = tau.view(B, 1, 1)
    A_tau = (1 - t) * A0 + t * A1                              # 直线插值
    target = A1 - A0                                           # 恒定目标速度
    return F.mse_loss(v_net(A_tau, tau, obs_emb), target)

@torch.no_grad()
def flow_matching_sample(v_net, obs_emb, k, d_a, N=10):
    B = obs_emb.shape[0]
    A = torch.randn(B, k, d_a, device=obs_emb.device)           # τ = 0
    dt = 1.0 / N
    for i in range(N):                                          # 欧拉积分 τ: 0 → 1
        tau = torch.full((B,), i * dt, device=obs_emb.device)
        A = A + dt * v_net(A, tau, obs_emb)
    return A                                                    # τ = 1，反归一化后执行
```

### 7.4 扩散 vs 流匹配

| 维度 | Diffusion Policy (DDPM/DDIM) | Flow Matching Policy |
| :--- | :--- | :--- |
| 训练目标 | 预测噪声 $\epsilon$ | 预测速度 $v = A^{(1)} - A^{(0)}$ |
| 需要噪声调度 | 是（$\bar\alpha_n$ 曲线需调） | 否（线性插值即可） |
| 推理步数 | 10–100 | **5–10** |
| 实现复杂度 | 需 scheduler 库 | 十几行代码 |
| 多峰表达 | 强 | 强 |
| 时间方向约定 | $n=0$ 是数据 | 本课程 $\tau=1$ 是数据（不同代码库可能相反！） |

> [!CAUTION] 时间方向约定是头号踩坑点
> 本课程沿用 [CONCEPTS.md](../../CONCEPTS.md)：$\tau=0$ 噪声、$\tau=1$ 数据。但部分开源实现（包括 openpi 的代码）采用相反约定：$x_\tau = \tau\epsilon + (1-\tau)A$，速度目标为 $\epsilon - A$，从 $\tau=1$ 积分到 $0$。读代码时第一件事就是确认方向，否则采样会把动作"去噪"成噪声。

---

## 8. 视觉编码与多模态观测融合

### 8.1 ResNet + Spatial Softmax

全局平均池化会丢掉"物体在哪里"的空间信息，而操作任务最需要的就是位置。**Spatial Softmax** 把每个特征通道变成一个"关键点"的期望坐标：

$$
p_c(i,j) = \frac{\exp(f_c(i,j)/T)}{\sum_{i',j'}\exp(f_c(i',j')/T)}, \qquad
(x_c, y_c) = \Big(\sum_{i,j} p_c(i,j)\, x_{ij},\ \sum_{i,j} p_c(i,j)\, y_{ij}\Big)
$$

```python
class SpatialSoftmax(nn.Module):
    """[B, C, H, W] 特征图 -> [B, 2C] 关键点坐标 (归一化到 [-1, 1])"""
    def forward(self, feat):
        B, C, H, W = feat.shape
        p = feat.flatten(2).softmax(-1).view(B, C, H, W)                      # 每通道一个空间分布
        ys = torch.linspace(-1, 1, H, device=feat.device)
        xs = torch.linspace(-1, 1, W, device=feat.device)
        x = (p.sum(2) * xs).sum(-1)                                           # [B, C]
        y = (p.sum(3) * ys).sum(-1)                                           # [B, C]
        return torch.cat([x, y], dim=-1)
```

### 8.2 预训练表征 vs 从零训练

| 方案 | 优点 | 缺点 |
| :--- | :--- | :--- |
| ImageNet ResNet 微调 | 通用、稳定 | 对机器人视角不一定最优 |
| 从零训练（Diffusion Policy 默认） | 完全适配任务 | 数据少时易过拟合 |
| 机器人预训练表征 (R3M、VC-1 等) | 理论上更适配操作 | 实测收益不稳定，视任务而定 |
| DINOv2 / SigLIP 冻结 + 轻量头 | 泛化强、语义丰富 | 精细空间定位可能不足；VLA 普遍采用（Phase 10） |

### 8.3 数据增强与多视角

- **Random crop**（例如裁剪到原图约 90%）几乎是免费的提分手段，强迫网络对小的相机位移鲁棒；推理时用中心裁剪。
- **颜色抖动**有助于光照泛化，但不要对需要颜色判别的任务过度使用。
- **多视角**：全局相机提供场景语义，腕部相机提供精细接触几何（Phase 5）。每个视角用独立或共享的编码器，再与本体状态 $q_t$ 拼接或经 FiLM 融合。

> [!TIP] BatchNorm 陷阱
> 小 batch + EMA 权重时 BatchNorm 统计量不稳定，Diffusion Policy 将 ResNet 中的 BatchNorm 替换为 **GroupNorm**。使用预训练 ResNet 微调时，至少要冻结 BN 统计量。

---

## 9. 动作空间选择、归一化与统计量

### 9.1 三种主流动作空间

| 动作空间 | 定义 | 优点 | 缺点 | 代表 |
| :--- | :--- | :--- | :--- | :--- |
| **关节绝对位置** | $a_t = q^{\text{target}}_{t}$ | 无 IK、无奇异；主从臂数据零转换 | 跨本体迁移差；对基座位置敏感 | ACT / ALOHA |
| **末端绝对位姿** | $a_t = {}^{\text{base}}T^{\text{target}}_{\text{ee}}$ | 直观，跨本体较好 | 需 IK，可能无解；依赖基座标定 | Diffusion Policy 部分任务 |
| **末端增量位姿 (Delta EEF)** | $a_t = \Delta T$ | 平移不变性好，跨场景泛化 | 误差累积；需明确参考系 | OpenVLA / 多数 OXE 数据 |

### 9.2 增量"相对于哪个坐标系"？

回顾 Phase 1 的左乘/右乘：

$$
\underbrace{T_{t+1} = \Delta T \cdot T_t}_{\text{基座系增量：「沿世界 Z 上抬」}} \qquad\text{vs}\qquad \underbrace{T_{t+1} = T_t \cdot \Delta T}_{\text{末端系增量：「沿夹爪朝向前进」}}
$$

- **末端系（工具系）增量**与腕部相机天然对齐：相机看到"物体在左边"，动作就是"向左"，与机器人在世界中的位置无关，泛化最好。
- **基座系增量**与全局相机对齐，更适合需要世界坐标语义的任务。
- **动作块内的增量**：是相对于"上一步"还是相对于"块起点状态"？后者（相对块起点）避免了块内误差累积，π0 等工作在部分本体上采用这种"相对块起点"的表示。

### 9.3 旋转怎么表示？

回顾 Phase 1 第 6 节：**网络输出旋转优先用 6D 表示**；小增量旋转可用轴角（远离 $\pi$ 奇异点）；欧拉角仅在增量很小时勉强可用（OXE 数据集中大量使用 RPY 增量，读数据时需要确认约定）。

### 9.4 归一化与统计量

| 方法 | 公式 | 适用 |
| :--- | :--- | :--- |
| Min-Max 到 $[-1,1]$ | $\tilde a = 2\frac{a - a_{\min}}{a_{\max} - a_{\min}} - 1$ | 扩散 / 流匹配（有界噪声假设） |
| Z-score | $\tilde a = (a - \mu)/\sigma$ | 本体状态、L1/L2 回归 |
| 分位数 (1%–99%) 截断 | 用 $q_{01}, q_{99}$ 替代 min/max | 存在离群值时（OpenVLA、π0 系列采用分位数思想） |

> [!IMPORTANT] 统计量是模型的一部分
> 归一化统计量必须与权重**一起保存、一起版本化**（LeRobot 将其存为模型的 buffer）。夹爪这类二值维度通常单独处理；方差接近 0 的维度要加 $\epsilon$ 防除零。

---

## 10. 评测方法与数据经验法则

### 10.1 评测协议

- **成功率是第一指标**，但必须给出 rollout 次数与置信区间。成功率 $\hat p$、$n$ 次试验的二项分布标准误差约为 $\sqrt{\hat p(1-\hat p)/n}$：$n=50$、$\hat p=0.8$ 时标准误约 0.057，即 80% 与 90% 可能没有显著差异。
- **多训练种子**（至少 3 个）+ **多评测初始状态**；报告均值与方差。
- **区分 checkpoint 选择**：模仿学习的验证损失与成功率相关性很弱，应在仿真中定期评测选 checkpoint，或固定训练步数。
- **辅助指标**：完成时间、动作平滑度（jerk）、推理延迟。

### 10.2 仿真基准

| 基准 | 特点 | 典型用途 |
| :--- | :--- | :--- |
| **PushT** | 2D 推 T 形块，强多峰，覆盖率指标 | Diffusion Policy 经典基准；本章首选 |
| **ALOHA Sim** (Insertion / Transfer Cube) | MuJoCo 双臂精细操作 | ACT 经典基准 |
| **RoboMimic** | 单臂操作，含不同质量演示（熟练/混合） | 研究数据质量的影响 |
| **LIBERO** | 多任务、语言条件、长程子集 | VLA 微调标准基准（Phase 10） |

### 10.3 数据质量与数量的经验法则

- **质量 > 数量**：一致、果断、少犹豫的演示比大量风格混乱的演示更有效（RoboMimic 的实验表明混入低质量演示会显著拉低性能）。
- **单任务起步量级**：ACT / Diffusion Policy 在单一精细任务上通常需要几十到数百条演示；任务越多变（初始位置范围越大），需要的数据越多。
- **覆盖 > 重复**：在初始状态空间中均匀铺开，比在同一位置重复 100 次更有用。
- **刻意包含恢复行为**：在演示中加入"失误后纠正"的片段，直接缓解复合误差。
- **操作者一致性**：同一任务尽量固定策略（例如总是先抓左边），减少不必要的多峰。

---

## 11. 工业界高频踩坑指南

| # | 坑 | 症状 | 解决方案 |
| :---: | :--- | :--- | :--- |
| 1 | **训练/推理归一化统计量不一致** | 仿真里很好，部署后动作幅度离谱 | 统计量随 checkpoint 保存；部署时断言统计量哈希一致 |
| 2 | **流匹配/扩散时间方向搞反** | 采样结果像噪声 | 单元测试：用训练好的模型从真实动作加小噪声后能否还原 |
| 3 | **观测与动作时间戳错位** | 策略"慢半拍"或抖动 | 采集时记录硬件时间戳；确认 $a_t$ 是在看到 $o_t$ **之后**下发的命令 |
| 4 | **相机视角/分辨率训练部署不一致** | 真机成功率断崖下跌 | 固定相机支架；推理时与训练相同的 resize/crop 流水线 |
| 5 | **ACT 推理忘了 z=0** | 动作随机抖动 | 推理分支强制 $z = 0$，并检查 KL 项是否塌缩到 0 |
| 6 | **Temporal Ensembling 的 m 设置不当** | 太大：动作迟钝；太小：抖动 | 从小值开始调；多峰任务改用 receding horizon |
| 7 | **用验证损失选 checkpoint** | 损失最低的模型成功率不是最高 | 仿真闭环评测选 checkpoint；固定训练步数 |
| 8 | **BatchNorm + 小 batch + EMA** | 推理结果与训练差异大 | 换 GroupNorm 或冻结 BN |
| 9 | **夹爪维度当连续量回归** | 夹爪半开半合，抓不牢 | 二值化或单独阈值处理；或增大该维度损失权重 |
| 10 | **增量动作参考系混淆** | 机器人朝镜像方向运动 | 文档写死"相对基座系 / 末端系 / 块起点"，可视化验证 |
| 11 | **成功率只跑 10 次就下结论** | 换个种子结论反转 | ≥50 次 rollout + 多种子 + 置信区间 |
| 12 | **演示中包含大量停顿** | 策略学会"发呆"永远不动 | 预处理裁剪静止片段；或依赖动作分块处理停顿 |

---

## 12. 总结与下一阶段衔接

### 核心要点回顾

- ✅ 单步 BC 有两大死穴：复合误差 $O(\epsilon T^2)$ 与多峰 MSE 平均
- ✅ 动作分块缩短决策视野、保持时序一致、摊薄推理延迟，但带来开环问题
- ✅ ACT = CVAE（训练期编码风格 $z$，推理期 $z=0$）+ Transformer + L1 + Temporal Ensembling
- ✅ Diffusion Policy = 条件去噪 + 1D U-Net/FiLM + $T_o, T_p, T_a$ 三视野 + DDIM 少步采样
- ✅ Flow Matching = 直线插值 + 速度回归 + 5–10 步欧拉积分，是 π0 动作专家的底座
- ✅ 视觉编码：ResNet + spatial softmax + random crop；多视角融合本体状态
- ✅ 动作空间与参考系、归一化统计量是"魔鬼细节"，决定成败
- ✅ 评测要多种子、足够次数、给出置信区间

### 与后续阶段的连接

```text
Phase 9 (模仿学习)
   │
   ├──▶ Phase 10: π0 动作专家 = 本章 Flow Matching Policy + VLM 条件
   │              OpenVLA-OFT = 动作分块 + L1 回归（ACT 思想的大模型版）
   │              RT-2 / OpenVLA 离散化 = 用交叉熵解决多峰问题
   ├──▶ Phase 11: 世界模型对 Diffusion/Flow 策略采样的多个候选动作块做前瞻打分
   └──▶ Phase 12: HG-DAgger / HIL-SERL 在真机上继续修正本章训练出的策略
```

**下一步**：[Phase 10 — 具身大模型规划与 VLA 架构深度解析](../phase-10-vla-models/CONCEPT.md)

---

## 📖 延伸阅读

- Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (ALOHA / ACT), RSS 2023
- Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion*, RSS 2023
- Ross, Gordon & Bagnell, *A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning* (DAgger), AISTATS 2011
- Lipman et al., *Flow Matching for Generative Modeling*, ICLR 2023
- Liu et al., *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow*, ICLR 2023
- Chi et al., *Universal Manipulation Interface (UMI): In-The-Wild Robot Teaching Without In-The-Wild Robots*, RSS 2024
- Mandlekar et al., *What Matters in Learning from Offline Human Demonstrations for Robot Manipulation* (RoboMimic), CoRL 2021
- Fu et al., *Mobile ALOHA: Learning Bimanual Mobile Manipulation with Low-Cost Whole-Body Teleoperation*, 2024
- Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI 2018
- Levine et al., *End-to-End Training of Deep Visuomotor Policies*, JMLR 2016（spatial softmax 的经典出处）
- HuggingFace LeRobot 官方文档中的 ACT / Diffusion Policy 实现
