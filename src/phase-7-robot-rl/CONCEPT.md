# Phase 7 核心概念：机器人强化学习与高并发训练

> **一句话定位**：机器人强化学习就是把“复杂的非光滑接触动力学与物理控制难题”转化为**高并发 GPU 物理仿真器上的大规模随机优化问题**——用数亿步虚拟试错锤炼出传统解析控制写不出、人类遥操作教不会的极限动态技能。

---

## 目录

1. [章节定位与程序员心智映射](#1-章节定位与程序员心智映射)
2. [连续控制 MDP 工程规范：观测与动作空间](#2-连续控制-mdp-工程规范观测与动作空间)
3. [机器人奖励函数工程与防 Reward Hacking 艺术](#3-机器人奖励函数工程与防-reward-hacking-艺术)
4. [On-Policy 工业主力：PPO、GAE 与非对称 Actor-Critic](#4-on-policy-工业主力ppogae-与非对称-actor-critic)
5. [Off-Policy 样本效率王者：SAC 与算法选型矩阵](#5-off-policy-样本效率王者sac-与算法选型矩阵)
6. [稀疏奖励破局：HER 事后经验回放与课程学习](#6-稀疏奖励破局her-事后经验回放与课程学习)
7. [GPU 向量化仿真吞吐革命：MJX 与 Isaac Lab](#7-gpu-向量化仿真吞吐革命mjx-与-isaac-lab)
8. [工业界高频踩坑指南](#8-工业界高频踩坑指南)
9. [总结与下一阶段衔接](#9-总结与下一阶段衔接)

---

## 1. 章节定位与程序员心智映射

在 Phase 6 中，我们用 RRT* 与笛卡尔阻抗控制解决了已知几何与光滑接触问题；在 Phase 9 中，我们将用模仿学习克隆人类演示。那为什么具身智能依然离不开**强化学习 (Reinforcement Learning, RL)**？因为面对**足式/人形全身动态平衡、灵巧手掌内转笔、杂乱堆叠物体的非抓握推挪 (Non-prehensile Pushing)** 时，接触模式的离散跳变让解析求导崩溃，而人类遥操作又根本反应不过来。RL 绕开了“显式写控制律”，改为“定义目标评分标准（奖励），让策略在海量交互中自己试出最优控制律”。

如果你熟悉大语言模型的 RLHF（PPO / GRPO），转向机器人 RL 时可以直接复用你的策略梯度直觉，但必须完成从“离散词表自回归”到“连续物理闭环动力系统”的心智切换：

| LLM RLHF / 系统工程概念 | 机器人连续控制 RL 对应物 | 核心差异与物理约束说明 |
| :--- | :--- | :--- |
| 离散词表分布 $\text{Softmax}(z) \in \Delta^{\|V\|}$ | **连续对角高斯 / Tanh 压缩高斯策略** $\pi_\theta(a_t \mid o_t)$ | 动作不再是离散 Token ID，而是多维连续物理向量 $a_t \in \mathbb{R}^{d_a}$ |
| 推理 Rollout 生成序列（GPU 显存驻留 KV-Cache） | **GPU 原生张量化物理仿真 (`MJX` / `Isaac Lab`)** | 消除传统 CPU 游戏模拟器跨 PCIe 拷贝瓶颈，4096 台机器人状态与策略同驻显存 |
| KL 散度正则 $\beta D_{\text{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$ | **PPO 裁剪比率 + 默认姿态/动作平滑惩罚** | 既限制策略分布更新步幅，又限制物理层面的电机力矩跳变 |
| Reward Model 刷分（输出冗长废话骗高分） | **物理防作弊奖励塑形 (Anti-Reward-Hacking)** | 策略极擅长利用仿真穿模弹射、原地抽搐或“开局自杀”骗取高回报 |
| LayerNorm / 静态数据集标准化 | **在线运行均值方差归一化 (`RunningMeanStd`)** | 随着机器人从“原地摔倒”学会“奔跑”，状态分布剧烈漂移，统计量必须在线更新 |
| 训练期蒸馏特权上下文 (Context Distillation) | **非对称 Actor-Critic (Asymmetric AC)** | Critic 读取仿真器无噪真值（摩擦、物体精确位姿）加速估值，Actor 只看带噪传感器 |
| 区分 EOS 正常结束与 `max_tokens` 截断 | **严格区分 `terminated`（死亡）与 `truncated`（超时）** | 超时并非物理失败，必须用 $V(s_{T})$ 做价值自举 (Bootstrap)，否则策略在超时前摆烂 |

> [!NOTE] 本章记号约定（与 [CONCEPTS.md](../../CONCEPTS.md) 第 4、7 节对齐）
> 物理仿真步长记为 $\Delta t_{\text{sim}}$（通常 $1\text{–}2\,\text{ms}$，即 $500\text{–}1000\,\text{Hz}$），策略控制步长记为 $\Delta t_{\text{ctrl}} = N_{\text{dec}} \cdot \Delta t_{\text{sim}}$（控制降频因子 $N_{\text{dec}} \in [4, 20]$，对应策略频率 $50\text{–}100\,\text{Hz}$）。底层真值状态为 $s_t \in \mathbb{R}^{d_s}$，带噪传感器观测为 $o_t \in \mathbb{R}^{d_o}$，策略输出标准化动作 $a_t \in \mathbb{R}^{d_a}$，折现因子为 $\gamma \in (0, 1)$。

---

## 2. 连续控制 MDP 工程规范：观测与动作空间

很多初学者从零手写 PPO 在 `Pendulum` 上能跑通，一换到 7-DoF 机械臂或 12-DoF 四足机器人就立刻梯度爆炸或纹丝不动。**90% 的失败并非算法公式写错，而是观测归一化与动作物理映射不符合连续控制工程规范。**

### 2.1 为什么要做 `RunningMeanStd` 在线观测归一化？

机器人的本体与任务观测向量 $o_t$ 是典型的**异构多物理量拼接**：
- 关节角度 $q \in [-\pi, \pi]\,\text{rad}$（数值量级 $\sim 10^0$）；
- 关节角速度 $\dot{q} \in [-30, 30]\,\text{rad/s}$（数值量级 $\sim 10^1$）；
- 末端到目标的精细位置误差 $\Delta p \in [-0.05, 0.05]\,\text{m}$（数值量级 $\sim 10^{-2}$）；
- 六维力传感器或接触力 $f_c \in [0, 300]\,\text{N}$（数值量级 $\sim 10^2$）。

**缺失这一步 PPO 为什么会直接训崩？**
1. **梯度淹没与病态条件数**：第一层全连接层权重梯度 $\nabla_{W_1} \mathcal{L} = \delta_1 o_t^T$ 正比于输入幅值。$300\,\text{N}$ 的接触力维度梯度是 $5\,\text{mm}$ 位置误差维度的 $60000$ 倍，优化器完全被大尺度噪声维度绑架，精细定位信号被彻底淹没。
2. **数据分布非平稳 (Non-Stationarity)**：监督学习可以预先遍历训练集算一次 `mean/std`。但在 RL 中，第 1 轮机器人只会瘫软倒地，速度接近 $0$；第 500 轮机器人学会高速挥臂，角速度飙升到 $15\,\text{rad/s}$。初始统计量早已失效！
3. **物理穿模离群值冲击**：仿真器偶发刚体碰撞穿模时，$\dot{q}$ 可能瞬间飙到 $10^4\,\text{rad/s}$，若不做归一化与硬截断，单帧异常值就会通过反向传播摧毁整个 Actor-Critic 网络权重。

工程标准解法是使用 **Welford 并行在线算法**维护全局运行均值 $\mu_t \in \mathbb{R}^{d_o}$ 与方差 $\sigma_t^2 \in \mathbb{R}^{d_o}$，并配合 $[-5, 5]$ 截断：

$$
\tilde{o}_t = \text{clip}\left( \frac{o_t - \mu_t}{\sqrt{\sigma_t^2 + \epsilon}},\ -5.0,\ 5.0 \right), \qquad \epsilon = 10^{-8}
$$

```python
import torch
import torch.nn as nn

class RunningMeanStd(nn.Module):
    """Welford 并行在线均值方差归一化器（统计量注册为 buffer 随 checkpoint 一起保存！）"""
    def __init__(self, shape: tuple, clip: float = 5.0, eps: float = 1e-8):
        super().__init__()
        self.clip, self.eps = clip, eps
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float64))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float64))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float64))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        # x: [B, *shape]，支持 4096 并行环境张量一次性合并统计量
        batch_mean, batch_var = x.double().mean(dim=0), x.double().var(dim=0, unbiased=False)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        self.mean.copy_(self.mean + delta * batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.pow(2) * self.count * batch_count / tot_count
        self.var.copy_(m2 / tot_count)
        self.count.copy_(tot_count)

    def forward(self, x: torch.Tensor, update: bool = True) -> torch.Tensor:
        if self.training and update:
            self.update(x)
        norm_x = (x - self.mean.float()) / torch.sqrt(self.var.float() + self.eps)
        return torch.clamp(norm_x, -self.clip, self.clip)
```

### 2.2 连续动作分布参数化：对角高斯 vs Tanh-Squashed Gaussian

在连续动作空间中，主流有两种概率分布参数化方案：

1. **状态无关对数标准差的对角高斯（PPO 标配）**：
   网络主干输出均值 $\mu_\theta(o_t) \in \mathbb{R}^{d_a}$，同时将对数标准差 $\log \sigma \in \mathbb{R}^{d_a}$ 设为一组**与状态无关的可学习参数** `nn.Parameter(torch.zeros(d_a))`（比让网络根据状态输出 $\log\sigma(o_t)$ 更稳健，不易在局部状态过早坍缩）。采样采用重参数化：$a_t = \mu_\theta(o_t) + \sigma \odot \xi,\ \xi \sim \mathcal{N}(0, I)$。

2. **Tanh 压缩高斯分布（SAC 标配，严格有界动作 $a_t \in (-1, 1)^{d_a}$）**：
   先从无界高斯采样 $u_t \sim \mathcal{N}(\mu_\theta(o_t), \text{diag}(\sigma_\theta^2(o_t)))$，再经双曲正切非线性压缩 $a_t = \tanh(u_t) \in (-1, 1)^{d_a}$。
   **注意概率密度变量替换公式（雅可比行列式修正项）**！由于 $\tanh$ 在两端将概率密度挤压变稠，由 $\frac{\partial \tanh(u_i)}{\partial u_i} = 1 - \tanh^2(u_i)$，真实动作对数概率必须减去雅可比对数和：

$$
\log \pi_\theta(a_t \mid o_t) = \sum_{i=1}^{d_a} \Big( \log \mathcal{N}\big(u_{t,i};\, \mu_{t,i}, \sigma_{t,i}^2\big) - \log\big(1 - \tanh^2(u_{t,i}) + \epsilon\big) \Big)
$$

> [!TIP] 数值稳定实现技巧
> 当 $|u_{t,i}| > 10$ 时，$\tanh^2(u_{t,i})$ 在 `float32` 下会下溢变成精确的 `1.0`，导致 $\log(1 - \tanh^2(u))$ 出现 `NaN` 或严重截断误差。工业级 SAC 代码统一使用恒等变形：`log_det = 2.0 * (math.log(2.0) - u - F.softplus(-2.0 * u))`，全程无下溢！

### 2.3 为什么机器人 RL 常输出“相对默认站姿的目标关节角偏移”而非裸力矩？

翻开 `Isaac Lab`、`MuJoCo Playground` 或宇树机器人的开源 RL 代码，你会发现几乎所有关节级策略**都不是直接让神经网络输出电机力矩 $\tau_t$（单位：$\text{N}\cdot\text{m}$）**，而是输出相对于标称默认姿态 $q_0 \in \mathbb{R}^{d_a}$（单位：$\text{rad}$）的缩放位置偏移，送入底层高频 PD 控制器：

$$
q_{\text{des}, t} = q_0 + \sigma_a \cdot a_t \quad (\text{典型 }\sigma_a = 0.25\,\text{rad}), \qquad \tau = K_p (q_{\text{des}, t} - q) - K_d \dot{q}
$$

```text
┌─────────────────── 50 Hz 强化学习策略环 (每 20 ms 推理一次) ───────────────────┐
│  观测 o_t ──▶ RunningMeanStd ──▶ Policy MLP π_θ ──▶ a_t ──▶ q_des = q_0 + σ_a·a_t │
└───────────────────────────────────────────────────────────────────────┬───────┘
                                                                        │ 零阶保持 (N_dec = 10 步)
                                                                        ▼
┌─────────────────── 500 Hz 底层关节 PD 伺服环 (每 2 ms 执行一次) ───────────────┐
│  实时编码器 (q, q̇) ──▶ τ = clip(K_p(q_des - q) - K_d·q̇, -τ_max, τ_max) ──▶ 电机 │
└───────────────────────────────────────────────────────────────────────────────┘
```

这背后有三条深刻的物理控制定律：
1. **天然安全的初始探索先验**：神经网络初始化权重接近零，初始动作 $a_t \approx \mathbf{0}$。若输出裸力矩 $\tau \approx \mathbf{0}$，四足/人形机器人在第 $0.1\,\text{s}$ 就会因重力自由落体摔趴，根本采集不到站立行走的有效样本；而输出位置偏移时，$a_t \approx \mathbf{0}$ 对应 $q_{\text{des}} \approx q_0$，底层 PD 自动撑起机器人稳稳站在原地，让随机探索围绕平衡流形高效展开！
2. **高频机械阻尼抗冲击**：策略网络仅以 $50\,\text{Hz}$ 运行，而足端触地或机械臂碰撞的冲击发生在 $500\text{–}1000\,\text{Hz}$。底层 PD 中的速度反馈项 $-K_d \dot{q}$ 在两次策略推理之间的 $20\,\text{ms}$ 空窗期内持续提供即时粘性阻尼，吸收高频冲击能量。
3. **隐式输出柔顺力矩**：注意 $q_{\text{des}, t}$ **绝不要求被刚性跟踪到零误差**！当机械臂接触硬桌面或机器人踩在斜坡上时，策略会有意输出一个“伸入地面内部”的虚拟目标 $q_{\text{des}}$，通过 $K_p(q_{\text{des}} - q)$ 精确调制接触法向力（本质就是 Phase 6 阻抗控制的关节空间版本）。

---

## 3. 机器人奖励函数工程与防 Reward Hacking 艺术

在监督学习里，损失函数是数学家定好的；在机器人 RL 里，**奖励函数 $r(s_t, a_t, s_{t+1})$ 就是你用数学公式为智能体编写的“产品需求文档 (PRD)”**。只要 PRD 存在一丝逻辑漏洞，百万次梯度更新就会精准找到最省力的“作弊捷径”。

### 3.1 工业级机器人奖励函数的标准解剖结构

一套能上真机的稠密奖励函数通常由**正向指数核任务项 + 多阶段门控项 + 物理平滑与安全惩罚项**线性加权构成：

$$
r_t = \underbrace{w_{\text{track}} \exp\left(-\frac{\|e_t\|_2^2}{\sigma_e^2}\right)}_{\text{有界高斯核跟踪奖励 }\in (0, w_{\text{track}}]} + \underbrace{w_{\text{stage}} \cdot \mathbb{I}_{\text{contact}} \cdot r_{\text{lift}}}_{\text{分阶段门控引导项}} - \underbrace{\Big( w_\tau \|\tau_t\|_2^2 + w_{\Delta a} \|a_t - a_{t-1}\|_2^2 + w_{\Delta^2 a} \|a_t - 2a_{t-1} + a_{t-2}\|_2^2 + r_{\text{limit}} \Big)}_{\text{物理正则与硬件保护惩罚项}}
$$

为什么工业界偏爱**指数核 $\exp(-\|e_t\|^2 / \sigma_e^2)$** 而不是直接写负距离 $-\|e_t\|_2^2$？
- **尺度有界且远端梯度柔和**：当初始误差 $\|e_t\|$ 很大时，$-\|e_t\|_2^2$ 会产生巨额负分压垮其他奖励项；而指数核严格有界于 $(0, 1]$，通过核宽 $\sigma_e$（例如粗接近设 $\sigma_e = 0.25\,\text{m}$，精对准设 $\sigma_e = 0.03\,\text{m}$）可双尺度组合出“远处有引力、近处高灵敏”的完美势场。
- **物理正则四件套缺一不可**：
  1. **能耗与力矩惩罚** $\|\tau_t\|_2^2$ 及电功率惩罚 $\sum_i \max(\tau_{t,i} \dot{q}_{t,i}, 0)$：防止电机长期堵转发热烧毁线圈；
  2. **一阶动作变化率惩罚（防抖动核心）** $\|a_t - a_{t-1}\|_2^2$：若无此项，策略极易学出 $+1, -1, +1, -1$ 的 $50\,\text{Hz}$ 极限方波震荡（Bang-Bang Control），真机谐波减速器几秒内就会打齿报废；
  3. **二阶平滑惩罚（最小加加速度）** $\|a_t - 2a_{t-1} + a_{t-2}\|_2^2$：进一步消除控制指令拐点冲击；
  4. **软关节限位惩罚** $\sum_i \max(0, |q_i| - 0.95 q_{i,\max})^2$：在撞上机械硬限位前提前产生排斥势场。

### 3.2 存活奖励与“开局自杀漏洞”数学剖析

假设你设计四足行走或机械臂搬运奖励时，全用负惩罚项：$r_t = -\|v_t - v_{\text{cmd}}\|_2^2 - 0.01\|\tau_t\|_2^2 < 0$，并且规定“一旦摔倒或物块掉落桌外就提前终止回合 (`terminated = True`)”。

训练 10 分钟后打开可视化，你会震惊地看到：**机器人一上电就以最快速度用头猛砸地面自杀！**
算一笔简单的账就明白了：如果坚持走满 $T=500$ 步，哪怕跟踪得不错，每步也要扣 $-0.2$ 分，累积折现回报 $G_0 = \sum_{t=0}^{499} \gamma^t (-0.2) \approx -19.8$；而如果在第 1 步直接倒地自杀终止回合，后续 499 步的负分全部归零，总回报 $G_0 = -0.5 \gg -19.8$！**自杀成了全局数学最优解！**

反过来，如果你加了过大的常数存活奖励 $r_{\text{alive}} = +5.0$，机器人又会变成“贪生怕死的雕像”——宁可原地站死一动不动稳拿 $+5.0/(1-\gamma)$，也绝不迈步冒险。
**正确工程配方**：
1. 任务主奖励采用严格非负的指数核 $r_{\text{task}} \in (0, 1]$，保证正常运动时单步净收益 $r_t > 0$（活得越久赚得越多）；
2. 若存在不可避免的负惩罚，对非正常死亡施加一次性终态重罚 $r_{\text{fail}} < \frac{\min r_t}{1 - \gamma}$，彻底堵死自杀套利空间。

### 3.3 工业界真实奇葩 Reward Hacking 案例馆

| 案例名称 | 工程师原本写的天真奖励 | 强化学习策略实际钻出的“物理外挂” | 根治方案 |
| :--- | :--- | :--- | :--- |
| **一掌拍飞物块** | 抓取抬升任务只奖励物块高度 `r = obj_z` | 机械臂根本不张开夹爪去抓，而是像打排球一样高速横扫抽击物块边缘，把物块打飞到半空 $0.8\,\text{m}$ 骗取瞬间高分 | **分阶段门控**：只有满足 `左指接触 ∧ 右指接触 ∧ 夹爪闭合` 时，才解锁物块高度奖励 |
| **穿模弹射起飞** | 竞速任务奖励基座前向速度 `r = v_x` | 机器人故意把脚猛塞进地面刚体夹缝触发物理求解器穿透恢复冲量，像炮弹一样弹射飞出 $20\,\text{m/s}$ | 限制单步最大接触力，检测到异常非足端碰撞或穿透力超阈值立即判负终止 |
| **海豹跪滑前行** | 四足行走只奖励躯干速度，漏写姿态与腾空时间 | 四足狗发现抬腿迈步费电又易摔，于是双膝跪在低摩擦地面上靠后腿疯狂蹬地“滑冰前进” | 加入躯干水平姿态惩罚 $\|g_{\text{proj}, xy}\|^2$、非足端接触重罚与**足端腾空时间奖励 (Feet Air-Time)** |

---

## 4. On-Policy 工业主力：PPO、GAE 与非对称 Actor-Critic

当你在 GPU 上并行跑起数千个机器人环境时，**近端策略优化 (PPO, Schulman et al. 2017)** 是当今具身智能工业界无可争议的统治级算法（从宇树/波士顿动力四足人形，到 Shadow Hand 灵巧转魔方，清一色基于 PPO）。

### 4.1 广义优势估计 (GAE)：在偏差与方差之间精准走钢丝

策略梯度需要评估“在状态 $s_t$ 下执行动作 $a_t$ 比平均水平好多少”，即优势函数 $A^\pi(s_t, a_t) = Q^\pi(s_t, a_t) - V^\pi(s_t)$。
- 若只用 1 步 TD 残差 $\delta_t = r_t + \gamma (1 - d_t) V_\psi(s_{t+1}) - V_\psi(s_t)$（其中 $d_t \in \{0, 1\}$ **仅代表物理失败 `terminated`**），方差极低但严重依赖尚不准确的价值网络 $V_\psi$（**高偏差**）；
- 若直接累加整条轨迹真实回报 $\sum_{l=0}^{T-t} \gamma^l r_{t+l} - V_\psi(s_t)$，完全无偏但几十步物理随机扰动叠加导致梯度噪声极大（**高方差**）。

**GAE ($\lambda$-return)** 对所有 $k$-步优势估计做指数衰减加权，导出了极其优雅的反向递推式（在轨迹长度 $T$ 上从后往前扫一遍即可 $O(T)$ 算出）：

$$
\delta_t = r_t + \gamma (1 - d_t) V_\psi(s_{t+1}) - V_\psi(s_t), \qquad \hat{A}_t^{\text{GAE}(\gamma, \lambda)} = \sum_{l=0}^{T-1-t} (\gamma \lambda)^l \delta_{t+l} = \delta_t + \gamma \lambda (1 - d_t) \hat{A}_{t+1}
$$

机器人控制黄金默认超参：**$\gamma = 0.99$（视野约 $100$ 步 $\approx 2\,\text{s}$），$\lambda = 0.95$**。每次梯度更新前，务必对整个 mini-batch 内的 $\hat{A}_t$ 做均值方差归一化 $\tilde{A}_t = (\hat{A}_t - \mu_A)/(\sigma_A + 10^{-8})$，这相当于自适应调节策略梯度步长，使训练对奖励绝对尺度不敏感。

### 4.2 PPO Clipped Surrogate Objective 与自适应 KL 学习率

PPO 采集一批长度为 $T$（并行环境多时 $T=24\text{–}64$ 即可！）的轨迹后，会在同一批数据上复用训练 $K=4\text{–}5$ 个 Epoch。为防止新策略 $\pi_\theta$ 偏离采样旧策略 $\pi_{\theta_{\text{old}}}$ 太远导致性能断崖崩溃，PPO 对重要性采样比率 $r_t(\theta) = \frac{\pi_\theta(a_t \mid o_t)}{\pi_{\theta_{\text{old}}}(a_t \mid o_t)}$ 施加悲观裁剪：

$$
\mathcal{L}^{\text{CLIP}}(\theta) = \mathbb{E}_t \Big[ \min\Big( r_t(\theta) \tilde{A}_t,\ \text{clip}\big(r_t(\theta),\, 1 - \epsilon,\, 1 + \epsilon\big) \tilde{A}_t \Big) \Big], \qquad \epsilon = 0.2
$$

直觉非常清晰：当 $\tilde{A}_t > 0$（好动作）时，比率涨到 $1+\epsilon$ 就封顶，不再给梯度，防止一把梭哈过头；当 $\tilde{A}_t < 0$（坏动作）时，比率跌破 $1-\epsilon$ 也封顶，但若比率反而变大则保留未裁剪项全力拉回（取 $\min$ 即取悲观下界）。配合价值回归损失与探索熵正则，总优化目标为：

$$
\mathcal{L}_{\text{PPO}}(\theta, \psi) = -\mathcal{L}^{\text{CLIP}}(\theta) + c_v \cdot \frac{1}{2}\big(V_\psi(s_t) - \hat{R}_t\big)^2 - c_{\text{ent}} \cdot \mathcal{H}\big(\pi_\theta(\cdot \mid o_t)\big), \qquad \hat{R}_t = \hat{A}_t + V_{\psi_{\text{old}}}(s_t)
$$

> [!TIP] `rsl_rl` / `Isaac Lab` 工业秘籍：基于 KL 散度的自适应学习率
> 固定学习率在大 batch 并行 RL 中容易前期太慢、后期震荡。工业框架在每个 mini-batch 后计算近似 KL 散度 $D_{\text{KL}} \approx \mathbb{E}[(\log \pi_{\text{old}} - \log \pi_\theta)]$（或 $(\text{ratio}-1) - \log\text{ratio}$）：若 $D_{\text{KL}} > 2.0 \times \text{kl}_{\text{target}}$（如 $\text{kl}_{\text{target}} = 0.01$），立即将学习率除以 $1.5$；若 $D_{\text{KL}} < 0.5 \times \text{kl}_{\text{target}}$，将学习率乘以 $1.5$。这一招能自动稳住几乎所有机器人任务的训练曲线！

### 4.3 非对称 Actor-Critic (Asymmetric Actor-Critic)

真机部署只需要 Actor $\pi_\theta(a_t \mid o_t)$，**Critic $V_\psi$ 在训练结束后直接丢弃**！利用这一天然不对称性（Pinto et al., RSS 2018），我们在仿真训练时给两者喂完全不同的输入：

```text
                ┌── 带噪本体/相机观测 o_t ──▶ [ Actor π_θ(a_t | o_t) ] ──▶ 动作 a_t (可零样本部署真机)
仿真物理引擎 ───┤
  (真值状态)    └── 无噪特权状态 s_t^priv ──▶ [ Critic V_ψ(s_t^priv) ] ──▶ 精准优势 Â_t (仅训练期开启)
                    (含精确物体6D位姿、真实摩擦系数、接触法向力、外力扰动向量)
```

在部分可观测环境（例如盲走楼梯、手内遮挡操作、随机负载）中，如果 Critic 也只看带噪局部观测 $o_t$，它根本猜不准当前到底踩在冰面上还是水泥地上，价值估计噪声极大；让 Critic 直接开启“上帝视角”读取特权真值 $s_t^{\text{priv}}$，优势估计 $\hat{A}_t$ 的准确性飙升，收敛速度通常加快 **2～5 倍**，且真机推理零额外开销！

```python
def compute_gae_and_ppo_loss(actor, critic, obs, priv_state, actions, old_logp,
                             rewards, terminated, values, next_val, gamma=0.99, lam=0.95, eps=0.2):
    """向量化 GAE 计算 + 单步 PPO-Clip 核心损失；轨迹张量形状均为 [T, N_envs, ...]"""
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    gae = torch.zeros_like(rewards[0])
    for t in reversed(range(T)):
        v_next = next_val if t == T - 1 else values[t + 1]
        non_term = 1.0 - terminated[t].float()                # 仅物理死亡清零，超时 truncated 照常自举！
        delta = rewards[t] + gamma * non_term * v_next - values[t]
        gae = delta + gamma * lam * non_term * gae
        adv[t] = gae
    returns = adv + values

    # 展平 [T * N_envs, ...] 计算单次 mini-batch 更新（实际训练在外层切分多个 mini-batch）
    b_adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    dist = actor(obs.flatten(0, 1))                           # 对角高斯分布 Normal(mu, std)
    new_logp = dist.log_prob(actions.flatten(0, 1)).sum(-1)
    ratio = torch.exp(new_logp - old_logp.flatten(0, 1))
    b_adv_flat = b_adv.flatten(0, 1)
    surr1 = ratio * b_adv_flat
    surr2 = torch.clamp(ratio, 1.0 - eps, 1.0 + eps) * b_adv_flat
    policy_loss = -torch.min(surr1, surr2).mean()
    value_loss = 0.5 * (critic(priv_state.flatten(0, 1)).squeeze(-1) - returns.flatten(0, 1)).pow(2).mean()
    entropy_loss = -dist.entropy().sum(-1).mean()
    return policy_loss + 0.5 * value_loss + 0.005 * entropy_loss
```

---

## 5. Off-Policy 样本效率王者：SAC 与算法选型矩阵

PPO 有一个致命软肋：**On-Policy 样本即用即弃**——每次更新完策略，刚刚辛苦跑出来的几万步数据就必须全部作废清空。在 GPU 仿真里这不算事，但如果你的环境包含昂贵的光线追踪视觉渲染、有限元软体仿真，或者你直接在**真实物理机械臂上在线强化学习（如 Phase 12 的 `HIL-SERL`）**，每秒只能采几十步，PPO 跑一个月也训不出来。这时必须请出 Off-Policy 样本效率王者——**Soft Actor-Critic (SAC, Haarnoja et al. 2018)**。

### 5.1 最大熵强化学习目标

传统 RL 只最大化累积奖励，一旦碰巧找到一条能得分的窄路，策略熵就会迅速坍缩为确定性单峰。SAC 将**策略在每个访问状态下的信息熵 $\mathcal{H}$** 直接并入优化目标：

$$
J(\pi) = \sum_{t=0}^{\infty} \mathbb{E}_{(s_t, a_t) \sim \rho_\pi} \Big[ r(s_t, a_t) + \alpha \cdot \mathcal{H}\big(\pi(\cdot \mid s_t)\big) \Big], \qquad \mathcal{H}\big(\pi(\cdot \mid s_t)\big) = \mathbb{E}_{a \sim \pi}[-\log \pi(a \mid s_t)]
$$

物理直觉是：**“在拿到同样高奖励的前提下，动作越随机、覆盖路径越宽越好”**。这给机器人控制带来了三大红利：① 不会过早卡死在次优局部极小值；② 学会应对同一任务的多种解（多模态鲁棒性），当真机受到意外推搡偏离主轨迹时仍能平滑拉回；③ 天然抑制无意义的极端饱和动作。

### 5.2 Clipped Double-Q 防过估计与自动温度系数 $\alpha$

Off-Policy Q-Learning 在连续动作上极易崩溃的罪魁祸首是 **Q 值过估计偏差 (Overestimation Bias)**：因为目标值依赖策略最大化操作，而含噪估计的最大值期望大于真实期望的最大值（$\mathbb{E}[\max_a \hat{Q}] \ge \max_a \mathbb{E}[\hat{Q}]$），误差通过 Bellman 自举步步放大导致 Q 值飙到无穷大。
SAC 融合了 TD3 的 **Clipped Double-Q 技巧**——独立训练两个孪生网络 $Q_{\phi_1}, Q_{\phi_2}$ 及指数滑动平均目标网络 $Q_{\bar{\phi}_1}, Q_{\bar{\phi}_2}$（每次更新后软同步 $\bar{\phi}_j \leftarrow \tau \phi_j + (1-\tau)\bar{\phi}_j,\ \tau=0.005$），计算软 Bellman 目标时永远取两者的最小值：

$$
y_t = r_t + \gamma (1 - d_t) \left( \min_{j=1,2} Q_{\bar{\phi}_j}(s_{t+1}, \tilde{a}_{t+1}) - \alpha \log \pi_\theta(\tilde{a}_{t+1} \mid s_{t+1}) \right), \qquad \tilde{a}_{t+1} \sim \pi_\theta(\cdot \mid s_{t+1})
$$

Actor 网络利用 Tanh-Squashed 高斯重参数化梯度直接最小化 KL 散度（即最大化软 Q 值减熵项）：

$$
\mathcal{L}_\pi(\theta) = \mathbb{E}_{s_t \sim \mathcal{B},\, \tilde{a}_t \sim \pi_\theta} \Big[ \alpha \log \pi_\theta(\tilde{a}_t \mid s_t) - \min_{j=1,2} Q_{\phi_j}(s_t, \tilde{a}_t) \Big]
$$

**自动温度系数调节（Dual Gradient Descent）**：手工调温度系数 $\alpha$ 极其痛苦，SAC 将其建模为约束优化问题“要求策略平均熵不低于目标熵 $\bar{\mathcal{H}} = -\dim(\mathcal{A}) = -d_a$”，自动通过对偶损失更新 $\log \alpha$：

$$
\mathcal{L}(\alpha) = \mathbb{E}_{s_t \sim \mathcal{B},\, \tilde{a}_t \sim \pi_\theta} \Big[ -\alpha \cdot \text{sg}\big( \log \pi_\theta(\tilde{a}_t \mid s_t) + \bar{\mathcal{H}} \big) \Big]
$$

当策略探索不足（熵 $<\bar{\mathcal{H}}$，即 $-\log\pi < -\bar{\mathcal{H}}$）时，$\log\pi + \bar{\mathcal{H}} < 0$，梯度自动调大 $\alpha$ 鼓励探索；当策略已经学会任务稳定收敛后，$\alpha$ 自动平滑衰减。

```python
def sac_update_step(actor, q1, q2, q1_targ, q2_targ, log_alpha, batch, target_entropy, gamma=0.99, tau=0.005):
    """SAC 单步核心更新：双 Critic 软自举 + 重参数化 Actor + 自动温度系数对偶梯度"""
    s, a, r, s_next, done = batch                             # 从经验回放池 B 采样的张量 [B, ...]
    alpha = log_alpha.exp().detach()

    with torch.no_grad():
        a_next, logp_next = actor.sample_squashed(s_next)     # Tanh 压缩高斯采样 + 雅可比修正 log_prob
        q_next = torch.min(q1_targ(s_next, a_next), q2_targ(s_next, a_next)) - alpha * logp_next
        target_q = r + gamma * (1.0 - done) * q_next

    q_loss = F.mse_loss(q1(s, a), target_q) + F.mse_loss(q2(s, a), target_q)

    a_pi, logp_pi = actor.sample_squashed(s)                  # 重参数化采样，梯度穿透 a_pi 回传到 actor
    actor_loss = (alpha * logp_pi - torch.min(q1(s, a_pi), q2(s, a_pi))).mean()
    alpha_loss = -(log_alpha.exp() * (logp_pi + target_entropy).detach()).mean()
    return q_loss, actor_loss, alpha_loss                     # 分别反向传播后执行 Polyak 软更新目标网络
```

### 5.3 机器人场景 PPO vs SAC（及 RLPD）黄金选型矩阵

很多同学纠结该用 PPO 还是 SAC。记住这句工业界铁律：**看瓶颈在“物理采样耗时”还是在“单步梯度更新耗时”！**

| 对比维度 | On-Policy 霸主：**PPO** | Off-Policy 王者：**SAC / RLPD** |
| :--- | :---: | :---: |
| **样本效率（达成目标所需环境步数）** | 低（通常需 $10^7 \sim 10^9$ 步） | **极高**（通常仅需 $10^5 \sim 10^6$ 步，省 1–2 个数量级） |
| **4096 GPU 并行环境墙钟训练时间** | **极快（3～15 分钟收敛！）** | 较慢（高频大 Replay Buffer 存取 + 高 UTD 更新拖慢吞吐） |
| **超参数鲁棒性与调参心智负担** | **极稳健**（一套超参通吃四足、人形、灵巧手） | 较敏感（更新步频比 UTD、奖励尺度、Q 网络层归一化需细调） |
| **图像观测显存开销** | 小（只存短短 $T=24$ 步 Rollout 缓冲） | **巨大**（存 100 万帧 RGB 图像极易撑爆内存/显存） |
| **融合人类演示数据 (Demo Warm-start)** | 困难（偏离旧策略分布即被 Clip 截断） | **天生绝配**（`RLPD` / `HIL-SERL` 50% 采演示池 + 50% 采在线池） |
| **工业界首选典型场景** | **四足/人形全身运动控制、仿真灵巧手、大规模域随机化** | **真机 1 小时在线强化微调、高成本软体/触觉/光线追踪仿真** |

---

## 6. 稀疏奖励破局：HER 事后经验回放与课程学习

手工设计稠密奖励不仅费时，而且在长程多物体操作中极易引发上一节提到的 Reward Hacking。最纯粹、最不会骗人的奖励莫过于**二值稀疏奖励 (Sparse Binary Reward)**：

$$
r(s_t, a_t, g) = \begin{cases} 0, & \text{若 } \|\phi(s_{t+1}) - g\|_2 \le \delta \quad (\text{任务成功，误差小于阈值如 } 2\,\text{cm}) \\ -1, & \text{否则} \end{cases}
$$

其中 $g \in \mathbb{R}^{d_g}$ 是期望目标（如把桌上的物块推到坐标 $g$），$\phi(s) \in \mathbb{R}^{d_g}$ 是状态对应的实际达成目标（当前物块坐标）。问题在于：机械臂瞎挥 10 万次，可能一次都碰巧推不到 $g$ 附近 $2\,\text{cm}$ 圆圈内，回放池里清一色全是 `-1`，梯度恒为零！

### 6.1 事后经验回放 (HER, Hindsight Experience Replay)

Andrychowicz et al. (NeurIPS 2017) 提出了一个充满人类智慧的破局思想——**“射箭没打中靶心 $g$ 而钉在了木墙的 $g'$ 处？别气馁，直接把靶心画在 $g'$ 上，这不就是一次百发百中的满分专家射击吗！”**

```text
原始失败轨迹（期望目标 g = [0.50, 0.30]，全程未命中，奖励全是 -1，毫无正样本信号）：
  s_0 ──▶ s_1 ──▶ ... ──▶ s_t ──▶ s_{t+1} ──▶ ... ──▶ s_{t+k} (物块实际停在 g' = φ(s_{t+k}) = [0.22, -0.15])
  存入原始转移:  (s_t || g,   a_t,  r = -1,   s_{t+1} || g)

HER 事后目标重标记（`future` 采样策略：在同一条轨迹 t 之后的未来时刻随机抽 k 个实际落点 g' 替换 g）：
  虚拟重标转移:  (s_t || g',  a_t,  r' = 0!,  s_{t+1} || g')   ◀── 瞬间无中生有创造出稀疏成功正样本！
```

**为什么这在数学上完全合法且不引入偏差？**
因为我们的策略与 Critic 是**目标条件化 (Goal-Conditioned)** 的通用函数 $\pi_\theta(a \mid s, g)$ 与 $Q_\phi(s, a, g)$，而环境的底层牛顿物理转移概率 $p(s_{t+1} \mid s_t, a_t)$ **与你脑子里想把物块推去哪个目标 $g$ 完全独立**！在经验回放采样时，对 $80\%$ 的样本使用 `future` 策略（从当前步 $t$ 之后的同一回合状态 $s_{t+1:T}$ 中随机抽取 $k=4$ 个实际达成目标 $g' = \phi(s_{\text{future}})$ 重新计算稀疏奖励 $r'$），网络先学会“如何到达自己歪打正着碰到的邻近点”，再通过泛化一步步覆盖任意远端目标 $g$。

> [!WARNING] HER 的两大前提边界
> 1. **仅适用于 Off-Policy 算法（SAC / TD3 / DDPG）**：因为重换目标 $g'$ 后，动作 $a_t$ 在新策略条件 $\pi(\cdot \mid s_t, g')$ 下的生成概率完全变了，PPO 重要性采样比率会彻底失效。
> 2. **“隔空挥手”陷阱**：在推物块任务初期，如果机械臂连物块都没碰到，物块全程静止在起点 $p_0$。此时未来达成目标 $g' = p_0$，重标后全成了 $r'=0$ 的满分样本——策略会误以为“只要在空中乱挥不碰物块就能瞬间成功”！工程上必须配合**过滤物块未移动轨迹**，或辅以课程学习。

### 6.2 自动课程学习 (Automatic Curriculum Learning, ACL)

人类学骑车先装辅助轮再上公路，机器人 RL 同样如此。如果一开始就把目标随机洒满整个桌面、把崎岖台阶设到 $25\,\text{cm}$ 高，策略根本无法破冰。工业界标配**基于成功率阈值的双向自适应课程调度器**：
- 设课程难度系数 $\kappa \in [0, 1]$，线性控制目标采样半径 $R(\kappa) = R_{\min} + \kappa (R_{\max} - R_{\min})$（或地形高度、外力扰动幅度）；
- 维护最近 $M=100$ 个回合的滑动平均成功率 $\hat{p}$：
  - 当 $\hat{p} > 0.80$（当前难度已轻松拿捏）$\implies \kappa \leftarrow \min(1.0,\ \kappa + 0.05)$ 升级扩容；
  - 当 $\hat{p} < 0.35$（难度跨度过大导致崩溃）$\implies \kappa \leftarrow \max(0.0,\ \kappa - 0.05)$ 降级回退稳住基本盘。

---

## 7. GPU 向量化仿真吞吐革命：MJX 与 Isaac Lab

如果你在 2019 年做机器人 RL，训练一只四足狗走路需要在 64 核服务器上跑整整两天；而在今天，用一张消费级 RTX 4090 跑 `MuJoCo Playground (MJX)` 或 `NVIDIA Isaac Lab`，**从零训出丝滑小跑仅需 3 分钟**。这场百倍加速并非算法变了，而是**系统架构消灭了 CPU–GPU 异构通信墙**。

### 7.1 传统多进程瓶颈 vs 全链路显存驻留流水线

```text
❌ 传统架构：Gymnasium SubprocVecEnv (CPU 多进程物理 + GPU 神经网络 —— 死于 PCIe 往返拷贝！)
  ┌─────────────────── CPU 内存 ───────────────────┐          ┌────── GPU 显存 ──────┐
  │ 32 个 Python 进程各自跑 MuJoCo C++ step()       │  PCIe    │                      │
  │ ──▶ 管道序列化拼接 obs [32, d_o] ───────────────┼─ H2D ──▶ │ Policy MLP 前向推理   │
  │ ◀── 拆包分发动作 a_t [32, d_a] ─────────────────┼─ D2H ── ─┤ (算力利用率 < 8%！)  │
  └────────────────────────────────────────────────┘  每步2次  └──────────────────────┘
  吞吐上限：~3,000 - 12,000 FPS（进程上下文切换 + 锁竞争 + PCIe 微小张量传输延迟占去 90% 时间）

✅ 现代架构：MuJoCo Playground (MJX) / NVIDIA Isaac Lab (全链路 100% 驻留 GPU 显存！)
  ┌───────────────────────────────── 单卡 GPU 显存 (VRAM) ─────────────────────────────────┐
  │   4096 个环境状态张量 (qpos, qvel) [4096, N]                                           │
  │         │  GPU 并行刚体动力学与接触求解核函数 (JAX XLA / NVIDIA Warp / PhysX 5)         │
  │         ▼                                                                              │
  │   GPU 原生计算观测 o_t、奖励 r_t 与自动重置 Auto-Reset (torch.where / jax.lax.cond)     │
  │         │  零拷贝直传指针！全程 0 字节经过 CPU 与 PCIe 总线！                           │
  │         ▼                                                                              │
  │   GPU Actor-Critic 前向采样 + 显存环形 Rollout Buffer [24, 4096, ...] + PPO 大批更新    │
  └────────────────────────────────────────────────────────────────────────────────────────┘
  吞吐突破：500,000 - 2,500,000+ FPS！（3 分钟跑完 1 亿步 = 虚拟世界连续苦练 600 小时！）
```

### 7.2 GPU 张量化环境的三大系统编程范式转变

当你在 `MJX`（基于 Google JAX 将 MuJoCo 重写为纯函数式算子，用 `jax.vmap` 一键并行化并用 `jax.jit` 将“物理步进 + 奖励 + 策略推理”整图编译融合为一个 XLA Mega-Kernel）或 `Isaac Lab`（基于 PyTorch + PhysX GPU Tensor API）中写环境代码时，必须摒弃面向对象的单环境思维：
1. **严禁写 Python `for env_idx in range(num_envs):` 循环与标量 `if done:` 分支**！所有状态、奖励和终止判断必须是针对 `[N_envs, ...]` 的纯批量矩阵运算（用 `torch.where(reset_mask, init_qpos, qpos)` 实现单指令多数据流无分支并发重置）。
2. **固定显存分配与接触点上限 (`nconmax` / `njmax`)**：GPU 核函数编译期无法动态 `malloc` 扩容。场景中最多可能同时发生多少对刚体碰撞，必须在初始化时静态预分配槽位。
3. **短视野宽并发采样**：当 $N_{\text{envs}} = 4096$ 时，每个环境只需向前走短短 $T = 24$ 步，单次 Rollout 就已经收集了 $4096 \times 24 = 98,304$ 条高度去相关的多样化状态转移样本，完美喂饱 GPU Tensor Core！

| 维度 | `Gymnasium AsyncVectorEnv` | `MuJoCo Playground (MJX)` | `NVIDIA Isaac Lab` |
| :--- | :---: | :---: | :---: |
| **底层计算后端** | CPU MuJoCo C + Python 多进程 | **JAX (`vmap` + `jit` XLA 算子融合)** | **PyTorch + PhysX 5 / Warp CUDA** |
| **推荐并行环境数** | $16 \sim 64$ | $2048 \sim 8192$ | $2048 \sim 8192$ |
| **物理接触保真度** | 极高（原汁原味凸优化软接触） | **高（与 CPU MuJoCo 数学同源）** | 中高（PGS/TGS 求解器，大批量快） |
| **高逼真光线追踪视觉** | 慢（CPU/OpenGL 离屏渲染） | 实验性支持（Madrona 批渲染器集成） | **极强（原生 RTX 并行多相机渲染）** |
| **安装与跨平台轻量性** | `pip install` 秒装，Mac/Linux 通用 | **`pip install playground` 极轻量** | 重型（依赖特定驱动与 Isaac Sim） |

---

## 8. 工业界高频踩坑指南

| # | 坑 | 症状 | 解决方案 |
| :---: | :--- | :--- | :--- |
| 1 | **混淆 `terminated`（死亡）与 `truncated`（超时）** | 机器人在快到第 500 步超时前突然动作变形摆烂，价值损失周期性飙高 | 超时截断并非物理失败！计算 GAE 时若 `truncated=True` 且 `terminated=False`，必须保留 $\gamma V(s_{t+1})$ 自举（或在 reward 上加 $\gamma V(s_{\text{final}})$） |
| 2 | **评测/部署时忘记冻结 `RunningMeanStd`** | 训练高分，但单环境评测跑几回合后动作越来越飘 | 评测与真机推理前务必调用 `obs_rms.eval()`（或传入 `update=False`），并将统计量随模型权重打包保存 |
| 3 | **观测归一化后未做离群值 `clip`** | 训练几千轮都很稳，突然某一步 Loss 变成 `NaN` 彻底死机 | 物理穿模偶发超大角速度，归一化后必须紧跟 `torch.clamp(obs, -5.0, 5.0)` |
| 4 | **PPO 动作压缩前后 `log_prob` 口径不一致** | 策略熵飞速异常变化，PPO 裁剪比率在第一轮就偏离 $1.0$ | 若对 PPO 输出做了 `clip` 或 `tanh`，回放池必须存储**未裁剪前的原始采样动作 $u_t$** 用于重算高斯 `log_prob` |
| 5 | **漏写动作平滑惩罚 $\|a_t - a_{t-1}\|^2$** | 仿真里得分极高，但关节曲线呈锯齿状高频抽搐，真机电机啸叫发烫 | 将上一步动作 $a_{t-1}$ 拼入当前观测 $o_t$（保证马尔可夫性！），并施加一阶/二阶平滑惩罚 |
| 6 | **全负数奖励配提前终止引发“开局自杀”** | 回合长度迅速缩短到几步，机器人主动跳崖或撞地 | 主任务奖励改用正数指数核 $\exp(-\|e\|^2/\sigma^2) > 0$，并对摔倒出界施加足额终态负惩罚 |
| 7 | **HER 在未触碰物块回合上盲目重标** | 稀疏抓取/推物块训练中，成功率虚高但机械臂在半空瞎晃不碰物体 | 监控轨迹中物块位移 $\|\phi(s_T) - \phi(s_0)\|$，对未发生物理交互的死水轨迹降低重标比例或加接近引导 |
| 8 | **奖励绝对尺度过大导致 Critic 梯度爆炸** | 单步奖励上百、累积回报上万，共享骨干特征被 Value MSE 冲垮 | 保持单步总奖励量级在 $[-1, +2]$ 附近；Actor 与 Critic **使用完全独立的两个 MLP 网络（不共享权重）** |
| 9 | **特权真值意外泄漏进 Actor 观测切片** | 仿真闭环成功率 99%，一导出策略或切真机传感器瞬间变瞎子 | 严格用命名张量字典区分 `obs["policy"]` 与 `obs["critic"]`，单元测试断言 `policy` 输入不含真值物理参数 |
| 10 | **4096 并行环境下沿用小 Mini-batch** | 照搬单机教程设 `batch_size=64`，每个 Epoch 更新上千次把策略训崩 | 总样本近 10 万时，应设大 `minibatch_size`（如 `8192`～`24576`），每轮仅切 4～8 个 batch 并配自适应 KL 学习率 |

---

## 9. 总结与下一阶段衔接

### 核心要点回顾

- ✅ 机器人连续控制 RL 强依赖三大工程底座：`RunningMeanStd` 在线观测归一化 + `clip`、相对默认姿态缩放位置动作 $q_{\text{des}} = q_0 + \sigma_a a_t$ + 高频底层 PD 阻尼环
- ✅ 奖励工程是一门防作弊博弈艺术：用有界指数核替代裸负距离，用接触条件门控解锁分阶段奖励，用一阶/二阶动作差分惩罚消灭高频震荡，严防“开局自杀漏洞”
- ✅ 拥有千级 GPU 并行仿真时**首选 PPO + GAE + 非对称 Actor-Critic**（墙钟分钟级收敛）；仿真极贵或真机在线微调时**首选 SAC / RLPD**（最大熵探索 + 双 Q 防过估计 + 自动温度调节）
- ✅ 面对困难稀疏奖励操作任务，**目标条件策略 + HER (`future` 事后重标记)** 与基于成功率的**自动课程学习**是免手调复杂奖励的两大破局利器
- ✅ `MuJoCo Playground (MJX)` 与 `Isaac Lab` 将物理动力学、奖励与神经网络全链路锁在 GPU 显存内，彻底打碎了 CPU–GPU PCIe 通信墙

### 与前后阶段的连接

```text
Phase 3 (MuJoCo 建模) & Phase 6 (底层 PD / 阻抗控制)
   │
   ▼
Phase 7 (机器人强化学习与高并发训练 —— 本章)
   │
   ├──▶ Phase 8: 用本章并行 PPO + 非对称特权架构训练四足/人形运动控制，直面 Sim-to-Real 虚实鸿沟！
   ├──▶ Phase 9: 对比“试错驱动 RL”与“专家演示驱动模仿学习 (ACT / Flow Matching)”的优劣互补
   └──▶ Phase 12: 将本章 Off-Policy SAC 与少量人工接管演示结合（HIL-SERL），在真机上 1 小时修成近 100% 精密装配
```

**下一步**：[Phase 8 — 足式/人形运动控制与 Sim-to-Real](../phase-8-locomotion-sim2real/CONCEPT.md)

---

## 📖 延伸阅读

- Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (GAE), ICLR 2016
- Schulman et al., *Proximal Policy Optimization Algorithms* (PPO), 2017
- Haarnoja et al., *Soft Actor-Critic Algorithms and Applications* (SAC 自动温度调节完整版), 2018
- Pinto et al., *Asymmetric Actor Critic for Image-Based Robot Learning*, RSS 2018
- Andrychowicz et al., *Hindsight Experience Replay* (HER), NeurIPS 2017
- Zakka et al., *MuJoCo Playground* (`MJX` GPU 并行机器人强化学习基准与开源库), 2025
- Mittal et al., *Orbit / NVIDIA Isaac Lab: A Unified Modular Framework for Robot Learning*, IEEE RA-L 2023
- Raffin et al., *RL Baselines3 Zoo / CleanRL* —— 阅读单文件高质量连续动作 PPO 与 SAC 源码的最佳参考
- Ball et al., *Efficient Online Reinforcement Learning with Offline Data* (RLPD), ICML 2023
