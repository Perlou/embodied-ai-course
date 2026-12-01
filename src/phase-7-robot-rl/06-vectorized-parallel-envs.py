"""
06 - 并行向量化环境吞吐基准：串行循环 vs Gymnasium Sync/AsyncVectorEnv vs 原生张量化物理 (Vectorized Envs)
============================================================================================================

概念引入（机器人强化学习的系统算力账 —— 为什么你的 GPU 利用率只有可怜的 8%？）：
    当你在终端打开 `nvidia-smi`，发现 RTX 4090 显存占了 2GB、算力利用率却在 `5%~10%` 锯齿跳动时，
    罪魁祸首几乎 100% 是 **CPU 环境循环与跨进程 / PCIe 拷贝瓶颈**：
      1. **Python `for` 串行循环**：每步都要逐个调 Python 解释器分发，吞吐卡死在几千 FPS；
      2. **`Gymnasium AsyncVectorEnv` 多进程**：虽然用多核并行调 C++ 物理引擎，但每个 step 都要跨进程管道序列化 `obs/act`；
      3. **原生张量化环境 (`MJX` / `Isaac Lab` 范式)**：将 4096 台机器人的物理状态合并为单一连续张量 `(N, D)`，
         物理积分与策略前向推理全程在零 Python 循环的 SIMD/GPU 张量算子内完成，吞吐飙升数十至上百倍！
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn as nn

from src.utils.viz_3d import save_fig

import matplotlib.pyplot as plt  # noqa: E402


# ============================================================================
# 第一部分：定义单实例 MuJoCo Cart-Pendulum 环境（供串行与 Gymnasium VectorEnv 测试）
# ============================================================================

CARTPOLE_MJCF = """
<mujoco model="bench_cartpole">
  <option timestep="0.005" integrator="RK4"/>
  <worldbody>
    <body name="cart" pos="0 0 0">
      <joint name="slider" type="slide" axis="1 0 0" damping="0.1"/>
      <geom type="box" size="0.12 0.08 0.05" mass="1.0"/>
      <body name="pole" pos="0 0 0">
        <joint name="hinge" type="hinge" axis="0 1 0" damping="0.02"/>
        <geom type="capsule" fromto="0 0 0 0 0 0.5" size="0.02" mass="0.25"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="force" joint="slider" ctrlrange="-20 20"/>
  </actuator>
</mujoco>
"""


class MuJoCoCartPendulumGymEnv(gym.Env):
    def __init__(self, decimation: int = 4) -> None:
        super().__init__()
        self.decimation = decimation
        self.model = mujoco.MjModel.from_xml_string(CARTPOLE_MJCF)
        self.data = mujoco.MjData(self.model)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(4,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.steps = 0

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = self.np_random.uniform(-0.08, 0.08, size=2)
        mujoco.mj_forward(self.model, self.data)
        self.steps = 0
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        return np.concatenate([self.data.qpos, self.data.qvel]).astype(np.float32)

    def step(self, action: np.ndarray):
        u = float(np.clip(action[0], -1.0, 1.0)) * 20.0
        for _ in range(self.decimation):
            self.data.ctrl[0] = u
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        trunc = self.steps >= 100
        return self._obs(), 1.0, False, trunc, {}


# ============================================================================
# 第二部分：全张量化 Cart-Pendulum 动力学环境（模拟 MJX / Isaac Lab 零循环张量流水线）
# ============================================================================


class TensorizedCartPendulumEnv:
    """将 N 台倒立摆拉格朗日动力学与 RK4 积分完全写成 `(N, 4)` 批量 PyTorch 张量算子"""

    def __init__(self, num_envs: int, decimation: int = 4, device: str = "cpu") -> None:
        self.num_envs = num_envs
        self.decimation = decimation
        self.dt = 0.005
        self.device = torch.device(device)
        self.state = 0.08 * (2.0 * torch.rand((num_envs, 4), device=self.device) - 1.0)
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)

    @staticmethod
    def _dynamics(s: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        # s = [x, theta, xd, thetad]
        mc, mp, l_half, g = 1.0, 0.25, 0.25, 9.81
        theta = s[:, 1]
        xd, td = s[:, 2], s[:, 3]
        st, ct = torch.sin(theta), torch.cos(theta)
        total_m = mc + mp
        temp = (f.squeeze(-1) + mp * l_half * td.pow(2) * st - 0.1 * xd) / total_m
        tdd = (g * st - ct * temp) / (l_half * (4.0 / 3.0 - mp * ct.pow(2) / total_m))
        xdd = temp - mp * l_half * tdd * ct / total_m
        return torch.stack([xd, td, xdd, tdd], dim=-1)

    def step(self, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = torch.clamp(action, -1.0, 1.0) * 20.0
        dt = self.dt
        s = self.state
        for _ in range(self.decimation):
            k1 = self._dynamics(s, f)
            k2 = self._dynamics(s + 0.5 * dt * k1, f)
            k3 = self._dynamics(s + 0.5 * dt * k2, f)
            k4 = self._dynamics(s + dt * k3, f)
            s = s + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        self.steps += 1
        reset_mask = self.steps >= 100
        if reset_mask.any():
            n_r = int(reset_mask.sum().item())
            s[reset_mask] = 0.08 * (2.0 * torch.rand((n_r, 4), device=self.device) - 1.0)
            self.steps[reset_mask] = 0
        self.state = s
        rew = torch.cos(s[:, 1])
        return s, rew


# ============================================================================
# 第三部分：端到端“物理步进 + Actor 网络前向推理”总吞吐量 (Steps / Sec) 实测
# ============================================================================


def benchmark_paradigms() -> dict[str, list[float]]:
    env_counts = [1, 8, 32, 128, 512]
    policy = nn.Sequential(nn.Linear(4, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1), nn.Tanh())
    policy.eval()

    fps_seq_loop: list[float] = []
    fps_sync_vec: list[float] = []
    fps_tensor_batch: list[float] = []

    n_iters = 35
    for n_env in env_counts:
        # 1) 朴素列表串行循环 + 逐环境单样本推理（新手最常见慢速写法！）
        envs = [MuJoCoCartPendulumGymEnv() for _ in range(n_env)]
        obs_list = [e.reset(seed=i)[0] for i, e in enumerate(envs)]
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_iters):
                next_obs_l = []
                for i, e in enumerate(envs):
                    act = policy(torch.from_numpy(obs_list[i]).unsqueeze(0)).squeeze(0).numpy()
                    o, _, term, trunc, _ = e.step(act)
                    if term or trunc:
                        o, _ = e.reset()
                    next_obs_l.append(o)
                obs_list = next_obs_l
        dt_seq = time.perf_counter() - t0
        fps_seq_loop.append((n_env * n_iters) / dt_seq)

        # 2) Gymnasium SyncVectorEnv（合并观测为 `(N, 4)` 一次性过神经网络，但物理仍是 Python 循环）
        vec_env = gym.vector.SyncVectorEnv([lambda: MuJoCoCartPendulumGymEnv() for _ in range(n_env)])
        v_obs, _ = vec_env.reset(seed=0)
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_iters):
                v_act = policy(torch.from_numpy(v_obs)).numpy()
                v_obs, _, _, _, _ = vec_env.step(v_act)
        dt_vec = time.perf_counter() - t0
        vec_env.close()
        fps_sync_vec.append((n_env * n_iters) / dt_vec)

        # 3) 全张量化物理 + 策略同驻内存计算（零 Python 环境循环、零 NumPy<->Torch 拷贝！）
        tenv = TensorizedCartPendulumEnv(num_envs=n_env)
        # 预热 3 步消除首次算子分配抖动
        with torch.no_grad():
            for _ in range(3):
                _ = tenv.step(policy(tenv.state))
            t0 = time.perf_counter()
            for _ in range(n_iters * 4):
                _ = tenv.step(policy(tenv.state))
        dt_ten = time.perf_counter() - t0
        fps_tensor_batch.append((n_env * n_iters * 4) / dt_ten)

    return {
        "env_counts": [float(x) for x in env_counts],
        "seq": fps_seq_loop,
        "vec": fps_sync_vec,
        "tensor": fps_tensor_batch,
    }


def main() -> None:
    print("=" * 78)
    print("Phase 7 - 06: 向量化并行环境吞吐实测 —— 揪出策略前向逐样本碎片化与物理循环瓶颈")
    print("=" * 78)

    torch.manual_seed(0)
    res = benchmark_paradigms()
    counts = [int(x) for x in res["env_counts"]]

    speedup_batched_nn = res["vec"][-1] / res["seq"][-1]
    speedup_tensor_all = res["tensor"][-1] / res["seq"][-1]
    assert speedup_batched_nn > 1.3, f"Batched NN inference must outperform per-env inference, got {speedup_batched_nn:.2f}x"
    assert speedup_tensor_all > 8.0, f"Tensorized physics+policy must achieve massive speedup, got {speedup_tensor_all:.2f}x"

    print("\n[1] 物理仿真 (RK4×4 子步) + Actor 网络闭环总吞吐量 (Environment Steps / Sec):")
    print(f"  {'N_envs':>6} | {'逐环境串行推理+仿真':>18} | {'SyncVectorEnv 批量推理':>20} | {'全张量化物理+推理 (MJX范式)':>24}")
    print("  " + "-" * 76)
    for i, n in enumerate(counts):
        print(f"  {n:6d} | {res['seq'][i]:14,.0f} FPS | {res['vec'][i]:16,.0f} FPS | {res['tensor'][i]:20,.0f} FPS")

    print(f"\n  🚀 在 N=512 并发下：仅合并策略 Batch 即提速 **{speedup_batched_nn:.1f}x**；全张量化物理+策略提速高达 **{speedup_tensor_all:.1f}x**！")

    # 双图可视化
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    axes[0].plot(counts, res["seq"], "o--", color="#e74c3c", lw=2.0, label="Per-Env Loop (Unbatched NN + CPU Sim)")
    axes[0].plot(counts, res["vec"], "s-", color="#2980b9", lw=2.2, label="Gym SyncVectorEnv (Batched NN + CPU Sim)")
    axes[0].plot(counts, res["tensor"], "^-", color="#27ae60", lw=2.6, label="Tensorized Sim + Policy (Zero-Copy Batch)")
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xticks(counts, [str(c) for c in counts])
    axes[0].set_title("End-to-End Rollout Throughput Scaling (Log-Log)", fontsize=10.8)
    axes[0].set_xlabel("Number of Parallel Environments (N_env)")
    axes[0].set_ylabel("Throughput (Environment Steps / Sec)")
    axes[0].grid(True, which="both", ls="--", alpha=0.35)
    axes[0].legend(loc="upper left", fontsize=8.4)

    speedups = [res["tensor"][i] / res["seq"][i] for i in range(len(counts))]
    bars = axes[1].bar([str(c) for c in counts], speedups, color="#8e44ad", width=0.52, alpha=0.88)
    for b, sp in zip(bars, speedups):
        axes[1].text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.4, f"{sp:.1f}x", ha="center", fontsize=9.0, fontweight="bold")
    axes[1].set_title("Speedup of Tensorized Pipeline over Naive Loop", fontsize=10.8)
    axes[1].set_xlabel("Number of Parallel Environments (N_env)")
    axes[1].set_ylabel("End-to-End Speedup Factor (x)")
    axes[1].set_ylim(0, max(speedups) * 1.18)
    axes[1].grid(True, axis="y", ls="--", alpha=0.35)

    fig.tight_layout()
    print("\n[2] 保存并行环境吞吐缩放曲线图:")
    save_fig(fig, phase=7, filename="06_vectorized_env_throughput.png")

    print("\n" + "=" * 78)
    print("📚 练习与思考题（附参考答案）")
    print("=" * 78)
    print("Q1: 在什么条件下 `gym.vector.AsyncVectorEnv`（多进程）反而会比单进程 `SyncVectorEnv` 更慢？")
    print("A1: 当单个环境的 `step()` 物理计算极轻（例如 < 0.05 ms 的轻量级刚体）而观测包含高维图像（如 224×224×3 RGB）时，")
    print("    跨进程 Pipe / 共享内存同步栅栏与内核上下文切换开销远大于多核物理加速收益，吞吐反而倒挂！")
    print("\nQ2: 在 4096 并行环境中做 PPO 时，如果把 `rollout_steps` 设成单环境时代的 `2048`，会发生什么？")
    print("A2: 单轮采样总量高达 `4096 × 2048 = 838 万步`！不仅显存瞬间爆满，而且策略要白白采样近千万步才更新一次参数；")
    print("    因此在高并发机器人 RL（如 `legged_gym`）中，`rollout_steps` 通常缩短到仅 **`16 ~ 32` 步**！")


if __name__ == "__main__":
    main()
