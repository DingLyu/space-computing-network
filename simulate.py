#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
低轨算力星座：任务级仿真与四类调度算法比较。

算法：
1. Local-EDF
2. Greedy-Offload
3. GNN-MAPPO
4. DG-MAPPO

DG-MAPPO：
- 图策略网络；
- 集中式价值网络；
- 动作条件化图神经ODE；
- 双模型分歧门控的参考动作预测特征；
- PPO仅使用真实环境轨迹更新。

注意：
- 这是抽象资源/连接窗口仿真，不是高保真轨道或热控仿真。
- 所有结果必须通过实际运行产生。
"""

import os
import json
import math
import random
import argparse
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


# ---------------------- 配置与工具 ----------------------

@dataclass
class Config:
    n: int = 12
    train_horizon: int = 64
    eval_arrival_horizon: int = 128
    max_deadline: int = 18
    epochs: int = 150
    seeds: int = 5
    test_episodes: int = 10

    hidden: int = 64
    lr: float = 3e-4
    model_lr: float = 1e-3
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    ppo_epochs: int = 4
    minibatch: int = 32

    model_steps: int = 12
    model_batch: int = 64
    replay_size: int = 20000
    forecast_scale: float = 0.01
    model_warmup: int = 5

    out: str = "results1"


OBS_DIM = 14

# 需要学习预测的内生状态索引
DYN_IDX = [0, 1, 2, 3, 4, 5, 6, 13]

METHODS = [
    "Local-EDF",
    "Greedy-Offload",
    "GNN-MAPPO",
    "DG-MAPPO",
]

COLORS = {
    "Local-EDF": "#7f7f7f",
    "Greedy-Offload": "#e69f00",
    "GNN-MAPPO": "#0072b2",
    "DG-MAPPO": "#d55e00",
}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def tensor(x, dtype=torch.float32):
    return torch.as_tensor(x, dtype=dtype)


def normalized_adj(adj):
    return adj / adj.sum(-1, keepdim=True).clamp_min(1.0)


# ---------------------- 任务级仿真环境 ----------------------

class LEOEnv:
    """
    时间槽长度为1 s。

    一个任务具有：
    - 原始数据；
    - 计算工作量；
    - 结果数据；
    - 截止时间。

    状态：
    raw       未开始计算，可卸载；
    run       已开始计算，不允许迁移执行状态；
    result    已计算完成，等待结果交付；
    fly_raw   原始数据传输中；
    fly_result结果传输中。

    星间传输占用一个时间槽。
    同一任务始终只存在于一个状态，避免重复计数。
    """

    def __init__(self, cfg, seed, rate, arrival_horizon, total_horizon):
        self.cfg = cfg
        self.n = cfg.n
        self.rng = np.random.default_rng(seed)
        self.rate = float(rate)
        self.arrival_horizon = arrival_horizon
        self.total_horizon = total_horizon
        self.t = 0

        # 归一化计算资源；量纲可理解为Gcycle/s
        self.cap = np.linspace(0.85, 1.55, self.n)
        self.battery = np.full(self.n, 8.0)
        self.temp = np.full(self.n, 0.25)

        self.jobs = []
        self.uid = 0
        self.arrived = 0
        self.completed = 0
        self.expired = 0
        self.delays = []
        self.energy = 0.0

        self._release()

    def adjacency(self):
        """周期变化的环形+弦连接抽象图，包含自环。"""
        n = self.n
        a = np.eye(n, dtype=np.float32)
        shift = 2 + (self.t // 8) % max(1, n // 2 - 1)

        for i in range(n):
            for d in [1, -1, shift, -shift]:
                j = (i + d) % n
                a[i, j] = 1.0
                a[j, i] = 1.0
        return a

    def ground_mask(self, t=None):
        """周期移动的地面可见窗口。"""
        if t is None:
            t = self.t
        width = max(1, self.n // 4)
        return ((np.arange(self.n) + t // 4) % self.n) < width

    def next_ground(self):
        out = np.zeros(self.n, dtype=np.float32)
        for i in range(self.n):
            for dt in range(4 * self.n + 1):
                if self.ground_mask(self.t + dt)[i]:
                    out[i] = dt / (4.0 * self.n)
                    break
        return out

    def _release(self):
        if self.t >= self.arrival_horizon:
            return

        # 热点随时间移动，但总期望负载保持一致
        phase = 2.0 * np.pi * np.arange(self.n) / self.n
        hot = 1.0 + 0.55 * np.sin(phase - self.t / 15.0)

        for i in range(self.n):
            count = self.rng.poisson(self.rate * hot[i])
            for _ in range(count):
                data = float(self.rng.uniform(0.5, 1.5))
                density = float(self.rng.uniform(1.0, 2.4))
                work = data * density
                deadline = int(self.rng.integers(
                    8, self.cfg.max_deadline + 1
                ))

                self.jobs.append({
                    "id": self.uid,
                    "node": i,
                    "dest": i,
                    "born": self.t,
                    "deadline": self.t + deadline,
                    "data": data,
                    "work": work,
                    "remain": work,
                    "result": data * float(
                        self.rng.uniform(0.08, 0.25)
                    ),
                    "status": "raw",
                    "eta": -1,
                })
                self.uid += 1
                self.arrived += 1

    def observation(self):
        x = np.zeros((self.n, OBS_DIM), dtype=np.float32)

        x[:, 4] = 1.0
        x[:, 5] = self.battery / 10.0
        x[:, 6] = self.temp
        x[:, 7] = self.cap / 2.0
        x[:, 8] = self.ground_mask().astype(np.float32)
        x[:, 9] = self.next_ground()

        phase = 2.0 * np.pi * self.t / (4.0 * self.n)
        x[:, 10] = np.sin(phase)
        x[:, 11] = np.cos(phase)
        x[:, 12] = self.rate

        slack = [[] for _ in range(self.n)]

        for j in self.jobs:
            st = j["status"]

            if st.startswith("fly"):
                x[j["dest"], 13] += j["data"] / 4.0
                continue

            i = j["node"]
            s = max(0, j["deadline"] - self.t)
            slack[i].append(s)

            if st in ("raw", "run"):
                x[i, 0] += j["data"] / 8.0
                x[i, 1] += j["remain"] / 12.0

            if st == "result":
                x[i, 2] += j["result"] / 2.0

            if s <= 3:
                x[i, 3] += 0.25

        for i in range(self.n):
            if slack[i]:
                x[i, 4] = min(slack[i]) / self.cfg.max_deadline

        return x, self.adjacency()

    def _local(self, node, states):
        return sorted(
            [
                j for j in self.jobs
                if j["node"] == node and j["status"] in states
            ],
            key=lambda z: (z["deadline"], z["born"], z["id"])
        )

    def step(self, action):
        """
        action[:,0]：CPU档位 0/1/2 -> 0.4/0.7/1.0
        action[:,1]：星间转发目标节点，自己表示不转发
        action[:,2]：原始数据/结果数据带宽分配模式

        通信与计算采用确定性安全映射：
        - 链路不可用时禁止发送；
        - 开始计算的任务禁止迁移；
        - 通信必须满足带宽和剩余电量；
        - 温度过高时计算能力降额。
        """
        action = np.asarray(action, dtype=np.int64)
        adj = self.adjacency()
        ground = self.ground_mask()

        done_ids = set()
        step_completed = 0
        step_energy = np.zeros(self.n)

        # 1. 太阳能补充：抽象周期模型
        sun = 0.5 + 0.5 * np.sin(
            2.0 * np.pi * self.t / 40.0
            + 2.0 * np.pi * np.arange(self.n) / self.n
        )
        self.battery = np.minimum(
            10.0, self.battery + 0.10 * sun
        )

        # 2. EDF计算
        levels = [0.4, 0.7, 1.0]

        for i in range(self.n):
            requested = self.cap[i] * levels[action[i, 0]]
            thermal_factor = 1.0 if self.temp[i] < 0.8 else 0.5
            f = requested * thermal_factor

            # 电量不足时进一步限频
            available = max(self.battery[i] - 0.02, 0.0)
            f_energy = (available / 0.08) ** (1.0 / 3.0)
            f = min(f, f_energy)

            compute_budget = f

            for j in self._local(i, ("raw", "run")):
                if compute_budget <= 1e-12:
                    break

                served = min(j["remain"], compute_budget)
                if served > 0:
                    j["status"] = "run"

                j["remain"] -= served
                compute_budget -= served

                if j["remain"] <= 1e-9:
                    j["remain"] = 0.0
                    j["status"] = "result"

            # 本实现允许空闲资源产生档位相关功耗；
            # 这是模型假设，而非具体硬件功耗结论
            power = min(
                self.battery[i], 0.02 + 0.08 * f ** 3
            )
            self.battery[i] -= power
            step_energy[i] += power

            # 归一化温度代理模型
            self.temp[i] = np.clip(
                0.90 * self.temp[i] + 0.055 * f ** 3,
                0.0, 1.2
            )

        def consume_radio_energy(i, size):
            e = 0.005 + 0.02 * size
            if self.battery[i] + 1e-12 < e:
                return False
            self.battery[i] -= e
            step_energy[i] += e
            return True

        # 3. 每节点共享无线电预算
        for i in range(self.n):
            capacity = 2.4

            # 地面可见时优先交付本地已完成结果
            if ground[i]:
                for j in self._local(i, ("result",)):
                    size = j["result"]
                    if size <= capacity and consume_radio_energy(i, size):
                        capacity -= size
                        done_ids.add(j["id"])
                        step_completed += 1
                        self.completed += 1
                        self.delays.append(
                            self.t + 1 - j["born"]
                        )

            dest = int(action[i, 1])

            if dest == i or adj[i, dest] == 0:
                continue

            raw_fraction = [0.75, 0.50, 0.25][action[i, 2]]
            budgets = {
                "raw": capacity * raw_fraction,
                "result": capacity * (1.0 - raw_fraction),
            }

            for state in ("result", "raw"):
                for j in self._local(i, (state,)):
                    if j["id"] in done_ids:
                        continue

                    # 仅未开始计算的原始任务允许迁移
                    size = (
                        j["result"] if state == "result"
                        else j["data"]
                    )

                    if (
                        size <= budgets[state]
                        and consume_radio_energy(i, size)
                    ):
                        budgets[state] -= size
                        j["status"] = (
                            "fly_result" if state == "result"
                            else "fly_raw"
                        )
                        j["dest"] = dest
                        j["eta"] = self.t + 1

        self.jobs = [
            j for j in self.jobs if j["id"] not in done_ids
        ]

        # 4. 时间推进，传输完成
        self.t += 1

        for j in self.jobs:
            if j["status"].startswith("fly") and j["eta"] <= self.t:
                old = j["status"]
                j["node"] = j["dest"]
                j["status"] = (
                    "result" if old == "fly_result" else "raw"
                )

        # 5. 截止期事件
        survivors = []
        step_expired = 0

        for j in self.jobs:
            if j["deadline"] <= self.t:
                self.expired += 1
                step_expired += 1
            else:
                survivors.append(j)

        self.jobs = survivors

        self.energy += float(step_energy.sum())

        # 6. 新任务到达
        self._release()

        # 任务账本一致性检查
        assert self.arrived == (
            self.completed + self.expired + len(self.jobs)
        )
        assert np.all(self.battery >= -1e-8)

        # 全局合作奖励，按节点数归一化
        reward = (
            2.0 * step_completed
            - 2.0 * step_expired
            - 0.02 * len(self.jobs)
            - 0.15 * step_energy.sum()
        ) / self.n

        obs, adj_next = self.observation()
        terminal = self.t >= self.total_horizon

        return obs, adj_next, float(reward), terminal

    def metrics(self):
        return {
            "arrival": self.arrived,
            "completed": self.completed,
            "expired": self.expired,
            "active": len(self.jobs),
            "completion": self.completed / max(1, self.arrived),
            "p95_delay": (
                float(np.percentile(self.delays, 95))
                if self.delays else np.nan
            ),
            "energy_per_completed": (
                self.energy / self.completed
                if self.completed else np.nan
            ),
            "total_energy": self.energy,
        }


# ---------------------- 图策略和集中式价值网络 ----------------------

class GraphEncoder(nn.Module):
    def __init__(self, input_dim, hidden):
        super().__init__()
        self.fc = nn.Linear(input_dim, hidden)
        self.msg1 = nn.Linear(2 * hidden, hidden)
        self.msg2 = nn.Linear(2 * hidden, hidden)

    def forward(self, x, adj):
        a = normalized_adj(adj)
        h = torch.tanh(self.fc(x))
        h = torch.tanh(self.msg1(torch.cat([h, a @ h], dim=-1)))
        h = torch.tanh(self.msg2(torch.cat([h, a @ h], dim=-1)))
        return h


class ActorCritic(nn.Module):
    def __init__(self, input_dim, hidden):
        super().__init__()
        self.enc = GraphEncoder(input_dim, hidden)

        self.cpu_head = nn.Linear(hidden, 3)
        self.mix_head = nn.Linear(hidden, 3)

        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.target_bias = nn.Linear(hidden, 1)

        self.value = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1)
        )
        self.hidden = hidden

    def distributions(self, x, adj):
        h = self.enc(x, adj)

        cpu = Categorical(logits=self.cpu_head(h))
        mix = Categorical(logits=self.mix_head(h))

        q = self.query(h)
        k = self.key(h)
        route_logits = q @ k.transpose(-1, -2)
        route_logits = route_logits / math.sqrt(self.hidden)
        route_logits = (
            route_logits
            + self.target_bias(h).transpose(-1, -2)
        )
        route_logits = route_logits.masked_fill(
            adj <= 0, -1e9
        )
        route = Categorical(logits=route_logits)

        pooled = torch.cat(
            [h.mean(dim=1), h.max(dim=1).values], dim=-1
        )
        value = self.value(pooled).squeeze(-1)

        return cpu, route, mix, value

    def act(self, x, adj, deterministic=False):
        cpu, route, mix, value = self.distributions(x, adj)
        distributions = [cpu, route, mix]

        if deterministic:
            parts = [d.logits.argmax(-1) for d in distributions]
        else:
            parts = [d.sample() for d in distributions]

        action = torch.stack(parts, dim=-1)
        logp = sum(
            d.log_prob(a)
            for d, a in zip(distributions, parts)
        )
        entropy = sum(d.entropy() for d in distributions)

        return action, logp, entropy, value

    def evaluate(self, x, adj, action):
        cpu, route, mix, value = self.distributions(x, adj)
        ds = [cpu, route, mix]

        logp = sum(
            d.log_prob(action[..., k])
            for k, d in enumerate(ds)
        )
        entropy = sum(d.entropy() for d in ds)
        return logp, entropy, value


# ---------------------- 动作条件化图神经ODE ----------------------

def action_features(x, action):
    """
    显式编码控制输入：
    CPU档位、带宽模式、自环标记、
    目标节点地面窗口、目标计算负载、目标下次窗口。
    """
    batch, n, _ = x.shape
    target = action[..., 1]

    target_x = torch.gather(
        x, 1,
        target.unsqueeze(-1).expand(-1, -1, x.shape[-1])
    )

    self_index = torch.arange(n, device=x.device)[None, :]

    return torch.stack([
        action[..., 0].float() / 2.0,
        action[..., 2].float() / 2.0,
        (target == self_index).float(),
        target_x[..., 8],
        target_x[..., 1],
        target_x[..., 9],
    ], dim=-1)


class ControlledGraphODE(nn.Module):
    """
    图神经ODE的固定步长显式Euler实现。
    每个调度槽内部执行两个子步。

    学习的是聚合观测的一步演化，不宣称聚合观测严格Markov，
    也不宣称该模型自动满足业务守恒。
    守恒由仿真环境任务账本保证。
    """

    def __init__(self, hidden):
        super().__init__()
        self.enc = nn.Linear(OBS_DIM, hidden)
        self.control = nn.Linear(6, hidden)

        self.vector_field = nn.Sequential(
            nn.Linear(3 * hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh()
        )
        self.decoder = nn.Linear(hidden, len(DYN_IDX))

    def forward(self, x, adj, action):
        a = normalized_adj(adj)
        h = torch.tanh(self.enc(x))
        u = torch.tanh(self.control(action_features(x, action)))

        # 两个Euler子步，归一化槽长度为1
        for _ in range(2):
            dh = self.vector_field(
                torch.cat([h, a @ h, u], dim=-1)
            )
            h = h + 0.5 * dh

        return x[..., DYN_IDX] + 0.2 * self.decoder(h)


class DynamicsEnsemble:
    def __init__(self, cfg):
        self.cfg = cfg
        self.models = [
            ControlledGraphODE(cfg.hidden)
            for _ in range(2)
        ]
        self.opts = [
            torch.optim.Adam(m.parameters(), lr=cfg.model_lr)
            for m in self.models
        ]
        self.replay = []

    def add(self, x, adj, action, next_x):
        self.replay.append((
            x.copy(), adj.copy(),
            action.copy(), next_x.copy()
        ))
        if len(self.replay) > self.cfg.replay_size:
            self.replay = self.replay[-self.cfg.replay_size:]

    def update(self):
        if len(self.replay) < 16:
            return np.nan

        losses = []

        for model, optimizer in zip(self.models, self.opts):
            model.train()

            for _ in range(self.cfg.model_steps):
                ids = np.random.randint(
                    0, len(self.replay),
                    size=min(self.cfg.model_batch, len(self.replay))
                )
                batch = [self.replay[i] for i in ids]

                x = tensor(np.stack([b[0] for b in batch]))
                a = tensor(np.stack([b[1] for b in batch]))
                u = tensor(
                    np.stack([b[2] for b in batch]),
                    torch.long
                )
                y = tensor(np.stack([b[3] for b in batch]))

                pred = model(x, a, u)
                loss = F.mse_loss(pred, y[..., DYN_IDX])

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(loss.item())

        return float(np.mean(losses))

    @torch.no_grad()
    def forecast_feature(self, x, adj, enabled=True):
        if not enabled:
            return np.zeros(
                (x.shape[0], len(DYN_IDX)), dtype=np.float32
            )

        tx = tensor(x[None, ...])
        ta = tensor(adj[None, ...])

        # 已知参考动作：满档计算、不进行星间转发、均分模式
        ref = np.zeros((1, x.shape[0], 3), dtype=np.int64)
        ref[..., 0] = 2
        ref[..., 1] = np.arange(x.shape[0])
        ref[..., 2] = 1
        ref = tensor(ref, torch.long)

        predictions = []
        for model in self.models:
            model.eval()
            predictions.append(model(tx, ta, ref))

        stack = torch.stack(predictions, dim=0)
        mean = stack.mean(0)
        var = stack.var(0, unbiased=False).mean(
            -1, keepdim=True
        )

        # 集成分歧仅作为启发式可信度，不是严格误差上界
        confidence = torch.exp(
            -var / self.cfg.forecast_scale
        )

        feature = confidence * (
            mean - tx[..., DYN_IDX]
        )
        feature = feature.clamp(-2.0, 2.0)

        return feature[0].cpu().numpy()


# ---------------------- 启发式基线 ----------------------

def heuristic_action(env, method):
    x, adj = env.observation()
    n = env.n

    action = np.zeros((n, 3), dtype=np.int64)
    action[:, 0] = 2
    action[:, 1] = np.arange(n)
    action[:, 2] = 1

    if method == "Local-EDF":
        return action

    for i in range(n):
        candidates = np.where(adj[i] > 0)[0]

        raw_work = x[i, 1] * 12.0
        result_data = x[i, 2] * 2.0

        if result_data > 0:
            score = (
                x[candidates, 9]
                - 0.5 * x[candidates, 8]
                + 0.02 * x[candidates, 2]
            )
            action[i, 1] = candidates[np.argmin(score)]
            action[i, 2] = 2

        elif raw_work > 1.5 * env.cap[i]:
            score = (
                x[candidates, 1] * 12.0
                / np.maximum(env.cap[candidates], 1e-6)
                + 0.5 * (candidates != i)
            )
            action[i, 1] = candidates[np.argmin(score)]
            action[i, 2] = 0

    return action


# ---------------------- PPO训练 ----------------------

def augment(x, adj, dynamics, enabled):
    if dynamics is None:
        return x
    feature = dynamics.forecast_feature(x, adj, enabled)
    return np.concatenate([x, feature], axis=-1)


def train_agent(cfg, method, seed):
    seed_all(seed)

    use_dynamics = method == "DG-MAPPO"
    input_dim = OBS_DIM + (len(DYN_IDX) if use_dynamics else 0)

    agent = ActorCritic(input_dim, cfg.hidden)
    optimizer = torch.optim.Adam(agent.parameters(), lr=cfg.lr)

    dynamics = DynamicsEnsemble(cfg) if use_dynamics else None
    logs = []

    for epoch in range(cfg.epochs):
        # 两种学习算法使用相同种子派生规则和相同负载分布
        episode_seed = 100000 + 1009 * seed + epoch
        rate_rng = np.random.default_rng(episode_seed)
        rate = float(rate_rng.uniform(0.15, 0.60))

        env = LEOEnv(
            cfg, episode_seed, rate,
            cfg.train_horizon, cfg.train_horizon
        )

        xs, ads, actions = [], [], []
        logps, vals, rewards = [], [], []

        x, adj = env.observation()
        forecasting_on = epoch >= cfg.model_warmup

        for _ in range(cfg.train_horizon):
            z = augment(x, adj, dynamics, forecasting_on)

            with torch.no_grad():
                ac, lp, _, value = agent.act(
                    tensor(z[None, ...]),
                    tensor(adj[None, ...]),
                    deterministic=False
                )

            ac_np = ac[0].numpy()

            next_x, next_adj, reward, terminal = env.step(ac_np)

            xs.append(z)
            ads.append(adj)
            actions.append(ac_np)
            logps.append(lp[0].numpy())
            vals.append(float(value.item()))
            rewards.append(reward)

            if dynamics is not None:
                dynamics.add(x, adj, ac_np, next_x)

            x, adj = next_x, next_adj

            if terminal:
                break

        # 固定长度训练episode视为截断，价值函数进行bootstrap。
        # 因此不把尚未结束任务强制记为失败。
        z_last = augment(x, adj, dynamics, forecasting_on)
        with torch.no_grad():
            _, _, _, v_last = agent.distributions(
                tensor(z_last[None, ...]),
                tensor(adj[None, ...])
            )

        next_value = float(v_last.item())
        advantages = np.zeros(len(rewards), dtype=np.float32)
        gae = 0.0

        for t in reversed(range(len(rewards))):
            delta = (
                rewards[t]
                + cfg.gamma * next_value
                - vals[t]
            )
            gae = (
                delta
                + cfg.gamma * cfg.gae_lambda * gae
            )
            advantages[t] = gae
            next_value = vals[t]

        returns = advantages + np.asarray(vals, dtype=np.float32)
        advantages = (
            advantages - advantages.mean()
        ) / (advantages.std() + 1e-8)

        bx = tensor(np.stack(xs))
        ba = tensor(np.stack(ads))
        bu = tensor(np.stack(actions), torch.long)
        old_logp = tensor(np.stack(logps))
        advantage = tensor(advantages)
        target = tensor(returns)

        T = len(rewards)

        for _ in range(cfg.ppo_epochs):
            order = np.random.permutation(T)

            for start in range(0, T, cfg.minibatch):
                ids = order[start:start + cfg.minibatch]

                new_logp, entropy, value = agent.evaluate(
                    bx[ids], ba[ids], bu[ids]
                )

                ratio = torch.exp(new_logp - old_logp[ids])
                adv = advantage[ids, None]

                s1 = ratio * adv
                s2 = torch.clamp(
                    ratio, 1.0 - cfg.clip, 1.0 + cfg.clip
                ) * adv

                policy_loss = -torch.minimum(s1, s2).mean()
                value_loss = F.mse_loss(value, target[ids])

                loss = (
                    policy_loss
                    + cfg.value_coef * value_loss
                    - cfg.entropy_coef * entropy.mean()
                )

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        # PPO更新结束后再更新动力学模型。
        # 单个PPO批次中的预测特征保持不变。
        model_loss = (
            dynamics.update() if dynamics is not None else np.nan
        )

        logs.append({
            "method": method,
            "seed": seed,
            "epoch": epoch,
            "return": float(np.sum(rewards)),
            "model_loss": model_loss,
            "train_rate": rate,
        })

        if epoch % 20 == 0 or epoch == cfg.epochs - 1:
            print(
                f"{method:12s} seed={seed} "
                f"epoch={epoch:4d} "
                f"return={np.sum(rewards):8.3f} "
                f"model_mse={model_loss:.6f}"
            )

    agent.eval()
    return agent, dynamics, logs


# ---------------------- 测试与输出 ----------------------

@torch.no_grad()
def evaluate(cfg, method, seed, agent=None, dynamics=None):
    rows = []

    for rate in [0.15, 0.30, 0.45, 0.60]:
        for episode in range(cfg.test_episodes):
            # 所有算法采用配对测试场景
            test_seed = (
                900000
                + seed * 10000
                + int(rate * 100) * 100
                + episode
            )

            total_horizon = (
                cfg.eval_arrival_horizon
                + cfg.max_deadline + 2
            )

            env = LEOEnv(
                cfg, test_seed, rate,
                cfg.eval_arrival_horizon,
                total_horizon
            )

            while env.t < total_horizon:
                x, adj = env.observation()

                if agent is None:
                    action = heuristic_action(env, method)
                else:
                    z = augment(x, adj, dynamics, True)
                    ac, _, _, _ = agent.act(
                        tensor(z[None, ...]),
                        tensor(adj[None, ...]),
                        deterministic=True
                    )
                    action = ac[0].numpy()

                env.step(action)

            m = env.metrics()

            # 停止到达后已预留最大截止时间，所有任务应有结局
            assert m["active"] == 0
            assert m["arrival"] == m["completed"] + m["expired"]

            rows.append({
                "method": method,
                "seed": seed,
                "episode": episode,
                "rate": rate,
                **m
            })

    return rows


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan
    mean = float(values.mean())
    if len(values) < 2:
        return mean, 0.0
    ci = 1.96 * values.std(ddof=1) / math.sqrt(len(values))
    return mean, float(ci)


def save_outputs(cfg, evaluation, training):
    out = cfg.out
    os.makedirs(out, exist_ok=True)

    evaluation.to_csv(
        os.path.join(out, "evaluation.csv"), index=False
    )
    training.to_csv(
        os.path.join(out, "training.csv"), index=False
    )

    # 先对同一个训练种子的测试episode求平均，
    # 再对训练种子统计区间，避免将episode当作独立训练重复
    per_seed = evaluation.groupby(
        ["method", "rate", "seed"], as_index=False
    )[
        ["completion", "p95_delay", "energy_per_completed"]
    ].mean()

    summary_rows = []

    for (method, rate), group in per_seed.groupby(
        ["method", "rate"]
    ):
        row = {"method": method, "rate": rate}
        for metric in [
            "completion", "p95_delay", "energy_per_completed"
        ]:
            mean, ci = mean_ci(group[metric].to_numpy())
            row[metric] = mean
            row[metric + "_ci"] = ci
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        os.path.join(out, "summary.csv"), index=False
    )

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "savefig.bbox": "tight",
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))

    settings = [
        ("completion", "On-time completion ratio"),
        ("p95_delay", "P95 delay of completed tasks (s)"),
        ("energy_per_completed", "Energy per completed task (unit)"),
    ]

    for ax, (metric, ylabel) in zip(axes, settings):
        for method in METHODS:
            s = summary[summary.method == method].sort_values("rate")
            ax.errorbar(
                s["rate"], s[metric],
                yerr=s[metric + "_ci"],
                marker="o", capsize=3,
                color=COLORS[method],
                label=method,
            )

        ax.set_xlabel("Mean arrival rate (task/node/slot)")
        ax.set_ylabel(ylabel)

    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "performance.pdf"))
    fig.savefig(
        os.path.join(out, "performance.png"), dpi=220
    )
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.7))

    for method in ["GNN-MAPPO", "DG-MAPPO"]:
        part = training[training.method == method]
        pivot = part.pivot(
            index="epoch", columns="seed", values="return"
        ).sort_index()

        # 仅用于可视化，不改变原始数据
        smooth = pivot.rolling(10, min_periods=1).mean()
        mean = smooth.mean(axis=1)
        std = smooth.std(axis=1).fillna(0.0)

        axes[0].plot(
            mean.index, mean.values,
            color=COLORS[method], label=method
        )
        axes[0].fill_between(
            mean.index,
            (mean - std).values,
            (mean + std).values,
            alpha=0.15, color=COLORS[method]
        )

    axes[0].set_xlabel("Training episode")
    axes[0].set_ylabel("Smoothed episode return")
    axes[0].legend()

    model = training[
        training.method == "DG-MAPPO"
    ].groupby("epoch")["model_loss"].mean()

    axes[1].plot(
        model.index, model.values,
        color=COLORS["DG-MAPPO"]
    )
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Training episode")
    axes[1].set_ylabel("Dynamics training MSE")
    fig.tight_layout()

    fig.savefig(os.path.join(out, "learning.pdf"))
    fig.savefig(os.path.join(out, "learning.png"), dpi=220)
    plt.close(fig)

    def fmt(mean, ci, scale=1.0):
        if not np.isfinite(mean):
            return "--"
        return (
            f"${mean * scale:.2f}"
            f"\\pm {ci * scale:.2f}$"
        )

    lines = [
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"到达率 & 方法 & 按期完成率/\% & P95时延/s & 单位完成能耗 \\",
        r"\midrule",
    ]

    for rate in sorted(summary.rate.unique()):
        for method in METHODS:
            r = summary[
                (summary.rate == rate)
                & (summary.method == method)
            ].iloc[0]

            lines.append(
                f"{rate:.2f} & {method} & "
                + fmt(
                    r["completion"],
                    r["completion_ci"], 100.0
                )
                + " & "
                + fmt(r["p95_delay"], r["p95_delay_ci"])
                + " & "
                + fmt(
                    r["energy_per_completed"],
                    r["energy_per_completed_ci"]
                )
                + r" \\"
            )
        lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}"]

    with open(
        os.path.join(out, "results_table.tex"),
        "w", encoding="utf-8"
    ) as f:
        f.write("\n".join(lines))

    with open(
        os.path.join(out, "config.json"),
        "w", encoding="utf-8"
    ) as f:
        json.dump(asdict(cfg), f, ensure_ascii=False, indent=2)

    print("\nGenerated files:")
    for name in [
        "evaluation.csv", "training.csv", "summary.csv",
        "results_table.tex",
        "performance.pdf", "performance.png",
        "learning.pdf", "learning.png", "config.json"
    ]:
        print(" ", os.path.join(out, name))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--test-episodes", type=int, default=10)
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--out", type=str, default="results1")
    args = parser.parse_args()

    if args.n < 4:
        raise ValueError("n必须不小于4")

    cfg = Config(
        epochs=args.epochs,
        seeds=args.seeds,
        test_episodes=args.test_episodes,
        n=args.n,
        out=args.out
    )

    # 小图CPU训练通常无需大量线程
    torch.set_num_threads(1)
    os.makedirs(cfg.out, exist_ok=True)

    evaluation_rows = []
    training_rows = []

    for seed in range(cfg.seeds):
        for method in ["Local-EDF", "Greedy-Offload"]:
            evaluation_rows.extend(
                evaluate(cfg, method, seed)
            )

        for method in ["GNN-MAPPO", "DG-MAPPO"]:
            agent, dynamics, logs = train_agent(
                cfg, method, seed
            )
            training_rows.extend(logs)

            evaluation_rows.extend(
                evaluate(
                    cfg, method, seed,
                    agent=agent, dynamics=dynamics
                )
            )

            checkpoint = {
                "agent": agent.state_dict(),
                "config": asdict(cfg),
                "method": method,
                "seed": seed,
            }
            if dynamics is not None:
                checkpoint["dynamics"] = [
                    m.state_dict() for m in dynamics.models
                ]

            torch.save(
                checkpoint,
                os.path.join(
                    cfg.out,
                    f"{method}_seed{seed}.pt"
                )
            )

    save_outputs(
        cfg,
        pd.DataFrame(evaluation_rows),
        pd.DataFrame(training_rows)
    )


if __name__ == "__main__":
    main()
