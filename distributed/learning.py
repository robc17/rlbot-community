"""
Playing and learning, as done on every contributor's machine.

Same PPO settings as the original central learner. The weights use the same
names as before ("actor.model.0.weight", ...), so checkpoints stay
interchangeable with rlbot_training/model.py and the released bot.
"""
import copy
import os
import time

import numpy as np
import torch
from torch import nn

from rlbot_training.env_config import build_env, probe_obs_action_sizes

GAMMA, LAMBDA, CLIP, MAX_GRAD_NORM = 0.99, 0.95, 0.2, 0.5
UPDATES_PER_EPOCH = 10
KICKOFF_DRILL_FRAC = 0.3

# Learning runs on the GPU when this torch build can see one (the
# rlbot-worker-gpu image started with `--gpus all`); playing always stays on
# the CPU. RLBOT_DEVICE=cpu forces the CPU.
DEVICE = torch.device("cuda" if os.environ.get("RLBOT_DEVICE", "") != "cpu" and torch.cuda.is_available() else "cpu")


def device_name() -> str:
    return torch.cuda.get_device_name(DEVICE) if DEVICE.type == "cuda" else "CPU"


class _Mlp(nn.Module):
    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        layers, prev = [], n_in
        for size in (256, 256, 256):
            layers += [nn.Linear(prev, size), nn.ReLU()]
            prev = size
        self.model = nn.Sequential(*layers, nn.Linear(prev, n_out))

    def forward(self, x):
        return self.model(x)


class Net(nn.Module):
    def __init__(self, obs_size: int, action_size: int):
        super().__init__()
        self.actor, self.critic = _Mlp(obs_size, action_size), _Mlp(obs_size, 1)


def new_net() -> Net:
    return Net(*probe_obs_action_sizes())


class Player:
    """Plays the current bot against itself in `arenas` simulated arenas at
    once. Every car in every arena gets its move from one network call: one
    call per car costs ~120 us, while 32 cars in one call cost ~15 us each."""

    def __init__(self, seed: int, arenas: int = 1):
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        self.envs = [build_env(kickoff_drill_frac=KICKOFF_DRILL_FRAC) for _ in range(arenas)]
        self.obs = [env.reset() for env in self.envs]

    @staticmethod
    def _fresh(obs: dict) -> dict:
        return {a: ([], [], [], []) for a in obs}

    @torch.no_grad()
    def play(self, net: Net, seconds: float, max_timesteps: int, should_stop=lambda: False) -> list[dict]:
        trajectories, steps = [], 0
        current = [self._fresh(o) for o in self.obs]
        deadline = time.monotonic() + seconds
        while True:
            cars = [(k, a) for k, o in enumerate(self.obs) for a in o]
            x = np.asarray([self.obs[k][a] for k, a in cars], dtype=np.float32)
            log_probs = torch.log_softmax(net.actor(torch.from_numpy(x)), dim=-1)
            actions = torch.multinomial(log_probs.exp(), 1)
            chosen = log_probs.gather(-1, actions).squeeze(-1).tolist()
            actions = actions.numpy()
            by_arena = [{} for _ in self.envs]
            for i, (k, a) in enumerate(cars):
                by_arena[k][a] = i
            steps += len(cars)
            done = steps >= max_timesteps or time.monotonic() >= deadline or should_stop()
            for k, env in enumerate(self.envs):
                idx = by_arena[k]
                nxt, rewards, terminated, truncated = env.step({a: actions[i] for a, i in idx.items()})
                for a, i in idx.items():
                    obs, act, logp, rew = current[k][a]
                    obs.append(x[i]); act.append(int(actions[i, 0])); logp.append(chosen[i]); rew.append(float(rewards[a]))
                over = all(terminated[a] or truncated[a] for a in idx)
                if over or done:
                    for a in idx:
                        obs, act, logp, rew = current[k][a]
                        trajectories.append({
                            "obs": np.asarray(obs, np.float32), "act": np.asarray(act, np.int64),
                            "logp": np.asarray(logp, np.float32), "rew": np.asarray(rew, np.float32),
                            "final": np.asarray(nxt[a], np.float32),
                            "truncated": bool(truncated[a]) if over else True,
                        })
                self.obs[k] = env.reset() if over else nxt
                if over:
                    current[k] = self._fresh(self.obs[k])
            if done:
                return trajectories


def return_stats(trajectories: list[dict]) -> tuple[int, float]:
    """Count and standard deviation of the discounted returns."""
    returns = []
    for t in trajectories:
        acc = 0.0
        for r in t["rew"][::-1].tolist():
            acc = r + GAMMA * acc
            returns.append(acc)
    return len(returns), float(np.std(returns))


class Learner:
    """PPO on this machine's own matches. Optimizer state stays here between
    rounds; the weights are replaced by the shared bot's each time.

    `net` stays on the CPU, where the players and the round loop use it. On a
    GPU, learning trains a copy kept on the GPU and writes the result back."""

    def __init__(self, net: Net):
        self.net = net
        self.train_net = net if DEVICE.type == "cpu" else copy.deepcopy(net).to(DEVICE)
        self.optimizer = torch.optim.Adam(self.train_net.parameters(), lr=1e-3)

    def learn(self, trajectories: list[dict], return_std: float, epochs: int = 4, lr: float = 1e-3, ent_coef: float = 0.01):
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        net = self.train_net
        if net is not self.net:
            net.load_state_dict(self.net.state_dict())
        rows = []
        for t in trajectories:
            obs = torch.from_numpy(t["obs"]).to(DEVICE)
            with torch.no_grad():
                values = net.critic(torch.cat([obs, torch.from_numpy(t["final"]).to(DEVICE)[None]])).squeeze(-1)
            v, rew = values.tolist(), (t["rew"] / return_std).tolist()
            nxt, acc, adv = (v[-1] if t["truncated"] else 0.0), 0.0, [0.0] * len(rew)
            for i in range(len(rew) - 1, -1, -1):
                acc = rew[i] + GAMMA * nxt - v[i] + GAMMA * LAMBDA * acc
                adv[i], nxt = acc, v[i]
            adv = torch.tensor(adv, device=DEVICE)
            rows.append((obs, torch.from_numpy(t["act"]).to(DEVICE), torch.from_numpy(t["logp"]).to(DEVICE),
                         adv, adv + values[:-1]))
        obs, act, logp, adv, target = (torch.cat(c) for c in zip(*rows))
        size = max(1, len(obs) // UPDATES_PER_EPOCH)
        for _ in range(epochs):
            for idx in torch.randperm(len(obs), device=DEVICE).split(size):
                if len(idx) < size:
                    continue
                a = adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                log_probs = torch.log_softmax(net.actor(obs[idx]), dim=-1)
                ratio = torch.exp(log_probs.gather(-1, act[idx, None]).squeeze(-1) - logp[idx])
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
                entropy = -(log_probs.exp() * log_probs).sum(-1).mean()
                value_loss = nn.functional.mse_loss(net.critic(obs[idx]).squeeze(-1), target[idx])
                self.optimizer.zero_grad()
                (policy_loss - ent_coef * entropy + value_loss).backward()
                nn.utils.clip_grad_norm_(net.parameters(), MAX_GRAD_NORM)
                self.optimizer.step()
        if net is not self.net:
            self.net.load_state_dict(net.state_dict())  # copies back to the CPU
