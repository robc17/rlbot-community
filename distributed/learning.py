"""
Playing and learning, as done on every contributor's machine.

Same PPO settings as the original central learner. The weights use the same
names as before ("actor.model.0.weight", ...), so checkpoints stay
interchangeable with rlbot_training/model.py and the released bot.
"""
import time

import numpy as np
import torch
from torch import nn

from rlbot_training.env_config import build_env, probe_obs_action_sizes

GAMMA, LAMBDA, CLIP, MAX_GRAD_NORM = 0.99, 0.95, 0.2, 0.5
UPDATES_PER_EPOCH = 10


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
    """Plays the current bot against itself in one simulated arena."""

    def __init__(self, seed: int):
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        self.env = build_env()
        self.obs = self.env.reset()

    def _fresh(self):
        return {a: ([], [], [], []) for a in self.obs}

    @torch.no_grad()
    def play(self, net: Net, seconds: float, max_timesteps: int, should_stop=lambda: False) -> list[dict]:
        trajectories, current, steps = [], self._fresh(), 0
        deadline = time.monotonic() + seconds
        while True:
            agents = list(self.obs)
            x = np.asarray([self.obs[a] for a in agents], dtype=np.float32)
            log_probs = torch.log_softmax(net.actor(torch.from_numpy(x)), dim=-1)
            actions = torch.multinomial(log_probs.exp(), 1)
            chosen = log_probs.gather(-1, actions).squeeze(-1).tolist()
            actions = actions.numpy()
            nxt, rewards, terminated, truncated = self.env.step({a: actions[i] for i, a in enumerate(agents)})
            for i, a in enumerate(agents):
                obs, act, logp, rew = current[a]
                obs.append(x[i]); act.append(int(actions[i, 0])); logp.append(chosen[i]); rew.append(float(rewards[a]))
            steps += len(agents)
            over = all(terminated[a] or truncated[a] for a in agents)
            done = steps >= max_timesteps or time.monotonic() >= deadline or should_stop()
            if over or done:
                for a in agents:
                    obs, act, logp, rew = current[a]
                    trajectories.append({
                        "obs": np.asarray(obs, np.float32), "act": np.asarray(act, np.int64),
                        "logp": np.asarray(logp, np.float32), "rew": np.asarray(rew, np.float32),
                        "final": np.asarray(nxt[a], np.float32),
                        "truncated": bool(truncated[a]) if over else True,
                    })
            self.obs = self.env.reset() if over else nxt
            if over:
                current = self._fresh()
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
    rounds; the weights are replaced by the shared bot's each time."""

    def __init__(self, net: Net):
        self.net = net
        self.optimizer = torch.optim.Adam(net.parameters(), lr=1e-3)

    def learn(self, trajectories: list[dict], return_std: float, epochs: int = 4, lr: float = 1e-3, ent_coef: float = 0.01):
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        rows = []
        for t in trajectories:
            obs = torch.from_numpy(t["obs"])
            with torch.no_grad():
                values = self.net.critic(torch.cat([obs, torch.from_numpy(t["final"])[None]])).squeeze(-1)
            v, rew = values.tolist(), (t["rew"] / return_std).tolist()
            nxt, acc, adv = (v[-1] if t["truncated"] else 0.0), 0.0, [0.0] * len(rew)
            for i in range(len(rew) - 1, -1, -1):
                acc = rew[i] + GAMMA * nxt - v[i] + GAMMA * LAMBDA * acc
                adv[i], nxt = acc, v[i]
            adv = torch.tensor(adv)
            rows.append((obs, torch.from_numpy(t["act"]), torch.from_numpy(t["logp"]), adv, adv + values[:-1]))
        obs, act, logp, adv, target = (torch.cat(c) for c in zip(*rows))
        size = max(1, len(obs) // UPDATES_PER_EPOCH)
        for _ in range(epochs):
            for idx in torch.randperm(len(obs)).split(size):
                if len(idx) < size:
                    continue
                a = adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                log_probs = torch.log_softmax(self.net.actor(obs[idx]), dim=-1)
                ratio = torch.exp(log_probs.gather(-1, act[idx, None]).squeeze(-1) - logp[idx])
                policy_loss = -torch.min(ratio * a, ratio.clamp(1 - CLIP, 1 + CLIP) * a).mean()
                entropy = -(log_probs.exp() * log_probs).sum(-1).mean()
                value_loss = nn.functional.mse_loss(self.net.critic(obs[idx]).squeeze(-1), target[idx])
                self.optimizer.zero_grad()
                (policy_loss - ent_coef * entropy + value_loss).backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), MAX_GRAD_NORM)
                self.optimizer.step()
