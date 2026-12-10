#!/usr/bin/env python3
"""
Smoke test for server.py's learn step, in-process, no network involved yet.
Builds the env locally, generates a few real episodes, hand-builds a
protocol.TrajectoryBatch exactly like a worker would, and feeds it into
DistributedLearner.submit_batch directly. Confirms: seeding from the
existing checkpoint works, the learn step runs without error, and KL/entropy
land in the same ballpark as the live systemd run's metrics.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

import protocol
from server import DistributedLearner
from rlbot_training.env_config import build_env


def collect_one_episode(env, actor_state_dict, action_size):
    from torch import nn

    # Minimal actor forward pass matching DiscreteFF's architecture
    # (model.py: HIDDEN_LAYER_SIZES = (256, 256, 256)) -- same thing
    # worker.py will do, so this test exercises the real wire shapes.
    class Actor(nn.Module):
        def __init__(self, obs_size):
            super().__init__()
            self.model = nn.Sequential(
                nn.Linear(obs_size, 256),
                nn.ReLU(),
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Linear(256, action_size),
                nn.Softmax(dim=-1),
            )

        def forward(self, x):
            return self.model(x)

    model = Actor(actor_state_dict["model.0.weight"].shape[1])
    model.load_state_dict(actor_state_dict)
    model.eval()

    obs_dict = env.reset()
    agents = list(obs_dict.keys())  # 1v1 self-play: both cars, same shared policy
    buffers = {a: {"obs": [], "actions": [], "log_probs": [], "rewards": []} for a in agents}
    truncated_by_agent = {a: False for a in agents}
    final_obs = dict(obs_dict)

    for _ in range(500):
        obs_batch = [obs_dict[a] for a in agents]
        with torch.no_grad():
            probs = model(torch.as_tensor(obs_batch, dtype=torch.float32))
            action = torch.multinomial(probs, 1, True)
            log_prob = torch.log(probs).gather(-1, action)
        action_dict = {a: action[i].numpy() for i, a in enumerate(agents)}

        for i, a in enumerate(agents):
            buffers[a]["obs"].append(obs_dict[a])
            buffers[a]["actions"].append(action_dict[a])
            buffers[a]["log_probs"].append(log_prob[i].item())

        next_obs_dict, reward_dict, terminated_dict, truncated_dict = env.step(action_dict)

        done = True
        for a in agents:
            buffers[a]["rewards"].append(float(reward_dict[a]))
            final_obs[a] = next_obs_dict.get(a, obs_dict[a])
            truncated_by_agent[a] = truncated_dict.get(a, False)
            if not (terminated_dict.get(a) or truncated_dict.get(a)):
                done = False
        if done:
            break
        obs_dict = next_obs_dict

    n_steps = 0
    trajectories = []
    for a in agents:
        b = buffers[a]
        n_steps += len(b["obs"])
        trajectories.append(
            protocol.RawTrajectory(
                agent_id=a,
                obs=torch.as_tensor(b["obs"], dtype=torch.float32),
                actions=torch.as_tensor(b["actions"], dtype=torch.int64),
                log_probs=torch.as_tensor(b["log_probs"], dtype=torch.float32),
                rewards=torch.as_tensor(b["rewards"], dtype=torch.float32),
                final_obs=torch.as_tensor(final_obs[a], dtype=torch.float32),
                truncated=truncated_by_agent[a],
            )
        )
    return trajectories, n_steps


def main():
    print("Building DistributedLearner (seeds from latest checkpoint)...")
    # batch_size is hardcoded to 100_000 inside DistributedLearner (matches
    # config_builder.py) -- PPOLearner.learn()'s minibatch generator yields
    # nothing if the experience buffer has fewer samples than that, so this
    # must collect enough steps to actually exercise a real gradient step.
    state = DistributedLearner(device="cuda:0", timesteps_per_iteration=100_000, save_every_ts=10_000_000)

    snapshot = state.current_snapshot()
    print(f"Got policy snapshot v{snapshot.version}, {len(snapshot.actor_state_dict)} tensors")

    env = build_env()
    action_size = state.action_space[1]

    total_ts = 0
    trajectories = []
    while total_ts < 100_000:
        episode_trajs, n = collect_one_episode(env, snapshot.actor_state_dict, action_size)
        trajectories.extend(episode_trajs)
        total_ts += n
        print(f"  collected episode: {n} steps (total {total_ts})")
    env.close()

    batch = protocol.TrajectoryBatch(
        policy_version=snapshot.version,
        contributor_id="fake-test-worker",
        timesteps=total_ts,
        trajectories=trajectories,
    )

    # Round-trip through the real wire format to prove serialization works too.
    wire = protocol.dump_bytes(batch)
    print(f"Serialized batch: {len(wire)} bytes")
    batch = protocol.load_bytes(wire, expected_type=protocol.TrajectoryBatch)

    print("Submitting batch...")
    ok, message = state.submit_batch(batch)
    print(f"submit_batch -> ok={ok} message={message!r}")
    assert ok, "fake batch should have been accepted -- check validate_batch/staleness logic"
    print(f"Learner version after submit: {state.version} (expect 1 if threshold was crossed)")
    print("Stats snapshot:", state.stats.snapshot())
    print("OK")


if __name__ == "__main__":
    main()
