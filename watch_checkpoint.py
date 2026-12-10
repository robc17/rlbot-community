#!/usr/bin/env python3
"""
Loads a checkpoint's actor/critic weights and plays it out in rlviser so you
can watch it on screen. This needs a display -- run it over X11 forwarding
(ssh -X) or VNC/a desktop session on the server, not a plain headless SSH
session.

    python3 watch_checkpoint.py /path/to/checkpoint/dir
    python3 watch_checkpoint.py --resume-latest
    python3 watch_checkpoint.py /path/to/checkpoint/dir --mode trick_shot --trick-shot air_dribble
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from rlbot_training.checkpoints import find_latest_checkpoint
from rlbot_training.config_builder import CHECKPOINT_SAVE_FOLDER
from rlbot_training.env_config import build_env
from rlbot_training.model import actor_critic_factory

ACTOR_CRITIC_FILE = "actor_critic.pt"
PPO_LEARNER_FOLDER = "ppo_learner"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?", help="Path to a checkpoint directory (the time_ns-named folder).")
    p.add_argument("--resume-latest", action="store_true", help="Use the most recent checkpoint instead of specifying one.")
    p.add_argument("--mode", choices=["normal", "trick_shot"], default="normal")
    p.add_argument("--trick-shot", default="air_dribble")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()
    checkpoint = args.checkpoint
    if args.resume_latest or checkpoint is None:
        checkpoint = find_latest_checkpoint(CHECKPOINT_SAVE_FOLDER)
        if checkpoint is None:
            raise SystemExit(f"No checkpoint found under {CHECKPOINT_SAVE_FOLDER}, and none was given explicitly.")
    print(f"Loading checkpoint: {checkpoint}")

    trick_shot = args.trick_shot if args.mode == "trick_shot" else None
    env = build_env(render=True, trick_shot=trick_shot)

    obs_dict = env.reset()
    agent = env.agents[0]
    obs_space = env.observation_space(agent)
    action_space = env.action_space(agent)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    actor_critic = actor_critic_factory(obs_space, action_space, torch.float32, device, None)

    state_dict = torch.load(
        os.path.join(checkpoint, PPO_LEARNER_FOLDER, ACTOR_CRITIC_FILE),
        map_location=device,
    )
    actor_critic.load_state_dict(state_dict)
    actor_critic.eval()

    for episode in range(args.episodes):
        obs_dict = env.reset()
        done = False
        while not done:
            actions = {}
            with torch.no_grad():
                for agent, obs in obs_dict.items():
                    action, _ = actor_critic.actor.get_actions([agent], [obs], deterministic=True)
                    actions[agent] = np.asarray(action, dtype=np.int64).reshape(1)
            obs_dict, reward_dict, terminated_dict, truncated_dict = env.step(actions)
            env.render()
            time.sleep(8 / 120)  # tick_skip=8 at RL's 120hz -- paces playback to real time
            done = any(terminated_dict.values()) or any(truncated_dict.values())
        print(f"Episode {episode + 1}/{args.episodes} done.")

    env.close()


if __name__ == "__main__":
    main()
