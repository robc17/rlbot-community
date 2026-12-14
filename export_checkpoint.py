#!/usr/bin/env python3
"""
Exports a checkpoint's actor weights plus the obs/action config needed to
rebuild the network, as one self-contained .pt file (for your own analysis
or experiments).

To PLAY against the bot in real Rocket League, you don't need this: use
CSBot.zip from the latest GitHub release, or build it yourself from any
checkpoint with build_bot_package.py (see rlbot_bot/README.md).

    python3 export_checkpoint.py /path/to/checkpoint/dir -o exported_policy.pt
    python3 export_checkpoint.py --resume-latest -o exported_policy.pt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch

from rlbot_training.checkpoints import find_latest_checkpoint
from rlbot_training.config_builder import CHECKPOINT_SAVE_FOLDER
from rlbot_training.env_config import TICK_SKIP, probe_obs_action_sizes
from rlbot_training.model import HIDDEN_LAYER_SIZES, actor_critic_factory

ACTOR_CRITIC_FILE = "actor_critic.pt"
PPO_LEARNER_FOLDER = "ppo_learner"

EXPORT_INSTRUCTIONS = """
Contents: actor_critic_state_dict, obs_size, action_size, hidden_layer_sizes,
tick_skip, action_vector_order, obs_builder_config, source_checkpoint.
Rebuild the actor with rebuild_actor() in this file.

To play against the bot in real Rocket League, use CSBot.zip from the latest
release instead (or: python3 build_bot_package.py <checkpoint> -o CSBot.zip).
"""


def rebuild_actor(exported: dict, device: str = "cpu"):
    """
    Reference for how to reconstruct the actor from this file's contents --
    this also runs here as a smoke test for the export (see main(), which
    calls this after saving).
    """
    import torch as _torch

    actor_critic = actor_critic_factory(
        ("discrete", exported["obs_size"]),
        ("discrete", exported["action_size"]),
        _torch.float32,
        _torch.device(device),
        None,
    )
    actor_critic.load_state_dict(exported["actor_critic_state_dict"])
    actor_critic.eval()
    return actor_critic.actor


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?")
    p.add_argument("--resume-latest", action="store_true")
    p.add_argument("-o", "--output", default="exported_policy.pt")
    return p.parse_args()


def main():
    args = parse_args()
    checkpoint = args.checkpoint
    if args.resume_latest or checkpoint is None:
        checkpoint = find_latest_checkpoint(CHECKPOINT_SAVE_FOLDER)
        if checkpoint is None:
            raise SystemExit(f"No checkpoint found under {CHECKPOINT_SAVE_FOLDER}, and none was given explicitly.")

    obs_size, action_size = probe_obs_action_sizes()
    state_dict = torch.load(
        os.path.join(checkpoint, PPO_LEARNER_FOLDER, ACTOR_CRITIC_FILE),
        map_location="cpu",
    )

    exported = {
        "actor_critic_state_dict": state_dict,
        "obs_size": obs_size,
        "action_size": action_size,
        "hidden_layer_sizes": HIDDEN_LAYER_SIZES,
        "tick_skip": TICK_SKIP,
        "action_vector_order": ["throttle", "steer", "pitch", "yaw", "roll", "jump", "boost", "handbrake"],
        "obs_builder_config": {
            "zero_padding": 1,
            "pos_coef_desc": "1/SIDE_WALL_X, 1/BACK_NET_Y, 1/CEILING_Z",
            "ang_coef": 1 / 3.14159265,
            "lin_vel_coef_desc": "1/CAR_MAX_SPEED",
            "ang_vel_coef_desc": "1/CAR_MAX_ANG_VEL",
            "boost_coef": 1 / 100.0,
        },
        "source_checkpoint": checkpoint,
    }
    torch.save(exported, args.output)

    # Smoke-test the export immediately -- rebuild the actor from what we
    # just wrote and confirm it loads and runs a forward pass.
    reloaded = torch.load(args.output, map_location="cpu")
    actor = rebuild_actor(reloaded)
    import numpy as np
    dummy_obs = np.zeros(obs_size, dtype=np.float32)
    with torch.no_grad():
        action, _ = actor.get_actions(["dummy"], [dummy_obs], deterministic=True)
    print(f"Export OK: {args.output} (obs_size={obs_size}, action_size={action_size}); "
          f"reload+forward-pass smoke test produced action {action}.")
    print(EXPORT_INSTRUCTIONS)


if __name__ == "__main__":
    main()
