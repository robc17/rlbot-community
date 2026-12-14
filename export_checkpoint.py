#!/usr/bin/env python3
"""
SUPERSEDED for playing in real Rocket League: use build_bot_package.py, which
builds a ready-to-run RLBot v5 bot (rlbot_bot/) from a checkpoint and is
attached to every GitHub checkpoint release. The notes below predate it.

Exports a checkpoint's actor weights into a single self-contained file you
can copy to your Windows PC to run the bot in real Rocket League via RLBot.
This does NOT build a runnable RLBot bot for you -- see EXPORT_INSTRUCTIONS
below (also printed at the end) for why, and what's actually involved.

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
======================================================================
 Running this bot in real Rocket League via RLBot -- read this first
======================================================================

This file contains ONLY the actor's weights + the architecture/obs config
needed to reconstruct it. It does NOT include a working RLBot bot, and I'm
not shipping you a bot.py that pretends to be one, for a concrete reason:

  The obs/action code this bot was trained with (Float32DefaultObs +
  RepeatAction(LookupTableAction()), see rlbot_training/env_config.py) is
  RLGym v2 API. The official bridge for running RLGym bots live is
  `rlgym_compat` (pip install rlgym_compat), and I confirmed by reading its
  2.3.6 source directly that its *top-level* `rlgym_compat.GameState` /
  `Car` / `PhysicsObject` are built to be duck-type compatible with RLGym
  v2's own classes -- same properties (.forward, .up, .right, .left,
  .euler_angles, .rotation_mtx, car.physics, car.on_ground, car.has_flip,
  car.boost_amount, car.team_num, etc). That means, in principle, our exact
  Float32DefaultObs/RepeatAction(LookupTableAction()) objects should work
  UNMODIFIED against live game data fed through rlgym_compat, with no need
  to hand-port the feature extraction logic.

  BUT: the one official example (github.com/RLGym/RLGymExampleBot) is
  currently out of sync with that -- its obs/action code imports
  `from rlgym_compat import PlayerData, GameState`, and rlgym_compat 2.3.6
  no longer exports a top-level `PlayerData` (it's namespaced as
  `V1PlayerData` now, under the old v1-compat path). Copying that example
  as-is for a v2-trained bot like this one will not work. I'm telling you
  this instead of silently "fixing" it by guessing at an API I haven't
  run against live RLBot v5 myself.

  What IS confirmed by reading rlgym_compat's source (v2.3.6):
    - rlgym_compat.GameState.create_compat_game_state(field_info) builds
      the state once, from RLBot v5's FieldInfo (rlgym_compat/game_state.py).
    - state.update(packet) refreshes it every tick from RLBot v5's
      GamePacket (same file). packet/FieldInfo/PlayerInfo all come from
      the `rlbot.flat` module (RLBot v5's new flatbuffers API).
    - Car.create_compat_car(packet, player_index, tick_skip) and
      car.update(player_info, game_tick) are the per-car equivalents
      (rlgym_compat/car.py).

  What's NOT verified (so don't trust a fabricated answer for these --
  check them yourself against current RLBot v5 docs/Discord, since RLBot v5
  + rlgym_compat v2 tooling is new and still moving):
    - The exact field names on RLBot v5's outgoing ControllerState object.
      This bot's action vector is [throttle, steer, pitch, yaw, roll, jump,
      boost, handbrake] in that order (from LookupTableAction, see
      rlbot_training/state_setters... er, action_parsers/lookup_table_action.py
      in the rlgym-rocket-league package) -- map that to whatever the
      current ControllerState fields are called.
    - The full bot lifecycle boilerplate (bot.toml, how RLBot v5 discovers
      and launches a Python bot, the per-tick callback signature). Find
      RLBot's current minimal Python bot template for v5 and start there.

  Recommended path:
    1. `pip install rlgym==2.0.1 rlgym-rocket-league==2.0.1 rlgym_compat`
       in a Windows venv alongside your RLBot v5 install.
    2. Get a current minimal RLBot v5 Python bot template running and
       scoring literally any touch, to nail down the lifecycle/controller
       API first -- before wiring in this model at all.
    3. In its per-tick callback: maintain one `rlgym_compat.GameState`,
       create it once via create_compat_game_state(field_info), call
       state.update(packet) every tick.
    4. Import this file's metadata, rebuild the actor (see `rebuild_actor`
       below), and import the SAME Float32DefaultObs/RepeatAction(
       LookupTableAction()) objects used in training (copy env_config.py's
       obs_builder construction, or depend on this project's package) to
       build the obs from the compat GameState, run the actor with
       deterministic=True, and parse the action back with the same action
       parser.
    5. Map the resulting 8-element array to ControllerState using the
       order above, whatever those fields are actually called in the
       RLBot v5 API you're on.

  One gotcha already hit and fixed in this repo's own code (watch_checkpoint.py,
  rebuild_actor() below): call the actor inside `with torch.no_grad():`.
  `.eval()` alone does NOT disable autograd -- get_actions(deterministic=True)
  calls probs.cpu().numpy() internally, which raises if the tensor still
  requires grad. Don't skip this on the RLBot side either; a live bot calling
  the policy every tick without no_grad() will also leak memory building up
  an autograd graph it never needs.
======================================================================
"""


def rebuild_actor(exported: dict, device: str = "cpu"):
    """
    Reference for how to reconstruct the actor from this file's contents --
    this is the Windows-side code too, it just also runs here as a smoke
    test for the export (see main(), which calls this after saving).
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
