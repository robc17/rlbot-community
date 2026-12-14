#!/usr/bin/env python3
"""
Packages a checkpoint as a ready-to-run RLBot v5 bot (rlbot_bot/ + the
checkpoint's actor weights converted to numpy), as a zip.

    python3 build_bot_package.py                      # latest distributed checkpoint
    python3 build_bot_package.py /path/to/checkpoint -o bot.zip

Called by distributed/publish.py so every checkpoint release also carries a
playable bot. Before zipping, the numpy forward pass the bot uses is checked
against the real torch actor on random observations, so a bad export never
ships.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

from rlbot_training.checkpoints import find_latest_checkpoint
from rlbot_training.env_config import TICK_SKIP
from rlbot_training.model import HIDDEN_LAYER_SIZES, actor_critic_factory

HERE = os.path.dirname(os.path.abspath(__file__))
BOT_SOURCE = os.path.join(HERE, "rlbot_bot")
DISTRIBUTED_SAVE_FOLDER = os.path.expanduser("~/rlbot-training/distributed_checkpoints")
PACKAGE_DIR_NAME = "rlbot-community-bot"
OBS_SIZE = 92  # DefaultObs, zero_padding=1 (1v1): 52 + 20 * 2
N_ACTIONS = 90  # LookupTableAction
ACTOR_LINEAR_LAYERS = ("actor.model.0", "actor.model.2", "actor.model.4", "actor.model.6")

sys.path.insert(0, os.path.join(BOT_SOURCE, "src"))


def load_server_timesteps():
    """Total timesteps trained so far, from the learner's /stats; None if unreachable."""
    try:
        import requests

        stats = requests.get("http://localhost:8000/stats", timeout=60).json()
        return sum(e["cumulative_timesteps"] for e in stats["leaderboard"])
    except Exception:
        return None


def export_weights(checkpoint: str, out_dir: str) -> dict:
    state_dict = torch.load(
        os.path.join(checkpoint, "ppo_learner", "actor_critic.pt"), map_location="cpu"
    )
    arrays = {}
    for i, name in enumerate(ACTOR_LINEAR_LAYERS):
        arrays[f"w{i}"] = state_dict[f"{name}.weight"].numpy().astype(np.float32)
        arrays[f"b{i}"] = state_dict[f"{name}.bias"].numpy().astype(np.float32)
    assert arrays["w0"].shape[1] == OBS_SIZE, arrays["w0"].shape
    assert arrays["w3"].shape[0] == N_ACTIONS, arrays["w3"].shape
    np.savez(os.path.join(out_dir, "policy.npz"), **arrays)
    return state_dict


def verify_numpy_matches_torch(state_dict: dict, policy_path: str):
    from policy import NumpyPolicy  # rlbot_bot/src/policy.py

    actor_critic = actor_critic_factory(
        ("real", OBS_SIZE), ("discrete", N_ACTIONS), torch.float32, torch.device("cpu"), None
    )
    actor_critic.load_state_dict(state_dict)
    actor = actor_critic.actor.eval()
    policy = NumpyPolicy(policy_path)

    rng = np.random.default_rng(0)
    obs = rng.normal(0, 1, size=(256, OBS_SIZE)).astype(np.float32)
    with torch.no_grad():
        torch_probs = actor.get_output(obs).numpy()
    numpy_probs = np.stack([policy.probabilities(o) for o in obs])
    max_err = float(np.abs(torch_probs - numpy_probs).max())
    argmax_agree = float((torch_probs.argmax(1) == numpy_probs.argmax(1)).mean())
    if max_err > 1e-4 or argmax_agree < 1.0:
        raise RuntimeError(
            f"numpy policy disagrees with torch actor (max prob err {max_err:.2e}, argmax agreement {argmax_agree:.1%})"
        )
    return max_err


def build(checkpoint: str, output: str) -> str:
    with tempfile.TemporaryDirectory(prefix="rlbot-bot-build-") as tmp:
        pkg = os.path.join(tmp, PACKAGE_DIR_NAME)
        shutil.copytree(
            BOT_SOURCE, pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "venv", "tests", "policy.npz", "policy.json")
        )
        src = os.path.join(pkg, "src")
        state_dict = export_weights(checkpoint, src)
        max_err = verify_numpy_matches_torch(state_dict, os.path.join(src, "policy.npz"))

        meta = {
            "checkpoint": os.path.basename(os.path.normpath(checkpoint)),
            "built_at": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
            "tick_skip": TICK_SKIP,
            "obs_size": OBS_SIZE,
            "n_actions": N_ACTIONS,
            "hidden_layer_sizes": list(HIDDEN_LAYER_SIZES),
        }
        timesteps = load_server_timesteps()
        if timesteps is not None:
            meta["timesteps"] = timesteps
        with open(os.path.join(src, "policy.json"), "w") as f:
            json.dump(meta, f, indent=2)

        tmp_zip = output + ".tmp"
        with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for root, _, files in os.walk(pkg):
                for name in sorted(files):
                    full = os.path.join(root, name)
                    zf.write(full, os.path.relpath(full, tmp))
        os.replace(tmp_zip, output)
    print(f"Built {output} from {checkpoint} (numpy vs torch max prob error {max_err:.1e})")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", nargs="?", help="checkpoint dir (default: latest distributed checkpoint)")
    p.add_argument("-o", "--output", default="rlbot-community-bot.zip")
    args = p.parse_args()
    checkpoint = args.checkpoint or find_latest_checkpoint(DISTRIBUTED_SAVE_FOLDER)
    if checkpoint is None:
        raise SystemExit("No checkpoint found")
    build(checkpoint, args.output)


if __name__ == "__main__":
    main()
