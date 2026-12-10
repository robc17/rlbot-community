"""
Helpers for finding checkpoints on disk.

rlgym-learn's on-disk layout (not configurable, so we just know it):
    <agent_controller_save_folder>/<run_name><run_suffix>/<time_ns>/...
Each run gets its own subfolder (run_name + run_suffix, run_suffix defaults
to "-<time_ns the run started>"), and each checkpoint within a run is a
subfolder named by the nanosecond timestamp it was saved at.
"""
import os
from typing import Optional


def find_latest_checkpoint(save_folder: str) -> Optional[str]:
    """
    Returns the path to the most recently saved checkpoint anywhere under
    `save_folder` (across all runs), or None if there isn't one yet. This is
    what --resume latest uses, so training can pick back up after a crash or
    reboot without the operator having to go find the path by hand.
    """
    if not os.path.isdir(save_folder):
        return None

    run_dirs = [
        os.path.join(save_folder, d)
        for d in os.listdir(save_folder)
        if os.path.isdir(os.path.join(save_folder, d))
    ]
    if not run_dirs:
        return None

    latest_checkpoint = None
    latest_ts = -1
    for run_dir in run_dirs:
        for name in os.listdir(run_dir):
            checkpoint_dir = os.path.join(run_dir, name)
            if not os.path.isdir(checkpoint_dir):
                continue
            try:
                ts = int(name)
            except ValueError:
                continue
            if ts > latest_ts:
                latest_ts = ts
                latest_checkpoint = checkpoint_dir

    return latest_checkpoint
