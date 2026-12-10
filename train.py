#!/usr/bin/env python3
"""
Main training entrypoint. See README.md for the full walkthrough; short version:

    # fresh run, normal 1v1 play, the n_proc the benchmark says is best:
    python3 train.py --n-proc 32

    # resume whatever was training before (crash/reboot recovery -- this is
    # what the systemd service always passes):
    python3 train.py --n-proc 32 --resume latest

    # fine-tune a specific checkpoint on the air dribble drill:
    python3 train.py --n-proc 32 --resume /path/to/checkpoint \
        --mode trick_shot --trick-shot air_dribble --trick-shot-frac 0.5 \
        --run-name rlbot-air-dribble

--n-proc has no default on purpose: it should come from benchmark.py's
results for this machine, not a guess baked into the script.
"""
import argparse
import os
import sys

# Must be set before numpy/torch get imported in worker processes, or every
# env worker's numpy will try to grab all 40 threads and they'll fight each
# other for cache instead of doing useful work.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rlbot_training.checkpoints import find_latest_checkpoint
from rlbot_training.config_builder import CHECKPOINT_SAVE_FOLDER, build_config
from rlbot_training.env_config import make_env_create_function
from rlbot_training.model import actor_critic_factory, optimizers_factory


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-proc", type=int, required=True, help="Number of parallel env worker processes.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--mode", choices=["normal", "trick_shot"], default="normal")
    p.add_argument("--trick-shot", default="air_dribble", help="Which drill (only used with --mode trick_shot).")
    p.add_argument("--trick-shot-frac", type=float, default=1.0,
                    help="Fraction of episodes using the drill vs. normal play (only used with --mode trick_shot).")
    p.add_argument("--timestep-limit", type=int, default=10_000_000_000,
                    help="Training stops after this many env steps. Default is effectively 'run forever'.")
    p.add_argument("--timesteps-per-iteration", type=int, default=50_000)
    p.add_argument("--save-every-ts", type=int, default=1_000_000)
    p.add_argument("--n-checkpoints-to-keep", type=int, default=10)
    p.add_argument("--run-name", default="rlbot-1v1")
    p.add_argument("--random-seed", type=int, default=123)
    p.add_argument("--resume", default=None,
                    help="'latest' to resume the most recent checkpoint under ~/rlbot-training/checkpoints, "
                         "an explicit checkpoint folder path, or omit to start fresh.")
    p.add_argument("--wandb-mode", choices=["online", "offline", "disabled"], default="offline")
    p.add_argument("--wandb-project", default="rlbot-training")
    return p.parse_args()


def resolve_checkpoint_load_folder(resume: str | None) -> str | None:
    if resume is None:
        return None
    if resume == "latest":
        found = find_latest_checkpoint(CHECKPOINT_SAVE_FOLDER)
        if found is None:
            print(f"--resume latest: no checkpoint found under {CHECKPOINT_SAVE_FOLDER}, starting fresh.")
            return None
        print(f"--resume latest: resuming from {found}")
        return found
    if not os.path.isdir(resume):
        raise SystemExit(f"--resume path does not exist: {resume}")
    return resume


def build_metrics_logger_and_config(wandb_mode: str, wandb_project: str, run_name: str):
    from rlgym_learn_algos.ppo import PPOMetricsLogger

    if wandb_mode == "disabled":
        return PPOMetricsLogger(), None

    # wandb's offline mode writes runs to ./wandb locally with no network
    # calls and no account needed; `wandb sync` can upload them later if
    # ever wanted. This is set via the documented WANDB_MODE env var rather
    # than guessing at Settings() kwargs.
    os.environ["WANDB_MODE"] = wandb_mode

    from rlgym_learn_algos.logging.wandb import (
        WandbMetricsLogger,
        WandbMetricsLoggerConfigModel,
        ppo_additional_derived_config_factory,
    )

    metrics_logger = WandbMetricsLogger(PPOMetricsLogger(), ppo_additional_derived_config_factory)
    metrics_logger_config = WandbMetricsLoggerConfigModel(
        inner_metrics_logger_config=None,
        project=wandb_project,
        group=run_name,
    )
    return metrics_logger, metrics_logger_config


def main():
    args = parse_args()
    checkpoint_load_folder = resolve_checkpoint_load_folder(args.resume)
    trick_shot = args.trick_shot if args.mode == "trick_shot" else None

    metrics_logger, metrics_logger_config = build_metrics_logger_and_config(
        args.wandb_mode, args.wandb_project, args.run_name
    )

    config = build_config(
        n_proc=args.n_proc,
        timestep_limit=args.timestep_limit,
        timesteps_per_iteration=args.timesteps_per_iteration,
        save_every_ts=args.save_every_ts,
        n_checkpoints_to_keep=args.n_checkpoints_to_keep,
        checkpoint_load_folder=checkpoint_load_folder,
        device=args.device,
        metrics_logger_config=metrics_logger_config,
        run_name=args.run_name,
        random_seed=args.random_seed,
    )

    from rlgym_learn import LearningCoordinator
    from rlgym_learn_algos.ppo import GAETrajectoryProcessor, NumpyExperienceBuffer, PPOAgentController

    agent_controller = PPOAgentController(
        actor_critic_factory=actor_critic_factory,
        optimizers_factory=optimizers_factory,
        experience_buffer=NumpyExperienceBuffer(GAETrajectoryProcessor()),
        metrics_logger=metrics_logger,
    )

    coordinator = LearningCoordinator(
        env_create_function=make_env_create_function(trick_shot=trick_shot, trick_shot_frac=args.trick_shot_frac),
        agent_controller=agent_controller,
        config=config,
    )
    coordinator.start()


if __name__ == "__main__":
    main()
