#!/usr/bin/env python3
"""
STEP 1: short end-to-end proof that env + RocketSim + PPO + GPU all actually
work together, then stops. Does not touch the real checkpoints folder (uses
a scratch folder instead) and does not use wandb (pure console output).

Also reused as benchmark.py's worker process: --n-proc/--timestep-limit let
the benchmark sweep configurations without duplicating this setup.

    python3 smoke_test.py                       # default: 8 workers, 20k steps
    python3 smoke_test.py --n-proc 32 --timestep-limit 300000
"""
import argparse
import os
import sys
import tempfile

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rlbot_training.config_builder import build_config
from rlbot_training.env_config import make_env_create_function
from rlbot_training.model import actor_critic_factory, optimizers_factory


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-proc", type=int, default=8)
    p.add_argument("--timestep-limit", type=int, default=20_000)
    p.add_argument("--timesteps-per-iteration", type=int, default=10_000)
    p.add_argument("--device", default="cuda:0")
    return p.parse_args()


def main():
    args = parse_args()

    from rlgym_learn import LearningCoordinator
    from rlgym_learn_algos.ppo import GAETrajectoryProcessor, NumpyExperienceBuffer, PPOAgentController, PPOMetricsLogger

    with tempfile.TemporaryDirectory(prefix="rlbot-smoke-") as scratch_folder:
        config = build_config(
            n_proc=args.n_proc,
            timestep_limit=args.timestep_limit,
            timesteps_per_iteration=min(args.timesteps_per_iteration, args.timestep_limit),
            save_every_ts=args.timestep_limit + 1,  # effectively never checkpoint during a smoke test
            device=args.device,
            metrics_logger_config=None,
            save_folder=scratch_folder,
        )

        agent_controller = PPOAgentController(
            actor_critic_factory=actor_critic_factory,
            optimizers_factory=optimizers_factory,
            experience_buffer=NumpyExperienceBuffer(GAETrajectoryProcessor()),
            metrics_logger=PPOMetricsLogger(),
        )

        coordinator = LearningCoordinator(
            env_create_function=make_env_create_function(),
            agent_controller=agent_controller,
            config=config,
        )
        coordinator.start()

    print(f"\nSmoke test complete: {args.n_proc} workers collected {args.timestep_limit} timesteps without error.")


if __name__ == "__main__":
    main()
