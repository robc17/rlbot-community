"""
Builds the LearningCoordinatorConfigModel shared by train.py, smoke_test.py
and benchmark.py, so the three scripts can't drift apart on what "the
training config" actually means -- they differ only in n_proc, timestep
limits, checkpointing and logging.
"""
import os
from typing import Optional

import numpy as np
from rlgym_learn import (
    BaseConfigModel,
    LearningCoordinatorConfigModel,
    ProcessConfigModel,
    SerdeTypesModel,
)
from rlgym_learn.pyany_serde import NumpySerdeConfig, PyAnySerdeType
from rlgym_learn_algos.ppo import (
    ExperienceBufferConfigModel,
    GAETrajectoryProcessorConfigModel,
    PPOAgentControllerConfigModel,
    PPOLearnerConfigModel,
)

from rlbot_training.env_config import probe_obs_action_sizes

CHECKPOINT_SAVE_FOLDER = os.path.expanduser("~/rlbot-training/checkpoints")


def build_serde_types(obs_size: int) -> SerdeTypesModel:
    return SerdeTypesModel(
        agent_id_serde_type=PyAnySerdeType.STRING(),
        obs_serde_type=PyAnySerdeType.NUMPY(
            np.float32,
            config=NumpySerdeConfig.STATIC(shape=(obs_size,), allocation_pool_warning_size=None),
        ),
        action_serde_type=PyAnySerdeType.NUMPY(
            np.int64,
            config=NumpySerdeConfig.STATIC(shape=(1,), allocation_pool_warning_size=None),
        ),
        reward_serde_type=PyAnySerdeType.FLOAT(),
        obs_space_serde_type=PyAnySerdeType.TUPLE((PyAnySerdeType.STRING(), PyAnySerdeType.INT())),
        action_space_serde_type=PyAnySerdeType.TUPLE((PyAnySerdeType.STRING(), PyAnySerdeType.INT())),
    )


def build_config(
    n_proc: int,
    timestep_limit: int,
    timesteps_per_iteration: int = 50_000,
    save_every_ts: int = 1_000_000,
    n_checkpoints_to_keep: int = 10,
    checkpoint_load_folder: Optional[str] = None,
    device: str = "cuda:0",
    metrics_logger_config=None,
    run_name: str = "rlgym-learn-run",
    random_seed: int = 123,
    render: bool = False,
    save_folder: str = CHECKPOINT_SAVE_FOLDER,
) -> LearningCoordinatorConfigModel:
    obs_size, action_size = probe_obs_action_sizes()

    # EXPERIMENT (started 2026-12-08, bud): mean KL divergence had been flat
    # at ~0.004-0.005 for the entire run with no instability (no entropy
    # collapse, no crashes) while episodic return growth decelerated hard
    # (~0.46 return/1M steps in the first 150M steps -> ~0.04/1M by 1.16B
    # steps). That's stability budget going unused. Also the GPU sits at
    # ~5% util/420MB VRAM (collection ~2.1s vs. consumption ~0.57s per
    # iteration per journalctl) -- n_epochs=2 was leaving most of that idle
    # GPU time on the table instead of squeezing more gradient steps out of
    # already-collected (CPU-expensive) data. Bumped lr 3e-4->1e-3 and
    # n_epochs 2->4 to use more of both. If KL spikes unstably or entropy
    # collapses, revert to the backed-up config_builder.py.bak-2026-12-08.
    learner_config = PPOLearnerConfigModel(
        n_epochs=4,
        batch_size=100_000,
        n_minibatches=4,
        ent_coef=0.01,
        clip_range=0.2,
        optimizer_named_parameter_group_kwargs={
            "actor": {"lr": 1e-3},
            "critic": {"lr": 1e-3},
        },
        device=device,
    )
    experience_buffer_config = ExperienceBufferConfigModel(
        max_size=200_000,
        trajectory_processor_config=GAETrajectoryProcessorConfigModel(
            gamma=0.99,
            lmbda=0.95,
            standardize_rewards=True,
        ),
        device="cpu",
    )
    agent_controller_config = PPOAgentControllerConfigModel(
        timesteps_per_iteration=timesteps_per_iteration,
        save_every_ts=save_every_ts,
        checkpoint_load_folder=checkpoint_load_folder,
        n_checkpoints_to_keep=n_checkpoints_to_keep,
        random_seed=random_seed,
        run_name=run_name,
        learner_config=learner_config,
        experience_buffer_config=experience_buffer_config,
        metrics_logger_config=metrics_logger_config,
    )

    return LearningCoordinatorConfigModel(
        process_config=ProcessConfigModel(n_proc=n_proc, render=render),
        base_config=BaseConfigModel(
            serde_types=build_serde_types(obs_size),
            timestep_limit=timestep_limit,
        ),
        agent_controller_config=agent_controller_config,
        agent_controller_save_folder=save_folder,
    )
