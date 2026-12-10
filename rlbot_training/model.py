"""
Actor/critic network + optimizer factories, shared by train.py, smoke_test.py
and benchmark.py so the model shape can't silently drift between them.
"""
from typing import cast

from pydantic import JsonValue
from rlgym_learn_algos.ppo import (
    ActorCritic,
    BasicCritic,
    DiscreteFF,
    SeparateActorCritic,
    log_actor_critic_parameter_counts,
)
from torch import device as _device
from torch import dtype as _dtype
from torch.optim import Adam, Optimizer

# Three 256-wide hidden layers is the standard starting point for 1v1 public
# bots (e.g. Nexto/Necto-derived work) -- big enough to represent real
# mechanics, small enough to keep inference cheap when running 32+ env
# workers against one GPU.
HIDDEN_LAYER_SIZES = (256, 256, 256)


def actor_critic_factory(
    obs_space: tuple,
    action_space: tuple,
    dtype: _dtype,
    device: _device,
    agent_controller: str | None,
) -> ActorCritic:
    actor = DiscreteFF(obs_space[1], action_space[1], HIDDEN_LAYER_SIZES, dtype, device)
    critic = BasicCritic(obs_space[1], HIDDEN_LAYER_SIZES, dtype, device)
    log_actor_critic_parameter_counts(actor, critic, agent_controller)
    return SeparateActorCritic(actor, critic)


def optimizers_factory(
    actor_critic: ActorCritic,
    optimizer_named_parameter_group_kwargs: dict,
    agent_controller: str | None,
) -> list[Optimizer]:
    actor_critic = cast(SeparateActorCritic, actor_critic)
    actor_optimizer = Adam(
        actor_critic.actor.parameters(),
        **cast(dict, optimizer_named_parameter_group_kwargs["actor"]),
    )
    critic_optimizer = Adam(
        actor_critic.critic.parameters(),
        **cast(dict, optimizer_named_parameter_group_kwargs["critic"]),
    )
    return [actor_optimizer, critic_optimizer]
