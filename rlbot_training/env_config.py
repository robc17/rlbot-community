"""
Builds the RLGym v2 + RocketSim environment used for both training
(train.py, via rlgym-learn's env_create_function) and ad-hoc use
(smoke_test.py, benchmark.py, watch_checkpoint.py).

Everything here is 1v1, tick_skip=8 (the agent acts once every 8 physics
ticks -- ~15 actions/sec at RL's 120hz, the standard choice for public bots:
fast enough for mechanics, slow enough to keep the action space tractable).
"""
import random
from typing import Any, Literal, Optional, TypeAlias

import numpy as np
from rlgym.api import DoneCondition
from rlgym.rocket_league.api import GameState

AgentID: TypeAlias = str
ObsType: TypeAlias = np.ndarray
ActionType: TypeAlias = np.ndarray
RewardType: TypeAlias = float
StateType: TypeAlias = GameState
ObsSpaceType: TypeAlias = tuple
ActionSpaceType: TypeAlias = tuple

TICK_SKIP = 8
NO_TOUCH_TIMEOUT_SECONDS = 30
GAME_TIMEOUT_SECONDS = 300
KICKOFF_DRILL_SECONDS = 4


class KickoffDrillCondition(DoneCondition):
    """
    Ends a `fraction` of kickoff episodes KICKOFF_DRILL_SECONDS after the
    first touch. A kickoff is only ~3 seconds of an episode, so without this
    the bot gets very little practice at them.
    """

    def __init__(self, fraction: float):
        self.fraction = fraction

    def reset(self, agents, initial_state, shared_info) -> None:
        from rlbot_training.rewards import is_kickoff

        self.active = random.random() < self.fraction and is_kickoff(initial_state)
        self.touch_tick = None

    def is_done(self, agents, state, shared_info) -> dict:
        if self.active and self.touch_tick is None and any(c.ball_touches > 0 for c in state.cars.values()):
            self.touch_tick = state.tick_count
        done = self.touch_tick is not None and state.tick_count - self.touch_tick >= KICKOFF_DRILL_SECONDS * 120
        return {a: done for a in agents}


def build_env(
    render: bool = False,
    trick_shot: Optional[str] = None,
    trick_shot_frac: float = 1.0,
    kickoff_drill_frac: float = 0.0,
):
    """
    trick_shot=None: normal 1v1 training distribution (kickoffs + randomized
    states, see state_setters.build_state_mutator).
    trick_shot="air_dribble" (etc.): fine-tuning distribution mixing the named
    drill in at `trick_shot_frac` of episodes (1.0 = always the drill).
    kickoff_drill_frac: share of kickoffs cut short after the first touch, for
    extra kickoff practice (training only; 0 = every game plays out).
    render=True attaches RLViserRenderer so watch_checkpoint.py can display
    the episode; leave False for headless training/benchmarking (it has a
    meaningful per-step cost).
    """
    from rlgym.api import RLGym
    from rlgym.rocket_league import common_values
    from rlgym.rocket_league.action_parsers import LookupTableAction, RepeatAction
    from rlgym.rocket_league.done_conditions import (
        AnyCondition,
        GoalCondition,
        NoTouchTimeoutCondition,
        TimeoutCondition,
    )
    from rlgym.rocket_league.obs_builders import DefaultObs
    from rlgym.rocket_league.sim import RocketSimEngine
    from typing_extensions import override

    from rlbot_training.rewards import build_reward_fn
    from rlbot_training.state_setters import build_mixed_state_mutator, build_state_mutator

    team_size = 1
    spawn_opponents = True

    class Float32DefaultObs(DefaultObs):
        # rlgym-learn's shared-memory serde is much happier with float32 than
        # the float64 DefaultObs produces by default -- half the IPC traffic
        # per observation, no precision loss that matters for a policy net.
        @override
        def _build_obs(
            self, agent: AgentID, state: GameState, shared_info: dict
        ) -> np.ndarray:
            return super()._build_obs(agent, state, shared_info).astype(np.float32)

    action_parser = RepeatAction(LookupTableAction(), repeats=TICK_SKIP)
    termination_condition = GoalCondition()
    truncation_condition = AnyCondition(
        NoTouchTimeoutCondition(timeout_seconds=NO_TOUCH_TIMEOUT_SECONDS),
        TimeoutCondition(timeout_seconds=GAME_TIMEOUT_SECONDS),
        KickoffDrillCondition(kickoff_drill_frac),
    )

    reward_fn = build_reward_fn(trick_shot_mode=trick_shot is not None)

    obs_builder = Float32DefaultObs(
        zero_padding=team_size,
        pos_coef=np.asarray(
            [
                1 / common_values.SIDE_WALL_X,
                1 / common_values.BACK_NET_Y,
                1 / common_values.CEILING_Z,
            ]
        ),
        ang_coef=1 / np.pi,
        lin_vel_coef=1 / common_values.CAR_MAX_SPEED,
        ang_vel_coef=1 / common_values.CAR_MAX_ANG_VEL,
        boost_coef=1 / 100.0,
    )

    if trick_shot is not None:
        state_mutator = build_mixed_state_mutator(team_size, spawn_opponents, trick_shot, trick_shot_frac)
    else:
        state_mutator = build_state_mutator(team_size, spawn_opponents)

    renderer = None
    if render:
        from rlgym.rocket_league.rlviser import RLViserRenderer
        renderer = RLViserRenderer()

    return RLGym(
        state_mutator=state_mutator,
        obs_builder=obs_builder,
        action_parser=action_parser,
        reward_fn=reward_fn,
        termination_cond=termination_condition,
        truncation_cond=truncation_condition,
        transition_engine=RocketSimEngine(),
        renderer=renderer,
    )


def make_env_create_function(trick_shot: Optional[str] = None, trick_shot_frac: float = 1.0):
    """
    rlgym-learn spawns env worker processes and needs a zero-arg, picklable
    callable to build the env in each one. functools.partial over a
    module-level function (build_env, above) satisfies that; a closure/lambda
    would not survive pickling under the spawn start method.
    """
    import functools

    return functools.partial(build_env, render=False, trick_shot=trick_shot, trick_shot_frac=trick_shot_frac)


def probe_obs_action_sizes() -> tuple[int, int]:
    """
    Builds a throwaway env to measure the obs vector length and the number of
    discrete actions LookupTableAction exposes, so train.py/benchmark.py can
    configure rlgym-learn's static shared-memory serde without hardcoding
    those numbers (they depend on zero_padding/team_size and the action
    parser, both of which live here).
    """
    env = build_env()
    try:
        env.reset()
        agent = env.agents[0]
        obs_space = env.observation_space(agent)
        action_space = env.action_space(agent)
        return obs_space[1], action_space[1]
    finally:
        env.close()
