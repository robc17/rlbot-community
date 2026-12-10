"""
State mutators (RLGym's term for "state setters"): control what the game
state looks like at the start of each episode.

`build_state_mutator()` is what the main 1v1 training config uses: real
kickoffs most of the time, with some fully-randomized ball-in-play states
mixed in so the agent doesn't only ever learn from a kickoff position.

`AIR_DRIBBLE_MUTATOR` is the first trick-shot scenario (see rewards.py's
trick_shot_mode and train.py's --mode flag) -- disabled by default, wired up
so adding the next trick (ceiling shot, etc.) is "write a mutator like this
one and add it to TRICK_SHOT_MUTATORS".
"""
from typing import Any, Dict

import numpy as np
from rlgym.api import StateMutator
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import BALL_RADIUS, ORANGE_TEAM
from rlgym.rocket_league.state_mutators import (
    FixedTeamSizeMutator,
    KickoffMutator,
    MutatorSequence,
)
from rlgym_tools.rocket_league.state_mutators.random_physics_mutator import (
    RandomPhysicsMutator,
)
from rlgym_tools.rocket_league.state_mutators.weighted_sample_mutator import (
    WeightedSampleMutator,
)

# Rough half-height of a car's hitbox resting on its wheels (Octane-ish).
# This is intentionally approximate -- use watch_checkpoint.py to see where
# the ball actually lands relative to the roof and adjust if it's landing
# inside the car or floating noticeably above it.
APPROX_CAR_ROOF_HEIGHT = 110.0


class AirDribbleSetupMutator(StateMutator[GameState]):
    """
    Places the ball resting on the first car's roof with matching forward
    velocity, so an episode starts mid-air-dribble instead of requiring the
    agent to already know how to pop the ball up there. The second car
    (opponent, if present) is parked out of the way near its own goal so it
    doesn't immediately interfere with the drill.

    Must be applied AFTER a team-size mutator (needs state.cars populated).
    """

    def __init__(self, car_speed: float = 1000.0):
        self.car_speed = car_speed

    def apply(self, state: GameState, shared_info: Dict[str, Any]) -> None:
        cars = list(state.cars.values())
        hero = cars[0]

        hero.physics.position = np.array([0.0, -2000.0, 17.0], dtype=np.float32)
        hero.physics.euler_angles = np.array([0.0, np.pi / 2, 0.0], dtype=np.float32)
        hero.physics.linear_velocity = np.array([self.car_speed, 0.0, 0.0], dtype=np.float32)
        hero.physics.angular_velocity = np.zeros(3, dtype=np.float32)
        hero.boost_amount = 100.0

        state.ball.position = hero.physics.position + np.array(
            [0.0, 0.0, APPROX_CAR_ROOF_HEIGHT + BALL_RADIUS], dtype=np.float32
        )
        state.ball.linear_velocity = hero.physics.linear_velocity.copy()
        state.ball.angular_velocity = np.zeros(3, dtype=np.float32)

        if len(cars) > 1:
            opponent = cars[1]
            sign = 1.0 if opponent.team_num == ORANGE_TEAM else -1.0
            opponent.physics.position = np.array([3000.0, sign * 4000.0, 17.0], dtype=np.float32)
            opponent.physics.euler_angles = np.array([0.0, -np.pi / 2 * sign, 0.0], dtype=np.float32)
            opponent.physics.linear_velocity = np.zeros(3, dtype=np.float32)
            opponent.physics.angular_velocity = np.zeros(3, dtype=np.float32)
            opponent.boost_amount = 100.0


# Name -> mutator, for anything train.py's --mode flag should be able to pick.
# Add new trick-shot drills here (e.g. "ceiling_shot": CeilingShotSetupMutator()).
TRICK_SHOT_MUTATORS = {
    "air_dribble": AirDribbleSetupMutator(),
}


def build_state_mutator(team_size: int, spawn_opponents: bool, trick_shot: str | None = None) -> MutatorSequence:
    """
    trick_shot=None (default): normal training distribution --
    70% real kickoffs, 30% fully randomized ball-in-play states (so the agent
    also learns from mid-game-like situations, not just kickoffs).

    trick_shot="air_dribble" (etc.): replaces the kickoff/random mix with the
    named trick-shot drill every episode. Intended for fine-tuning a general
    checkpoint, mixed with normal play -- see train.py's --trick-shot-frac.
    """
    blue_size = team_size
    orange_size = team_size if spawn_opponents else 0
    team_size_mutator = FixedTeamSizeMutator(blue_size=blue_size, orange_size=orange_size)

    if trick_shot is not None:
        return MutatorSequence(team_size_mutator, TRICK_SHOT_MUTATORS[trick_shot])

    normal_play_mutator = WeightedSampleMutator.from_zipped(
        (KickoffMutator(), 0.7),
        (RandomPhysicsMutator(), 0.3),
    )
    return MutatorSequence(team_size_mutator, normal_play_mutator)


def build_mixed_state_mutator(team_size: int, spawn_opponents: bool, trick_shot: str, trick_shot_frac: float):
    """
    Fine-tuning mix: `trick_shot_frac` of episodes start from the named
    trick-shot drill, the rest start from normal kickoff/random play -- so a
    general checkpoint can learn the trick without forgetting normal play.
    """
    blue_size = team_size
    orange_size = team_size if spawn_opponents else 0
    team_size_mutator = FixedTeamSizeMutator(blue_size=blue_size, orange_size=orange_size)

    mixed = WeightedSampleMutator.from_zipped(
        (TRICK_SHOT_MUTATORS[trick_shot], trick_shot_frac),
        (KickoffMutator(), (1 - trick_shot_frac) * 0.7),
        (RandomPhysicsMutator(), (1 - trick_shot_frac) * 0.3),
    )
    return MutatorSequence(team_size_mutator, mixed)
