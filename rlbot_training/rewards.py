"""
Reward functions for the 1v1 general-purpose bot, plus trick-shot-specific
rewards reused from rlgym-tools for the (currently disabled) air dribble
fine-tuning scenario.

Every component going into CombinedReward is commented with what it pushes
the agent to do, so weights can be retuned without having to re-derive the
logic. Weights are in the scale of "fraction of a goal" (GoalReward=1 after
its own internal weighting below), which is the convention used by most
public RLGym bots -- it keeps all the shaping rewards small relative to
actually scoring.
"""
from typing import Any, Dict, List

import numpy as np
from rlgym.api import AgentID, RewardFunction
from rlgym.rocket_league.api import GameState
from rlgym.rocket_league.common_values import (
    BALL_MAX_SPEED,
    BLUE_GOAL_BACK,
    BLUE_TEAM,
    CAR_MAX_SPEED,
    ORANGE_GOAL_BACK,
    TICKS_PER_SECOND,
)
from rlgym.rocket_league.reward_functions import (
    CombinedReward,
    GoalReward,
    TouchReward,
)
from rlgym_tools.rocket_league.reward_functions.aerial_distance_reward import (
    AerialDistanceReward,
)
from rlgym_tools.rocket_league.reward_functions.flip_reset_reward import (
    FlipResetReward,
)

BLUE_GOAL_BACK_NP = np.array(BLUE_GOAL_BACK, dtype=np.float32)
ORANGE_GOAL_BACK_NP = np.array(ORANGE_GOAL_BACK, dtype=np.float32)


class VelocityBallToGoalReward(RewardFunction[AgentID, GameState, float]):
    """
    Rewards the ball moving toward the AGENT'S opponent's goal, scaled by how
    fast it's moving (dot product of ball velocity with the unit vector from
    ball to opponent's goal, normalized by the ball's max speed).

    This is the main "did something useful happen to the ball" signal -- it
    pays out continuously (not just on goals) so the agent gets a gradient
    toward "push the ball net-ward" long before it is capable of scoring.
    """

    def reset(
        self,
        agents: List[AgentID],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        pass

    def get_rewards(
        self,
        agents: List[AgentID],
        state: GameState,
        is_terminated: Dict[AgentID, bool],
        is_truncated: Dict[AgentID, bool],
        shared_info: Dict[str, Any],
    ) -> Dict[AgentID, float]:
        rewards = {}
        ball = state.ball
        for agent in agents:
            team = state.cars[agent].team_num
            target = ORANGE_GOAL_BACK_NP if team == BLUE_TEAM else BLUE_GOAL_BACK_NP
            ball_to_goal = target - ball.position
            ball_to_goal = ball_to_goal / (np.linalg.norm(ball_to_goal) + 1e-8)
            rewards[agent] = float(np.dot(ball_to_goal, ball.linear_velocity) / BALL_MAX_SPEED)
        return rewards


class VelocityPlayerToBallReward(RewardFunction[AgentID, GameState, float]):
    """
    Rewards the car moving toward the ball (dot product of car velocity with
    the unit vector from car to ball, normalized by the car's max speed).

    Without this, an agent that never touches the ball has no gradient
    telling it to approach -- GoalReward/TouchReward are both zero for a car
    sitting still across the field. This is the "go play the game" reward.
    """

    def reset(
        self,
        agents: List[AgentID],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        pass

    def get_rewards(
        self,
        agents: List[AgentID],
        state: GameState,
        is_terminated: Dict[AgentID, bool],
        is_truncated: Dict[AgentID, bool],
        shared_info: Dict[str, Any],
    ) -> Dict[AgentID, float]:
        rewards = {}
        ball = state.ball
        for agent in agents:
            car = state.cars[agent].physics
            car_to_ball = ball.position - car.position
            car_to_ball = car_to_ball / (np.linalg.norm(car_to_ball) + 1e-8)
            rewards[agent] = float(np.dot(car_to_ball, car.linear_velocity) / CAR_MAX_SPEED)
        return rewards


class FaceBallReward(RewardFunction[AgentID, GameState, float]):
    """
    Rewards the car facing the ball (cosine similarity between the car's
    forward vector and the direction from car to ball). Range [-1, 1].

    Cars can only accelerate forward and aim their hits along their forward
    axis, so without this an agent can "approach" the ball while facing
    sideways/backward and never learn to actually challenge it.
    """

    def reset(
        self,
        agents: List[AgentID],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        pass

    def get_rewards(
        self,
        agents: List[AgentID],
        state: GameState,
        is_terminated: Dict[AgentID, bool],
        is_truncated: Dict[AgentID, bool],
        shared_info: Dict[str, Any],
    ) -> Dict[AgentID, float]:
        rewards = {}
        ball = state.ball
        for agent in agents:
            car = state.cars[agent].physics
            car_to_ball = ball.position - car.position
            car_to_ball = car_to_ball / (np.linalg.norm(car_to_ball) + 1e-8)
            rewards[agent] = float(np.dot(car.forward, car_to_ball))
        return rewards


def is_kickoff(state: GameState) -> bool:
    """Ball resting on the center spot and every car standing still."""
    ball = state.ball
    return bool(
        np.linalg.norm(ball.position[:2]) < 1
        and np.linalg.norm(ball.linear_velocity) < 1
        and all(np.linalg.norm(c.physics.linear_velocity) < 1 for c in state.cars.values())
    )


class KickoffReward(RewardFunction[AgentID, GameState, float]):
    """
    Rewards reaching the ball first on a kickoff, as fast as possible.

    Pays once per kickoff, at the first touch, so it can't be farmed: +win for
    the car that got there first and -win for the other (neither on a tie),
    plus speed * (average speed to the ball / max car speed) for whoever
    touched it. Average speed rather than time keeps the five spawn
    distances comparable.
    """

    def __init__(self, win: float = 1.0, speed: float = 1.0):
        self.win, self.speed = win, speed

    def reset(
        self,
        agents: List[AgentID],
        initial_state: GameState,
        shared_info: Dict[str, Any],
    ) -> None:
        self.active = is_kickoff(initial_state)
        self.start_tick = initial_state.tick_count
        self.start_dist = {
            a: float(np.linalg.norm(initial_state.ball.position - initial_state.cars[a].physics.position))
            for a in agents
        }

    def get_rewards(
        self,
        agents: List[AgentID],
        state: GameState,
        is_terminated: Dict[AgentID, bool],
        is_truncated: Dict[AgentID, bool],
        shared_info: Dict[str, Any],
    ) -> Dict[AgentID, float]:
        rewards = {a: 0.0 for a in agents}
        if not self.active:
            return rewards
        first = {a for a in agents if state.cars[a].ball_touches > 0}
        if not first:
            return rewards
        self.active = False
        seconds = (state.tick_count - self.start_tick) / TICKS_PER_SECOND
        for a in agents:
            if len(first) < len(agents):
                rewards[a] += self.win if a in first else -self.win
            if a in first:
                rewards[a] += self.speed * self.start_dist[a] / seconds / CAR_MAX_SPEED
        return rewards


def build_reward_fn(trick_shot_mode: bool = False) -> CombinedReward:
    """
    Assembles the full weighted reward.

    `trick_shot_mode=False` (default): general 1v1 soccer reward -- scoring
    dominates, touching/approaching/facing the ball and advancing it toward
    the opponent's goal are all shaped in at a much smaller scale.

    `trick_shot_mode=True`: adds the air-dribble/flip-reset shaping on top of
    the general reward, for fine-tuning a general checkpoint on aerial mechanics
    (see state_setters.AIR_DRIBBLE_MUTATOR). The general-play components are
    kept active (at reduced weight) so the agent doesn't forget how to play
    normal soccer while it's being fine-tuned on trick shots.
    """
    components = [
        # Scoring is the actual objective -- everything else exists only to
        # get the agent to a place where it can learn this signal faster.
        (GoalReward(), 20.0),
        # First to the ball on kickoffs, once per kickoff (2026-12-23). In a
        # 10-minute trial: first touch 3.35s -> 2.55s and 57% of goals against
        # the bot it started from. 3x this weight was no faster and won less.
        (KickoffReward(), 1.0),
        # FIX (2026-12-12, bud): the 2026-12-09 reweight above addressed the
        # wrong thing. It rebalanced the dense terms *relative to each
        # other* but never checked them against GoalReward's actual share
        # of total episode return. Episodes run the full ~4500-tick/300s
        # timeout almost every time (NoTouchTimeoutCondition basically never
        # fires -- the agent is always near the ball), so these per-tick
        # terms summed over a whole episode were landing around ~550-590,
        # versus a one-time +/-10 for GoalReward -- goal reward was under
        # 2% of total return. Confirmed behaviorally: bot finds the ball,
        # stops in front of it (FaceBallReward needs zero velocity to pay
        # out -- parking and staring maxes it out), bumps it around, and
        # pushes it into corners indefinitely since actually scoring ends
        # the episode and forfeits all the dense reward still to come.
        # Watched the ball roll right past the goal with no reaction.
        #
        # Shrunk every dense term by ~50-100x (not just relative to each
        # other) so a full episode's dense accrual lands around ~7-8 --
        # comfortably under GoalReward, which was also raised 10->20 for
        # extra headroom. Previous (2026-12-09) weights were
        # TouchReward=0.25, VelocityPlayerToBallReward=0.25,
        # FaceBallReward=0.3, VelocityBallToGoalReward=2.5 -- if this
        # undershoots (agent stops engaging with the ball at all) those are
        # the values to split the difference toward, not the original
        # 1.0/0.5/0.3/1.0 set before that.
        #
        # Any touch, regardless of outcome. Cheap way to bootstrap "the ball
        # is interactable" -- mostly vestigial at this point, the agent has
        # had 10B+ steps to learn ball control, kept as a tiny residual.
        (TouchReward(), 0.005 if not trick_shot_mode else 0.5),
        (VelocityPlayerToBallReward(), 0.005 if not trick_shot_mode else 0.2),
        (FaceBallReward(), 0.005 if not trick_shot_mode else 0.1),
        (VelocityBallToGoalReward(), 0.03 if not trick_shot_mode else 0.3),
    ]

    if trick_shot_mode:
        components.extend(
            [
                # Height/airtime-scaled reward for aerial touches and chained
                # aerial touches -- this is the actual "learn to air dribble"
                # signal. See rlgym_tools' AerialDistanceReward docstring.
                (AerialDistanceReward(touch_height_weight=1.0, car_distance_weight=1.0,
                                       ball_distance_weight=1.0), 2.0),
                # Rewards getting a flip reset (wheels touch ball while airborne
                # with no flip available) and then hitting the ball with the
                # regained flip -- the core flip-reset mechanic.
                (FlipResetReward(obtain_flip_weight=1.0, hit_ball_weight=1.0), 2.0),
            ]
        )

    return CombinedReward(*components)
