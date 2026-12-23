"""
RLBot v5 bridge for CSBot, the rlbot-community crowd-sourced PPO bot.

Runs the trained policy in real Rocket League. Everything the model "sees"
is built exactly the way it was during training:

  * observations: RLGym v2's DefaultObs, with the same normalization
    coefficients as rlbot_training/env_config.py, fed from a live
    rlgym_compat.GameState (which mirrors RLGym's GameState/Car API on top of
    RLBot v5's GamePacket);
  * actions: RLGym v2's LookupTableAction (90 discrete actions), each one
    held for TICK_SKIP (8) physics ticks, like RepeatAction in training;
  * timing: training used RocketSimEngine(rlbot_delay=True), so the next
    action is decided from the state one tick before the current action
    ends, and starts on the tick it ends (the timing rlgym-rlbot recommends
    for that setting).

The network is a plain MLP, so inference is done in numpy from policy.npz:
no torch or rlgym-learn install needed.

Run by RLBot via bot.toml; to run by hand against an already-started match:
    RLBOT_AGENT_ID=rlbot-community/csbot python bot.py
"""
import json
import os
import sys

if sys.version_info >= (3, 14):
    sys.exit(
        "rlgym 2.0.1 (needed by this bot) does not work on Python 3.14+. "
        "Recreate the venv with Python 3.11 or 3.12, e.g.: "
        "rm -rf venv && uv venv --python 3.12 venv && uv pip install -p venv -r requirements.txt"
    )
from pathlib import Path

import numpy as np
from rlbot import flat
from rlbot.managers import Bot
from rlgym.rocket_league import common_values
from rlgym.rocket_league.action_parsers import LookupTableAction
from rlgym.rocket_league.obs_builders import DefaultObs
from rlgym_compat import GameState

from policy import NumpyPolicy

HERE = Path(__file__).resolve().parent
POLICY_FILE = HERE / "policy.npz"
METADATA_FILE = HERE / "policy.json"

# How freely it picks among its likely moves: 0 always takes the top choice, 1
# samples as in training. 0 is no stronger than 0.25, and two bots at 0 often
# freeze at kickoff, each waiting for the other. CSBOT_STOCHASTIC=1 means 1.
TEMPERATURE = 1.0 if os.environ.get("CSBOT_STOCHASTIC") == "1" else float(os.environ.get("CSBOT_TEMPERATURE", "0.25"))

PLAYING_PHASES = (flat.MatchPhase.Kickoff, flat.MatchPhase.Active)

# Seconds for a picked-up pad to come back (RocketSim/RL values).
BIG_PAD_RESPAWN_SECONDS = 10.0
SMALL_PAD_RESPAWN_SECONDS = 4.0


class OneVsOneView:
    """
    The policy was trained 1v1 (obs has room for exactly one opponent). In
    bigger matches, show it only itself and the nearest opponent, so it still
    gets a correctly-sized observation instead of crashing.
    """

    def __init__(self, state: GameState, me, opponent):
        self._state = state
        self.cars = {me: state.cars[me]}
        if opponent is not None:
            self.cars[opponent] = state.cars[opponent]

    def __getattr__(self, name):
        return getattr(self._state, name)


class CSBot(Bot):
    def initialize(self):
        self.policy = NumpyPolicy(POLICY_FILE)
        self.meta = json.loads(METADATA_FILE.read_text()) if METADATA_FILE.exists() else {}
        self.tick_skip = int(self.meta.get("tick_skip", 8))

        # Must match env_config.py's obs builder exactly.
        self.obs_builder = DefaultObs(
            zero_padding=1,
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
        self.lookup_table = LookupTableAction.make_lookup_table()
        if self.policy.n_actions != len(self.lookup_table):
            raise RuntimeError(
                f"policy has {self.policy.n_actions} actions but the lookup table has {len(self.lookup_table)}"
            )

        self.game_state = GameState.create_compat_game_state(
            self.field_info, self.match_config
        )
        self.pad_respawn_seconds = np.array(
            [
                BIG_PAD_RESPAWN_SECONDS if pad.is_full_boost else SMALL_PAD_RESPAWN_SECONDS
                for pad in self.field_info.boost_pads
            ],
            dtype=np.float32,
        )
        self.current = flat.ControllerState()
        self.action_start_tick = None  # first tick of the action in self.current
        self.next_controls = None  # decided one tick before the current action ends
        self.opening_move = None  # decided from the final countdown state

        self.logger.info(
            "Loaded policy from checkpoint %s (%s timesteps); temperature %s",
            self.meta.get("checkpoint", "?"),
            f"{self.meta['timesteps']:,}" if "timesteps" in self.meta else "?",
            TEMPERATURE,
        )

    # ---- policy -> controller ------------------------------------------------

    def _nearest_opponent(self):
        me = self.game_state.cars[self.player_id]
        best, best_dist = None, float("inf")
        for agent_id, car in self.game_state.cars.items():
            if agent_id == self.player_id or car.team_num == me.team_num:
                continue
            dist = np.linalg.norm(car.physics.position - me.physics.position)
            if dist < best_dist:
                best, best_dist = agent_id, dist
        return best

    def build_obs(self) -> np.ndarray:
        view = OneVsOneView(self.game_state, self.player_id, self._nearest_opponent())
        obs = self.obs_builder._build_obs(self.player_id, view, {}).astype(np.float32)
        if obs.shape[0] != self.policy.obs_size:
            raise RuntimeError(f"obs size {obs.shape[0]} != policy input size {self.policy.obs_size}")
        return obs

    def _decide(self) -> flat.ControllerState:
        obs = self.build_obs()
        throttle, steer, pitch, yaw, roll, jump, boost, handbrake = self.lookup_table[
            self.policy.act(obs, TEMPERATURE)
        ]
        return flat.ControllerState(
            throttle=float(throttle),
            steer=float(steer),
            pitch=float(pitch),
            yaw=float(yaw),
            roll=float(roll),
            jump=bool(jump > 0),
            boost=bool(boost > 0),
            handbrake=bool(handbrake > 0),
        )

    # ---- RLBot entry point -----------------------------------------------------

    def _fix_boost_pad_timers(self, packet: flat.GamePacket):
        # Training saw RocketSim's pad cooldown: seconds UNTIL the pad is back
        # (0 = available). RLBot v5 reports seconds SINCE pickup, and
        # rlgym_compat 2.3.6 passes that through unchanged, so convert.
        order = self.game_state._boost_pad_order_mapping
        for i, pad in enumerate(packet.boost_pads):
            self.game_state.boost_pad_timers[order[i]] = (
                0.0 if pad.is_active else max(0.0, self.pad_respawn_seconds[i] - pad.timer)
            )

    def get_output(self, packet: flat.GamePacket) -> flat.ControllerState:
        self.game_state.update(packet)
        self._fix_boost_pad_timers(packet)
        tick = packet.match_info.frame_num
        phase = packet.match_info.match_phase

        if self.player_id not in self.game_state.cars:
            return flat.ControllerState()

        if phase == flat.MatchPhase.Countdown:
            # Cars are frozen. Keep re-deciding the opening move from the
            # latest state, but don't hold jump: a jump held through the
            # countdown wouldn't register as a press when play starts.
            self.opening_move = self._decide()
            self.action_start_tick = None
            self.next_controls = None
            idle = flat.ControllerState.unpack(self.opening_move.pack())
            idle.jump = False
            return idle

        if phase not in PLAYING_PHASES:
            self.action_start_tick = None
            self.next_controls = None
            self.opening_move = None
            return flat.ControllerState()

        if self.action_start_tick is None:
            # Play just (re)started: use the move decided at the end of the
            # countdown if there was one, else decide from this state.
            self.current = self.opening_move or self._decide()
            self.opening_move = None
            self.action_start_tick = tick
            return self.current

        ends_at = self.action_start_tick + self.tick_skip
        if self.next_controls is None and ends_at - 1 <= tick <= ends_at:
            self.next_controls = self._decide()
        if tick >= ends_at:
            if tick == ends_at:
                self.current = self.next_controls
                self.action_start_tick = ends_at
            else:
                # Packets were missed and the boundary passed: the pre-decided
                # move is stale, so decide from the current state and start now.
                self.current = self._decide()
                self.action_start_tick = tick
            self.next_controls = None
        return self.current


if __name__ == "__main__":
    CSBot("rlbot-community/csbot").run(wants_ball_predictions=False)
