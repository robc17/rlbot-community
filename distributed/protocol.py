"""
Wire protocol shared by server.py and worker.py.

Trajectories cross the network WITHOUT val_preds/final_val_pred -- the
server fills those in centrally via the critic, exactly like
PPOAgentController._update_value_predictions does for local rlgym-learn
collection (workers never need the critic at all).

Serialization: torch.save/torch.load(weights_only=True), never plain
pickle. POST /trajectories is reachable from the open internet once the
playit.gg tunnel is up, and plain pickle.loads on untrusted network input
is an arbitrary-code-execution hole, not just a "someone could corrupt the
model" correctness issue. weights_only=True restricts unpickling to a
fixed safe set of tensor/primitive/container types; the dataclasses below
are added to that safe set explicitly via add_safe_globals so the whole
protocol can use one serialization scheme in both directions.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import torch


@dataclass
class PolicySnapshot:
    version: int
    actor_state_dict: dict[str, torch.Tensor]


@dataclass
class RawTrajectory:
    agent_id: str
    obs: torch.Tensor  # (T, obs_dim) float32
    actions: torch.Tensor  # (T, action_dim) int64
    log_probs: torch.Tensor  # (T,) float32
    rewards: torch.Tensor  # (T,) float32
    final_obs: torch.Tensor  # (obs_dim,) float32
    truncated: bool


@dataclass
class TrajectoryBatch:
    policy_version: int
    contributor_id: str
    timesteps: int
    trajectories: list[RawTrajectory] = field(default_factory=list)
    # Unique per batch, so a retried upload isn't counted twice. Batches from
    # older workers don't carry it and fall back to this default.
    batch_id: str = ""


torch.serialization.add_safe_globals(
    [PolicySnapshot, RawTrajectory, TrajectoryBatch]
)


def dump_bytes(obj) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def load_bytes(data: bytes, expected_type: type | None = None):
    obj = torch.load(io.BytesIO(data), weights_only=True)
    if expected_type is not None and not isinstance(obj, expected_type):
        raise ValueError(f"Expected {expected_type}, got {type(obj)}")
    return obj
