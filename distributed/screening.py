"""
Checks contributors' results before they're merged.

Every result is a "change to the bot". Measured on the real bot
(experiments/behaviour_check.py), a single honest change is a little
improvement buried in a lot of randomness: honest results have similar sizes
but don't resemble each other, and neither does one subtle act of sabotage.
So this doesn't pretend to recognise those. Instead:

- A result that changes the bot far more than usual is flagged and left out,
  judged by its size and by how much the bot's choices change in real
  situations ("behaviour").
- Everything else is limited: one result, or one person, can't move the bot
  far, and what's random cancels out between contributors.
- Randomness doesn't add up over time but a steady push does, so each
  machine's "drift" is tracked. Recorded for review, not acted on.
- The coordinator's check matches undo whatever slips through.
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

MAX_SIZE_RATIO = 4.0  # this many times the usual size: flagged
MIN_SIZE_RATIO = 0.05  # practically no change: flagged
CLIP_SIZE_RATIO = 1.5  # bigger than this is scaled down, not flagged
MAX_BEHAVIOUR_RATIO = 5.0  # this many times the usual change in choices: flagged
MAX_MERGED_BEHAVIOUR = 0.03  # KL; a merge beyond this is scaled down
DRIFT_MEMORY = 0.98  # per result, so roughly the last 50
MAX_USER_SHARE = 0.4  # of a merge, once at least 3 people are in it
NEWCOMER_ROUNDS = 20
NEWCOMER_WEIGHT = 0.5
HISTORY = 200


@dataclass
class Result:
    user: str
    machine: str
    delta: np.ndarray  # actor part first, then critic
    timesteps: int
    staleness: int = 0
    trusted: bool = False
    accepted_before: int = 0
    meta: dict = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    size_ratio: float = 1.0
    behaviour: float | None = None
    drift: float | None = None
    weight: float = 0.0


class Screener:
    def __init__(self, actor_size: int, enforce: bool = True, behaviour_change=None):
        """behaviour_change(delta) -> KL between the bot before and after."""
        self.behaviour_change = behaviour_change
        self.behaviours: deque[float] = deque(maxlen=HISTORY)
        self.drifts: dict[str, list] = {}
        self.actor_size = actor_size
        self.enforce = enforce
        self.sizes: deque[float] = deque(maxlen=HISTORY)
        self.critic_sizes: deque[float] = deque(maxlen=HISTORY)

    def screen(self, results: list[Result]):
        """Fills in flags, size_ratio, behaviour and drift."""
        # Judged on the actor: that's the part that plays.
        sizes = [float(np.linalg.norm(r.delta[: self.actor_size])) for r in results]
        usual_size = self._usual(self.sizes, sizes, results)
        if self.behaviour_change:
            for r in results:
                r.behaviour = self.behaviour_change(r.delta)
            usual_behaviour = self._usual(self.behaviours, [r.behaviour for r in results], results)
        for r, size in zip(results, sizes):
            r.size_ratio = size / usual_size if usual_size else 1.0
            if not r.trusted:
                if r.size_ratio > MAX_SIZE_RATIO:
                    r.flags.append(f"change is {r.size_ratio:.1f}x the usual size")
                if r.size_ratio < MIN_SIZE_RATIO:
                    r.flags.append("almost no change")
                if r.behaviour is not None and not r.behaviour <= MAX_BEHAVIOUR_RATIO * usual_behaviour:
                    r.flags.append(f"changes the bot's behaviour {r.behaviour / usual_behaviour:.0f}x more than usual")
            if not r.flags:
                self.sizes.append(size)
                if r.behaviour is not None:
                    self.behaviours.append(r.behaviour)
            r.drift = self._drift(r, size)

    @staticmethod
    def _usual(history, now, results) -> float:
        trusted = [x for x, r in zip(now, results) if r.trusted]
        return max(float(np.median(list(history) + (trusted or now))), 1e-9)

    def _drift(self, r: Result, size: float) -> float:
        """About 1 if this machine's results are unrelated to each other,
        growing the more they keep pushing the same way."""
        total, squares = self.drifts.get(r.machine, [0.0, 0.0])
        if size:
            total = total * DRIFT_MEMORY + r.delta[: self.actor_size] / size
            squares = squares * DRIFT_MEMORY**2 + 1.0
        self.drifts.pop(r.machine, None)
        self.drifts[r.machine] = [total, squares]
        if len(self.drifts) > HISTORY:
            self.drifts.pop(next(iter(self.drifts)))
        return float(np.sum(np.square(total))) / squares if squares else 0.0

    def merge(self, results: list[Result]) -> np.ndarray | None:
        """Weighted average of what wasn't flagged; None if nothing's left."""
        good = [r for r in results if not (self.enforce and r.flags)]
        if not good:
            return None
        cap = 2 * float(np.median([r.timesteps for r in good]))
        for r in good:
            r.weight = min(r.timesteps, cap) * 0.5**r.staleness
            if not r.trusted and r.accepted_before < NEWCOMER_ROUNDS:
                r.weight *= NEWCOMER_WEIGHT
        self._limit_shares(good)
        total = sum(r.weight for r in good)
        critics = [float(np.linalg.norm(r.delta[self.actor_size:])) for r in good]
        usual = float(np.median(list(self.critic_sizes) + ([n for n, r in zip(critics, good) if r.trusted] or critics)))
        merged = np.zeros_like(good[0].delta)
        for r, critic in zip(good, critics):
            share = r.weight / total
            actor_scale = min(1.0, CLIP_SIZE_RATIO / max(r.size_ratio, 1e-9))
            critic_scale = min(1.0, CLIP_SIZE_RATIO * usual / max(critic, 1e-9))
            merged[: self.actor_size] += r.delta[: self.actor_size] * (share * actor_scale)
            merged[self.actor_size:] += r.delta[self.actor_size:] * (share * critic_scale)
            self.critic_sizes.append(critic * critic_scale)
        if self.behaviour_change:
            for _ in range(5):  # KL grows with roughly the square of the change
                kl = self.behaviour_change(merged)
                if kl <= MAX_MERGED_BEHAVIOUR:
                    break
                merged[: self.actor_size] *= (MAX_MERGED_BEHAVIOUR / kl) ** 0.5 * 0.95
        return merged

    @staticmethod
    def _limit_shares(good: list[Result]):
        users = {r.user for r in good}
        if len(users) < 3:
            return
        for _ in range(20):
            total = sum(r.weight for r in good)
            changed = False
            for u in users:
                share = sum(r.weight for r in good if r.user == u) / total
                if share > MAX_USER_SHARE + 1e-3:
                    factor = MAX_USER_SHARE * (1 - share) / (share * (1 - MAX_USER_SHARE))
                    for r in good:
                        if r.user == u:
                            r.weight *= factor
                    changed = True
                    break
            if not changed:
                return
