"""
The pile of matches waiting to be learned from.

Training is the server's main job. Volunteers' matches always come first;
the server's own ("backup") players only run while the pile is low:

    waiting < low                     -> backup players play
    waiting >= backup_stop            -> backup players pause
    waiting >= capacity               -> everyone waits until there's room

backup_stop is far below capacity, so the server's own players can never be
the reason volunteers are told to wait: most of the pile is only ever filled
by volunteers. `low` should be at least one training iteration, so the next
iteration's data is ready before the current one finishes.

All sizes are in timesteps. Thread-safe.
"""
import threading
import time
from collections import OrderedDict

REMEMBERED_BATCH_IDS = 10_000


class Pile:
    def __init__(self, low: int, backup_stop: int, capacity: int):
        if not 0 < low < backup_stop < capacity:
            raise ValueError("need 0 < low < backup_stop < capacity")
        self.low = low
        self.backup_stop = backup_stop
        self.capacity = capacity
        self._cond = threading.Condition()
        self._waiting = 0
        self._backup_play = True
        self._seen_ids: OrderedDict[str, None] = OrderedDict()

    def _update_backup(self):
        if self._waiting < self.low:
            self._backup_play = True
        elif self._waiting >= self.backup_stop:
            self._backup_play = False

    def add(self, timesteps: int, batch_id: str = "", max_wait: float = 0.0) -> str:
        """Returns "added", "duplicate" (a retry of a batch we already have)
        or "full" (no room appeared within max_wait seconds)."""
        deadline = time.monotonic() + max_wait
        with self._cond:
            while True:
                if batch_id and batch_id in self._seen_ids:
                    return "duplicate"
                if self._waiting < self.capacity:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return "full"
                self._cond.wait(remaining)
            if batch_id:
                self._seen_ids[batch_id] = None
                if len(self._seen_ids) > REMEMBERED_BATCH_IDS:
                    self._seen_ids.popitem(last=False)
            self._waiting += timesteps
            self._update_backup()
            return "added"

    def remove(self, timesteps: int):
        with self._cond:
            self._waiting = max(0, self._waiting - timesteps)
            self._update_backup()
            self._cond.notify_all()

    @property
    def waiting(self) -> int:
        with self._cond:
            return self._waiting

    @property
    def full(self) -> bool:
        with self._cond:
            return self._waiting >= self.capacity

    @property
    def backup_play(self) -> bool:
        with self._cond:
            return self._backup_play
