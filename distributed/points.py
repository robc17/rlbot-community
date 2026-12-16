"""
Leaderboard points: showing up counts most, a fast machine helps a little.

- 10 points for every hour you're contributing. Several machines under one
  name still make one hour an hour.
- Up to 5 more per hour for speed, levelling off quickly: an ordinary 8-core
  machine gets about 3, and nothing gets more than 5.
- A streak bonus of 5% per day in a row (at least an hour a day, UTC days),
  up to +50%.
"""
import json
import math
import os
import threading
import time

ANONYMOUS = "anonymous"
POINTS_PER_HOUR = 10.0
MAX_SPEED_POINTS = 5.0
STREAK_STEP, MAX_STREAK_BONUS = 0.05, 0.5
STREAK_DAY_SECONDS = 3600
MAX_CREDIT_SECONDS = 10 * 60  # longest stretch one result can account for


def speed_points(timesteps_per_second: float) -> float:
    return min(MAX_SPEED_POINTS, math.log2(1 + max(0.0, timesteps_per_second) / 1000))


def _day(now: float) -> int:
    return int(now // 86400)


class Points:
    def __init__(self, path: str):
        self.path = path
        self.lock = threading.Lock()
        self.users: dict[str, dict] = {}
        if os.path.isfile(path):
            with open(path) as f:
                self.users = json.load(f)

    def save(self):
        with self.lock:
            data = json.dumps(self.users, indent=1)
        with open(self.path + ".tmp", "w") as f:
            f.write(data)
        os.replace(self.path + ".tmp", self.path)

    def credit(self, user: str, seconds: float, timesteps: int, finished_at: float) -> float:
        """For one accepted result that took `seconds`, ending at `finished_at`."""
        with self.lock:
            u = self.users.setdefault(user, {
                "points": 0.0, "seconds": 0.0, "timesteps": 0, "credited_until": 0.0,
                "day": _day(finished_at), "day_seconds": 0.0, "streak": 0, "first_seen": finished_at})
            seconds = min(max(seconds, 1.0), MAX_CREDIT_SECONDS)
            rate = timesteps / seconds
            # Only time not already credited, so more machines don't add hours.
            new = max(0.0, finished_at - max(u["credited_until"], finished_at - seconds))
            u["credited_until"] = max(u["credited_until"], finished_at)
            today = _day(finished_at)
            if today > u["day"]:
                if today > u["day"] + 1 or u["day_seconds"] < STREAK_DAY_SECONDS:
                    u["streak"] = 0
                u["day"], u["day_seconds"] = today, 0.0
            before = u["day_seconds"]
            u["day_seconds"] += new
            if before < STREAK_DAY_SECONDS <= u["day_seconds"]:
                u["streak"] += 1
            bonus = 1 + min(MAX_STREAK_BONUS, STREAK_STEP * max(0, u["streak"] - 1))
            earned = new / 3600 * (POINTS_PER_HOUR + speed_points(rate)) * bonus
            u["points"] += earned
            u["seconds"] += new
            u["timesteps"] += timesteps
            u["last_seen"] = finished_at
            return earned

    def of(self, user: str) -> dict:
        with self.lock:
            u = self.users.get(user)
            return {"points": round(u["points"], 1), "hours": u["seconds"] / 3600, "streak": u["streak"]} if u else {
                "points": 0.0, "hours": 0.0, "streak": 0}

    def leaderboard(self, hidden: set[str] = frozenset(), now: float | None = None) -> list[dict]:
        """Ranked; "anonymous" isn't one person, so it's kept out."""
        now = now or time.time()
        with self.lock:
            rows = [{
                "user": name, "points": round(u["points"], 1), "hours": round(u["seconds"] / 3600, 1),
                "streak": u["streak"] if _day(now) - u["day"] <= 1 else 0,
            } for name, u in self.users.items() if name != ANONYMOUS and name not in hidden]
        return sorted(rows, key=lambda r: -r["points"])
