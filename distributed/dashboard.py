#!/usr/bin/env python3
"""
Builds the public dashboard's data: reads what the coordinator writes (results,
check matches, machines, points) and writes web/live.json in its folder every
30 seconds. The coordinator serves it with the page in web/.

It runs as its own process so the dashboard can't slow down or break training:
it only reads the coordinator's files, and the coordinator only serves the
finished file.

    python3 dashboard.py --folder ~/rlbot-training/swarm            # every 30 s
    python3 dashboard.py --folder ~/rlbot-training/swarm --once
"""
import argparse
import hashlib
import json
import math
import os
import time
import traceback
import urllib.request
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
INTERVAL = 30
ACTIVE_SECONDS = 5 * 60          # as the coordinator counts it
SESSION_GAP = 15 * 60            # no result for this long: the machine went offline
STEPS_PER_GAME_SECOND = 30       # 15 moves a second (8 of 120 ticks), 2 cars
SERVER_NAME = "project server"
TOP_USERS = 6                    # chart series; the rest are "others"
LOG_LIMIT = 400


def read_jsonl(path: str) -> list[dict]:
    rows = []
    try:
        with open(path) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass  # a line being written right now
    except OSError:
        pass
    return rows


def read_json(path: str, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_json(path: str, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, separators=(",", ":"))
    os.replace(path + ".tmp", path)


def fetch(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return json.load(r)
    except Exception:
        return None


def short_id(machine: str) -> str:
    """Machine ids are private; the page shows a hash."""
    return hashlib.sha256(machine.encode()).hexdigest()[:6]


def fmt_steps(n: float) -> str:
    for unit, size in (("billion", 1e9), ("million", 1e6), ("thousand", 1e3)):
        if n >= size:
            return f"{n / size:.1f} {unit}" if n < size * 100 else f"{n / size:.0f} {unit}"
    return f"{n:.0f}"


def fmt_hours(s: float) -> str:
    if s < 3600:
        return f"{s / 60:.0f} min"
    if s < 2 * 86400:
        return f"{s / 3600:.1f} h"
    return f"{s / 86400:.1f} days"


def param_count(folder: str) -> int | None:
    try:
        import torch
        state = torch.load(os.path.join(folder, "good.pt"), weights_only=True, map_location="cpu")
        return int(sum(v.numel() for v in state.values()))
    except Exception:
        return None


class Dashboard:
    def __init__(self, folder: str, server: str):
        self.folder, self.server = folder, server
        self.events_path = os.path.join(folder, "web", "events.jsonl")
        self.params = param_count(folder)
        self.last_release = None

    def p(self, name: str) -> str:
        return os.path.join(self.folder, name)

    def note(self, kind: str, title: str, why: str):
        """Events only this process sees (no file records them): kept in web/events.jsonl."""
        os.makedirs(os.path.dirname(self.events_path), exist_ok=True)
        with open(self.events_path, "a") as f:
            f.write(json.dumps({"t": round(time.time()), "kind": kind, "title": title, "why": why}) + "\n")

    def watch_release(self, release: int):
        if self.last_release is None:
            seen = [e for e in read_jsonl(self.events_path) if e["kind"] == "release"]
            self.last_release = seen[-1].get("version") if seen else None
        if release and release != self.last_release:
            os.makedirs(os.path.dirname(self.events_path), exist_ok=True)
            with open(self.events_path, "a") as f:
                f.write(json.dumps({
                    "t": round(time.time()), "kind": "release", "version": release,
                    "title": f"Worker version {release} released",
                    "why": "Every running worker checks for updates every minute or two, downloads the new code from "
                           "GitHub, tests it on itself and switches over without the volunteer doing anything."}) + "\n")
            self.last_release = release

    def build(self) -> dict:
        now = time.time()
        results = read_jsonl(self.p("results.jsonl"))
        checks = read_jsonl(self.p("matches.jsonl"))
        machines = read_json(self.p("machines.json"), {})
        points = read_json(self.p("points.json"), {})
        try:
            release = int(open(self.p("worker_release.txt")).read().strip() or 0)
        except (OSError, ValueError):
            release = 0
        self.watch_release(release)
        status = fetch(f"{self.server}/status") or {}
        stats = fetch(f"{self.server}/stats") or {}
        trusted_users = {m.get("user") for m in machines.values() if m.get("trusted")}
        by_short = {k[:8]: k for k in machines}

        def who(user: str) -> str:
            return SERVER_NAME if user in trusted_users else user

        used = [r for r in results if not r.get("left_out")]
        learned = sum(r["ts"] for r in used)
        total = int(stats.get("total_timesteps") or learned)
        before_swarm = max(0, total - learned)  # trained before this log starts

        # ---- hourly series ----
        totals_by_user = Counter()
        for r in used:
            totals_by_user[who(r["user"])] += r["ts"]
        top = [u for u, _ in totals_by_user.most_common(TOP_USERS)]
        hours = defaultdict(lambda: {"steps": Counter(), "n": 0, "flagged": 0, "reward": [], "behaviour": [],
                                     "stale": [], "machines": set(), "rounds": set(), "secs": []})
        for r in results:
            h = hours[int(r["t"] // 3600)]
            h["n"] += 1
            h["flagged"] += bool(r.get("flags"))
            h["machines"].add(r["machine"])
            h["rounds"].add(r["round"])
            if r.get("left_out"):
                continue
            name = who(r["user"])
            h["steps"][name if name in top else "others"] += r["ts"]
            h["reward"].append(r["reward"]); h["behaviour"].append(r["behaviour"])
            h["stale"].append(r["stale"]); h["secs"].append(r["secs"])
        series_names = top + (["others"] if len(totals_by_user) > len(top) else [])
        hourly = []
        if hours:
            first, last = min(hours), int(now // 3600) - 1  # complete hours only
            for hk in range(first, last + 1):
                h = hours.get(hk)
                span = 3600
                if not h:
                    hourly.append({"t": hk * 3600, "speed": {}, "machines": 0, "rounds": 0})
                    continue
                hourly.append({
                    "t": hk * 3600,
                    "speed": {u: round(h["steps"][u] / span) for u in series_names if h["steps"][u]},
                    "machines": len(h["machines"]), "rounds": len(h["rounds"]), "results": h["n"],
                    "flagged": h["flagged"],
                    "reward": round(sum(h["reward"]) / len(h["reward"]), 6) if h["reward"] else None,
                    "behaviour": round(sum(h["behaviour"]) / len(h["behaviour"]), 5) if h["behaviour"] else None,
                    "stale": round(sum(h["stale"]) / len(h["stale"]), 2) if h["stale"] else None,
                })

        # ---- the last 3 hours, 5-minute buckets ----
        recent = []
        step = 300
        start = int((now - 3 * 3600) // step) * step
        buckets = defaultdict(lambda: {"steps": 0, "machines": set(), "rounds": set()})
        for r in results:
            if r["t"] >= start and not r.get("left_out"):
                b = buckets[int(r["t"] // step) * step]
                b["steps"] += r["ts"]; b["machines"].add(r["machine"]); b["rounds"].add(r["round"])
        for bt in range(start, int(now // step) * step - step + 1, step):  # complete slices only
            b = buckets.get(bt)
            span = step
            recent.append({"t": bt, "speed": round(b["steps"] / span) if b else 0,
                           "machines": len(b["machines"]) if b else 0, "rounds": len(b["rounds"]) if b else 0})

        # ---- sessions: when each machine came and went ----
        per_machine = defaultdict(list)
        for r in results:
            per_machine[r["machine"]].append(r)
        sessions = []
        for mid, rows in per_machine.items():
            s0 = prev = rows[0]
            steps = 0
            for r in rows:
                if r["t"] - prev["t"] > SESSION_GAP:
                    sessions.append((mid, s0, prev, steps))
                    s0, steps = r, 0
                steps += r["ts"] if not r.get("left_out") else 0
                prev = r
            sessions.append((mid, s0, prev, steps))

        # ---- the log ----
        log = []

        def add(t, kind, title, why, **extra):
            log.append({"t": round(t), "kind": kind, "title": title, "why": why, **extra})

        for mid, s0, s1, steps in sessions:
            name = who(s0["user"])
            add(s0["t"], "online", f"{name} came online (machine {short_id(mid)})",
                "A new session: it downloads the current bot, plays matches against itself on every core it "
                "was given, learns from them, and sends back how the bot should change.")
            if now - s1["t"] > SESSION_GAP:
                add(s1["t"], "offline", f"{name} went offline after {fmt_hours(s1['t'] - s0['t'])}",
                    f"It contributed {fmt_steps(steps)} steps of play in that session. Work in progress when a "
                    "machine stops is simply lost; nothing else waits for it.")
        for c in checks:
            games = c["new"] + c["old"]
            if c.get("rolled_back"):
                add(c["t"], "rollback", f"Round {c['round']}: the bot got worse, so it was rolled back",
                    f"In the regular check match the new bot scored {c['new']} goals to the previous reference "
                    f"bot's {c['old']}, far more of a loss than luck explains. The server went back to the "
                    "reference bot and skipped ahead a few rounds so work based on the bad version is thrown out.",
                    new=c["new"], old=c["old"])
            else:
                verdict = "better" if c["new"] > c["old"] else "no worse"
                add(c["t"], "check", f"Round {c['round']} check match: {c['new']}-{c['old']}, kept",
                    f"Every 100 rounds the current bot plays 200 short games against the reference bot from "
                    f"the last check. It scored {c['new']} of {games} goals ({100 * c['new'] / max(1, games):.0f}%), "
                    f"{verdict} than the reference, so it becomes the new reference.",
                    new=c["new"], old=c["old"])
        for r in results:
            if r.get("flags"):
                out = r.get("left_out")
                add(r["t"], "flag", f"A result from {who(r['user'])} was {'left out' if out else 'flagged'}: "
                    f"{'; '.join(r['flags'])}",
                    "Every result is compared with the others before merging: how big the change is, and how much "
                    "it would change the bot's choices. Ones far outside the usual are " +
                    ("left out of the merge, in case they're broken or deliberate sabotage." if out else
                     "recorded for review but still merged (observe mode)."))
        # milestones every billion steps (every 100 million below a billion)
        cum = before_swarm
        nxt = (math.floor(cum / 1e9) + 1) * 1e9 if cum >= 1e9 else (math.floor(cum / 1e8) + 1) * 1e8
        for r in used:
            cum += r["ts"]
            while cum >= nxt:
                add(r["t"], "milestone", f"Passed {fmt_steps(nxt)} steps of training",
                    f"That's about {nxt / STEPS_PER_GAME_SECOND / 86400 / 365:.1f} years of 1v1 Rocket League, "
                    "played at many times real speed in a physics simulation (RocketSim) instead of the game.")
                nxt += 1e9 if nxt >= 1e9 else 1e8
        # hourly summaries for the last 48 hours
        for h in hourly:
            if h["t"] < now - 48 * 3600 or not h.get("results"):
                continue
            steps = sum(h["speed"].values()) * 3600
            add(h["t"] + 3600, "summary",
                f"Hour summary: {fmt_steps(steps)} steps from {h['machines']} machine{'s' * (h['machines'] != 1)}, "
                f"{h['rounds']} rounds",
                f"Average speed {sum(h['speed'].values()):,} steps/s. The bot was updated every "
                f"{3600 / max(1, h['rounds']):.0f} s on average; results were on average {h['stale'] or 0:.1f} versions "
                "behind when they arrived (they're still used: the server applies each change to the newest bot).")
        for e in read_jsonl(self.events_path):
            add(e["t"], e["kind"], e["title"], e["why"])
        log.sort(key=lambda e: -e["t"])
        log = log[:LOG_LIMIT]

        # ---- machines and hardware ----
        active = {k: m for k, m in machines.items() if now - m.get("last_seen", 0) < ACTIVE_SECONDS and not m.get("blocked")}
        day = {k: m for k, m in machines.items() if now - m.get("last_seen", 0) < 86400}
        def hw_totals(ms):
            known = [m["hw"] for m in ms.values() if m.get("hw")]
            gpus = Counter(h.get("device") for h in known if h.get("gpu"))
            cpus = Counter()  # chips, not machines: a two-socket server has two (worker 8+ says how many)
            for h in known:
                if h.get("cpu"):
                    cpus[h["cpu"]] += h.get("sockets", 1)
            return {"machines": len(ms), "reporting": len(known),
                    "cores": sum(h.get("cores", 0) for h in known), "threads": sum(h.get("threads", 0) for h in known),
                    "processes": sum(h.get("processes", 0) for h in known),
                    "arenas": sum(h.get("processes", 0) * h.get("arenas", 0) for h in known),
                    "gpus": [{"name": n, "count": c} for n, c in gpus.most_common()],
                    "cpus": [{"name": n, "count": c} for n, c in cpus.most_common()]}
        speed_10min = sum(r["ts"] for r in used if r["t"] > now - 600) / 600
        contributors = []
        last_by_user = {}
        for r in results:
            last_by_user[who(r["user"])] = r["t"]
        for name, steps in totals_by_user.most_common():
            u = points.get(next((k for k in points if who(k) == name), name), {})
            mine = [m for m in machines.values() if who(m.get("user", "")) == name]
            hw = [m["hw"] for m in mine if m.get("hw")]
            online = any(now - m.get("last_seen", 0) < ACTIVE_SECONDS for m in mine)
            # Start of the longest session still going, for "online for".
            since = min((s0["t"] for _, s0, s1, _ in sessions
                         if who(s0["user"]) == name and now - s1["t"] <= SESSION_GAP), default=None)
            contributors.append({
                "name": name, "server": name == SERVER_NAME, "steps": steps,
                "hours": round(u.get("seconds", 0) / 3600, 1), "points": round(u.get("points", 0), 1),
                "streak": u.get("streak", 0), "last_seen": round(last_by_user.get(name, 0)),
                "online": online, "online_since": round(since) if online and since else None,
                "machines": len(mine), "gpu": any(h.get("gpu") for h in hw) if hw else None,
                "cores": sum(h.get("cores", 0) for h in hw) or None,
                "speed_now": round(sum(r["ts"] for r in used if r["t"] > now - 600 and who(r["user"]) == name) / 600),
            })

        # ---- headline stats ----
        last_hour = [r for r in results if r["t"] > now - 3600]
        merges_hour = len({r["round"] for r in last_hour})
        peak = max(hourly, key=lambda h: sum(h["speed"].values()), default=None)
        stale_day = Counter(r["stale"] for r in results if r["t"] > now - 86400)
        wins = sum(c["new"] > c["old"] for c in checks)
        delta_bytes = (self.params or 0) * 4
        first_t = results[0]["t"] if results else now
        stats_out = {
            "round": status.get("round") or (results[-1]["round"] if results else 0),
            "worker_version": status.get("worker_version") or release,
            "total_steps": total, "steps_logged": learned, "steps_before_log": before_swarm,
            "game_years": total / STEPS_PER_GAME_SECOND / 86400 / 365,
            "results": len(results), "results_used": len(used),
            "flagged": sum(bool(r.get("flags")) for r in results),
            "left_out": sum(bool(r.get("left_out")) for r in results),
            "checks": len(checks), "check_wins": wins, "rollbacks": sum(bool(c.get("rolled_back")) for c in checks),
            "check_goals_new": sum(c["new"] for c in checks), "check_goals_old": sum(c["old"] for c in checks),
            "contributors_ever": len({who(r["user"]) for r in results}),
            "machines_ever": len(machines), "machines_active": len(active), "machines_day": len(day),
            "speed_now": round(speed_10min),
            "peak_hour": {"t": peak["t"], "speed": sum(peak["speed"].values())} if peak else None,
            "speed_avg": round(learned / max(1.0, now - first_t)),
            "merges_last_hour": merges_hour, "seconds_per_update": round(3600 / merges_hour, 1) if merges_hour else None,
            "staleness_day": {str(k): v for k, v in sorted(stale_day.items())},
            "params": self.params, "delta_mb": round(delta_bytes / 1e6, 2),
            "received_gb": round(len(results) * delta_bytes / 1e9, 2),
            "log_since": round(first_t),
            "hardware_now": hw_totals(active), "hardware_day": hw_totals(day),
            "steps_per_game_second": STEPS_PER_GAME_SECOND,
        }

        # ---- one paragraph on what's happening now ----
        online = [c for c in contributors if c["online"]]
        if online:
            names = ", ".join(c["name"] for c in online)
            now_text = (f"{len(active)} machine{'s are' if len(active) != 1 else ' is'} training right now ({names}), "
                        f"playing about {speed_10min:,.0f} steps per second between them. ")
            if stats_out["seconds_per_update"]:
                now_text += (f"The server merged {merges_hour} rounds of their results in the last hour, so the bot "
                             f"changes every {stats_out['seconds_per_update']:.0f} seconds or so.")
        else:
            now_text = "No machine has sent a result in the last 5 minutes, so the bot isn't changing right now."

        return {
            "generated": round(now), "now_text": now_text, "stats": stats_out,
            "series_names": series_names, "hourly": hourly, "recent": recent,
            "checks": [{"t": c["t"], "round": c["round"], "new": c["new"], "old": c["old"],
                        "rolled_back": bool(c.get("rolled_back"))} for c in checks],
            "contributors": contributors, "log": log,
        }

    def run(self, once: bool):
        out = self.p(os.path.join("web", "live.json"))
        while True:
            started = time.time()
            try:
                write_json(out, self.build())
            except Exception:
                traceback.print_exc()
            if once:
                return
            time.sleep(max(1.0, INTERVAL - (time.time() - started)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folder", required=True, help="the coordinator's folder")
    p.add_argument("--server", default="http://localhost:8000")
    p.add_argument("--once", action="store_true")
    args = p.parse_args()
    Dashboard(os.path.expanduser(args.folder), args.server).run(args.once)


if __name__ == "__main__":
    main()
