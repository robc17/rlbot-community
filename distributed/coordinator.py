#!/usr/bin/env python3
"""
The training server: hands out the current bot, collects everyone's changes,
checks them, merges them, and regularly makes sure the bot isn't getting worse.
It does no learning itself; the project's own machine contributes by running
the same worker as everyone else (marked trusted by a secret token).

    collect -> check -> leave out the odd ones -> merge -> save -> hand out
"""
import argparse
import hmac
import json
import math
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import torch

import wire
from learning import Player, new_net
from points import MAX_CREDIT_SECONDS, Points
from screening import Result, Screener
from settings import valid_name

# Sent with the bot, so they can be tuned without updating every worker.
WORK = {"play_seconds": 45.0, "max_timesteps": 1_000_000, "epochs": 4, "lr": 3e-4, "ent_coef": 0.003}
MIN_TIMESTEPS = 5_000
MAX_STALENESS = 4  # merges since the sender's copy was handed out
MERGE_WAIT_SECONDS = 40  # longest a finished result waits for others
ACTIVE_SECONDS = 5 * 60
STRIKES_TO_BLOCK, STRIKE_WINDOW_SECONDS = 3, 24 * 3600
FLAGGED_KEPT = 200
CHECKPOINTS_KEPT = 5
REMEMBERED_RESULTS = 10_000
# The public dashboard: static files from web/, live.json written by dashboard.py.
WEB_FILES = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js", "/style.css": "style.css",
             "/favicon.svg": "favicon.svg", "/logo.png": "logo.png"}
WEB_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
             ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png", ".json": "application/json"}
HW_INTS = {"cores": 4096, "threads": 8192, "sockets": 64, "processes": 8192, "arenas": 1024, "worker_version": 10_000}
HW_STRS = {"device": 80, "cpu": 100, "os": 40}


def clean_hw(hw) -> dict | None:
    """The hardware summary a worker sends (worker 7+), reduced to known fields and sane values."""
    if not isinstance(hw, dict):
        return None
    out = {}
    for k, hi in HW_INTS.items():
        v = hw.get(k)
        if isinstance(v, int) and not isinstance(v, bool) and 0 < v <= hi:
            out[k] = v
    for k, n in HW_STRS.items():
        v = hw.get(k)
        if isinstance(v, str) and v.strip():
            out[k] = re.sub(r"[^\w .,()@+/-]", "", v)[:n].strip()
    if isinstance(hw.get("gpu"), bool):
        out["gpu"] = hw["gpu"]
    return out or None


def write_json(path: str, data):
    with open(path + ".tmp", "w") as f:
        json.dump(data, f, indent=1)
    os.replace(path + ".tmp", path)


def read_json(path: str, default):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


class Rejected(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


class Coordinator:
    def __init__(self, folder: str, start: str | None, enforce: bool, save_every: int, guard_every: int, guard_games: int,
                 start_timesteps: int = 0):
        self.folder = folder
        self.save_every, self.guard_every, self.guard_games = save_every, guard_every, guard_games
        self.run_dir = os.path.join(folder, "csbot")
        self.flagged_dir = os.path.join(folder, "flagged")
        for d in (self.run_dir, self.flagged_dir):
            os.makedirs(d, exist_ok=True)
        self.lock = threading.Lock()
        self.incoming: "queue.Queue[Result]" = queue.Queue()
        self.stop = threading.Event()
        self.points = Points(os.path.join(folder, "points.json"))
        self.machines: dict[str, dict] = read_json(self._p("machines.json"), {})
        self.seen: OrderedDict[str, None] = OrderedDict()
        self.trusted_token = self._token()

        self.net = new_net()
        self.round, self.return_std, self.total_timesteps = 0, None, 0
        latest = self._latest_checkpoint()
        if latest:
            state = read_json(os.path.join(latest, "progress.json"), {})
            self.net.load_state_dict(torch.load(os.path.join(latest, "ppo_learner", "actor_critic.pt"), weights_only=True))
            self.round, self.return_std = int(state["round"]), state["return_std"]
            self.total_timesteps = int(state["total_timesteps"])
            print(f"Resuming round {self.round} from {latest}")
        elif start:
            self.net.load_state_dict(torch.load(start, weights_only=True, map_location="cpu"))
            self.total_timesteps = start_timesteps
            print(f"Starting from {start}")
        self.keys = list(self.net.state_dict())  # actor first
        self.shapes = [tuple(v.shape) for v in self.net.state_dict().values()]
        actor_size = sum(math.prod(s) for k, s in zip(self.keys, self.shapes) if k.startswith("actor."))
        self.weights = torch.cat([v.reshape(-1) for v in self.net.state_dict().values()]).numpy().copy()
        self.reference: torch.Tensor | None = None
        self.reference_mtime = 0.0
        if not os.path.exists(self._p("situations.npy")):
            print("Playing a little to collect situations to check results against...")
            obs = np.concatenate([t["obs"] for t in Player(0).play(self.net, 120, 12_000)])
            np.save(self._p("situations.npy"), obs[:: max(1, len(obs) // 4000)])
        self.screener = Screener(actor_size, enforce, self._behaviour_change)
        self.published_at: dict[int, float] = {}
        self.late: dict[str, float] = {}  # machine -> when its last too-old result came in
        self.guard: subprocess.Popen | None = None
        self.guard_round = 0
        for name in ("good.pt", "first.pt"):
            if not os.path.exists(self._p(name)):
                torch.save(self.net.state_dict(), self._p(name))
        self._publish()
        # After a restart, still take results that were in progress.
        for r in range(max(0, self.round - MAX_STALENESS), self.round):
            self.published_at[r] = time.time() - 60

    def _p(self, name: str) -> str:
        return os.path.join(self.folder, name)

    def _token(self) -> str:
        path = self._p("trusted_token")
        if not os.path.exists(path):
            with open(os.open(path, os.O_WRONLY | os.O_CREAT, 0o600), "w") as f:
                f.write(secrets.token_hex(32))
        with open(path) as f:
            return f.read().strip()

    def _latest_checkpoint(self) -> str | None:
        names = sorted((n for n in os.listdir(self.run_dir) if n.isdigit()), key=int, reverse=True)
        for n in names:
            if os.path.isfile(os.path.join(self.run_dir, n, "progress.json")):
                return os.path.join(self.run_dir, n)
        return None

    # ---- called from request threads ----

    def status(self) -> dict:
        try:
            with open(self._p("worker_release.txt")) as f:
                version = int(f.read())
        except (OSError, ValueError):
            version = 0
        return {"system": "swarm", "round": self.round, "worker_version": version}

    def accept(self, body: bytes, name_header: str | None = None) -> dict:
        try:
            msg = wire.load(body)
            user, machine, rid = str(msg["user"]), str(msg["machine"]), str(msg["result_id"])
            base, timesteps = int(msg["base_round"]), int(msg["timesteps"])
            seconds = float(msg["seconds"])
            std, reward = float(msg["return_std"]), float(msg["reward"])
            delta = msg["delta"]
            token = str(msg.get("token", ""))
            hw = clean_hw(msg.get("hw"))
        except Exception as e:
            raise Rejected(400, f"unreadable result: {e}")
        if not valid_name(user) or not re.fullmatch(r"[0-9a-f]{32}", machine) or not re.fullmatch(r"[0-9a-f]{32}", rid):
            raise Rejected(400, "bad username or id")
        if not MIN_TIMESTEPS <= timesteps <= WORK["max_timesteps"] * 1.05:
            raise Rejected(409, f"bad amount of play: {timesteps}")
        if not (math.isfinite(seconds) and math.isfinite(std) and std > 0 and math.isfinite(reward)):
            raise Rejected(400, "bad numbers")
        if not isinstance(delta, torch.Tensor) or delta.dtype != torch.float32 or tuple(delta.shape) != self.weights.shape:
            raise Rejected(400, "result doesn't fit this bot")
        if not torch.isfinite(delta).all():
            raise Rejected(400, "result contains invalid numbers")
        now = time.time()
        with self.lock:
            m = self.machines.get(machine, {})
            if m.get("blocked"):
                raise Rejected(403, "this machine's results are on hold until they've been reviewed")
            if rid in self.seen:
                return {"points": self.points.of(user), "duplicate": True}
            staleness = self.round - base
            if staleness > MAX_STALENESS:
                # Still count it as active, so merges wait for it. Otherwise a slow machine
                # that falls behind once is never waited for, and stays too late forever.
                self.late[machine] = now
                raise Rejected(409, f"too old: {staleness} versions behind")
            if staleness < 0 or base not in self.published_at:
                raise Rejected(409, "based on a version this server doesn't know")
            self.seen[rid] = None
            if len(self.seen) > REMEMBERED_RESULTS:
                self.seen.popitem(last=False)
            # Can't have worked on this version for longer than it has existed.
            seconds = min(seconds, now - self.published_at[base], MAX_CREDIT_SECONDS)
            result = Result(
                user=user, machine=machine, delta=delta.numpy().copy(), timesteps=timesteps, staleness=staleness,
                trusted=bool(token) and hmac.compare_digest(token, self.trusted_token),
                accepted_before=m.get("accepted", 0),
                meta={"seconds": seconds, "return_std": std, "reward": reward, "at": now, "base": base, "id": rid})
            self.machines.setdefault(machine, {"accepted": 0, "strikes": []}).update(
                user=user, last_seen=now, trusted=result.trusted)
            if hw:
                self.machines[machine]["hw"] = hw
        self.incoming.put(result)
        return {"points": self.points.of(user)}

    def stats(self) -> dict:
        now = time.time()
        with self.lock:
            machines = list(self.machines.values())
            # The project's own machine never sleeps, so it stays off the leaderboard.
            hidden = {m["user"] for m in machines if m.get("blocked") or m.get("trusted")}
        return {
            "system": "swarm", "round": self.round, "total_timesteps": self.total_timesteps,
            "leaderboard": self.points.leaderboard(hidden=hidden),
            "anonymous": self.points.of("anonymous"),
            "machines_ever": len(machines),
            "machines_active": sum(now - m.get("last_seen", 0) < ACTIVE_SECONDS for m in machines),
            "machines_blocked": sum(bool(m.get("blocked")) for m in machines),
        }

    # ---- merge loop, main thread only ----

    def _publish(self):
        body = wire.dump({
            "round": self.round, "weights": torch.from_numpy(self.weights.copy()),
            "keys": self.keys, "return_std": self.return_std, "work": WORK})
        with self.lock:
            self.model_body = body
            self.published_at[self.round] = time.time()
            for r in [r for r in self.published_at if r < self.round - MAX_STALENESS - 1]:
                del self.published_at[r]

    def _active_machines(self) -> int:
        now = time.time()
        with self.lock:
            self.late = {k: t for k, t in self.late.items() if now - t < ACTIVE_SECONDS}
            active = {k for k, m in self.machines.items() if now - m.get("last_seen", 0) < ACTIVE_SECONDS}
            return sum(not self.machines.get(k, {}).get("blocked") for k in active | set(self.late))

    def run_forever(self):
        pending: list[Result] = []
        while not self.stop.is_set():
            try:
                pending.append(self.incoming.get(timeout=0.5))
            except queue.Empty:
                pass
            self._check_guard()
            if not pending:
                continue
            waited = time.time() - pending[0].meta["at"]
            if len({r.machine for r in pending}) >= self._active_machines() or waited >= MERGE_WAIT_SECONDS:
                self.merge(pending)
                pending = []
        if pending:
            self.merge(pending)

    @torch.no_grad()
    def _behaviour_change(self, delta: np.ndarray) -> float:
        """KL between the current bot's choices and the changed bot's, in
        situations from the server's own recent matches."""
        mtime = os.path.getmtime(self._p("situations.npy"))
        if mtime != self.reference_mtime:
            self.reference, self.reference_mtime = torch.from_numpy(np.load(self._p("situations.npy"))), mtime
            self.reference_for = None
        if self.reference_for != self.round:
            self.net.load_state_dict(self.state_dict())
            self.reference_old = torch.log_softmax(self.net.actor(self.reference), -1)
            self.reference_for = self.round
        self.net.load_state_dict(self.state_dict(self.weights + delta))
        new = torch.log_softmax(self.net.actor(self.reference), -1)
        kl = (self.reference_old.exp() * (self.reference_old - new)).sum(-1).mean().item()
        return kl if math.isfinite(kl) else 1e9

    def merge(self, results: list[Result]):
        self.screener.screen(results)
        merged = self.screener.merge(results)
        enforce = self.screener.enforce
        with open(self._p("results.jsonl"), "a") as log:
            for r in results:
                out = enforce and bool(r.flags)
                log.write(json.dumps({
                    "t": round(r.meta["at"]), "round": self.round, "user": r.user, "machine": r.machine[:8],
                    "ts": r.timesteps, "secs": round(r.meta["seconds"], 1), "stale": r.staleness, "trusted": r.trusted,
                    "size": round(r.size_ratio, 3), "behaviour": round(r.behaviour, 5), "drift": round(r.drift, 2),
                    "flags": r.flags, "left_out": out, "reward": round(r.meta["reward"], 6)}) + "\n")
                if r.flags:
                    self._flag(r, out)
                if not out:
                    self.points.credit(r.user, r.meta["seconds"], r.timesteps, r.meta["at"])
                    self.total_timesteps += r.timesteps
                    with self.lock:
                        self.machines[r.machine]["accepted"] += 1
        self.points.save()
        with self.lock:
            machines = json.loads(json.dumps(self.machines))
        write_json(self._p("machines.json"), machines)
        if merged is None:
            print(f"[round {self.round}] nothing usable in {len(results)} result(s)")
            return
        self.weights = (self.weights + merged).astype(np.float32)
        good = [r for r in results if not (enforce and r.flags)]
        std = float(np.median([r.meta["return_std"] for r in good]))
        self.return_std = std if self.return_std is None else self.return_std * 0.98 + 0.02 * min(
            max(std, self.return_std / 2), self.return_std * 2)
        self.round += 1
        self._publish()
        print(f"[round {self.round}] merged {len(good)}/{len(results)} results from {len({r.user for r in good})} user(s), "
              f"{sum(r.timesteps for r in good):,} timesteps, reward {np.mean([r.meta['reward'] for r in good]):.5f}", flush=True)
        if self.round % self.save_every == 0:
            self.save_checkpoint()
        if self.guard_every and self.round - self.guard_round >= self.guard_every and self.guard is None:
            self._start_guard()

    def _flag(self, r: Result, left_out: bool):
        now = time.time()
        with self.lock:
            m = self.machines[r.machine]
            if left_out:
                m["strikes"] = [t for t in m["strikes"] if now - t < STRIKE_WINDOW_SECONDS] + [now]
                # Only someone with a poor record overall: honest machines get the odd flag.
                if len(m["strikes"]) >= STRIKES_TO_BLOCK and len(m["strikes"]) > 0.2 * m["accepted"]:
                    m["blocked"] = True
                    print(f"BLOCKED {r.user} ({r.machine[:8]}): {r.flags}")
        torch.save({"delta": torch.from_numpy(r.delta), "user": r.user, "machine": r.machine, "flags": r.flags,
                    "round": self.round, "meta": r.meta}, os.path.join(self.flagged_dir, f"{int(now * 1000)}-{r.machine[:8]}.pt"))
        for old in sorted(os.listdir(self.flagged_dir))[:-FLAGGED_KEPT]:
            os.remove(os.path.join(self.flagged_dir, old))
        print(f"FLAGGED {r.user} ({r.machine[:8]}): {'; '.join(r.flags)}{'' if left_out else ' (recorded only)'}")

    def state_dict(self, weights: np.ndarray | None = None) -> dict:
        weights = self.weights if weights is None else weights
        out, i = {}, 0
        for k, shape in zip(self.keys, self.shapes):
            n = math.prod(shape)
            out[k] = torch.from_numpy(weights[i:i + n].astype(np.float32)).reshape(shape)
            i += n
        return out

    def save_checkpoint(self):
        d = os.path.join(self.run_dir, str(time.time_ns()))
        os.makedirs(os.path.join(d, "ppo_learner"))
        torch.save(self.state_dict(), os.path.join(d, "ppo_learner", "actor_critic.pt"))
        write_json(os.path.join(d, "progress.json"), {
            "round": self.round, "return_std": self.return_std, "total_timesteps": self.total_timesteps})
        for n in sorted((n for n in os.listdir(self.run_dir) if n.isdigit()), key=int)[:-CHECKPOINTS_KEPT]:
            shutil.rmtree(os.path.join(self.run_dir, n), ignore_errors=True)

    # ---- is the bot still getting better? ----

    def _start_guard(self):
        self.guard_round = self.round
        torch.save(self.state_dict(), self._p("candidate.pt"))
        self.guard = subprocess.Popen(
            ["nice", "-n", "10", sys.executable, os.path.join(HERE, "match.py"), self._p("candidate.pt"), self._p("good.pt"),
             "--games", str(self.guard_games), "--processes", "4", "--seed", str(self.round),
             "--save-situations", self._p("situations.npy")],
            stdout=subprocess.PIPE, text=True)

    def _check_guard(self):
        if self.guard is None or self.guard.poll() is None:
            return
        out, code = self.guard.stdout.read(), self.guard.returncode
        self.guard = None
        try:
            s = json.loads(out)
        except ValueError:
            print(f"Check match failed (exit code {code})")
            return
        new, old = s["a_goals"], s["b_goals"]
        worse = old - new > 3 * math.sqrt(max(1, new + old))  # far beyond luck
        with open(self._p("matches.jsonl"), "a") as f:
            f.write(json.dumps({"t": round(time.time()), "round": self.guard_round, "new": new, "old": old,
                                "no_goal": s["no_goal"], "rolled_back": worse}) + "\n")
        print(f"Check match at round {self.guard_round}: new {new} - {old} previous{' -> ROLLING BACK' if worse else ''}")
        if worse:
            good = torch.load(self._p("good.pt"), weights_only=True)
            self.weights = torch.cat([good[k].reshape(-1) for k in self.keys]).numpy().copy()
            # A jump this size makes all work in progress outdated.
            self.round += MAX_STALENESS + 1
            self._publish()
            self.save_checkpoint()
        else:
            os.replace(self._p("candidate.pt"), self._p("good.pt"))


def make_handler(c: Coordinator):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60

        def log_message(self, *_):
            pass

        def _send(self, code: int, body: bytes | dict):
            if isinstance(body, dict):
                body = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/status":
                self._send(200, c.status())
            elif self.path == "/model":
                with c.lock:
                    body = c.model_body
                self._send(200, body)
            elif self.path == "/stats":
                self._send(200, c.stats())
            elif self.path.split("?")[0] in WEB_FILES or self.path.split("?")[0] == "/live.json":
                self._web(self.path.split("?")[0])
            elif self.path == "/policy":
                self._send(410, {"error": "This worker is too old. Please run the docker command from the README again."})
            else:
                self._send(404, {"error": "not found"})

        def _web(self, path: str):
            if path == "/live.json":
                full = c._p(os.path.join("web", "live.json"))
            else:
                full = os.path.join(HERE, "web", WEB_FILES[path])
            try:
                with open(full, "rb") as f:
                    body = f.read()
            except OSError:
                self._send(404, {"error": "not found"})
                return
            self.send_response(200)
            self.send_header("Content-Type", WEB_TYPES.get(os.path.splitext(full)[1], "application/octet-stream"))
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache" if path == "/live.json" else "max-age=300")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", -1))
            except ValueError:
                length = -1
            if self.path != "/results" or not 0 <= length <= wire.MAX_BYTES:
                self.close_connection = True  # the body is left unread
                self._send(404 if self.path != "/results" else 413, {"error": "not accepted"})
                return
            body = self.rfile.read(length)
            try:
                self._send(200, c.accept(body))
            except Rejected as e:
                self._send(e.code, {"error": str(e)})

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], (ConnectionError, TimeoutError)):
            super().handle_error(request, client_address)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--folder", required=True, help="where everything is saved")
    p.add_argument("--start", help="actor_critic.pt to begin from, the first time")
    p.add_argument("--start-timesteps", type=int, default=0, help="how much play --start was trained on")
    p.add_argument("--observe", action="store_true", help="record flags but merge everything")
    p.add_argument("--play-seconds", type=float)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--guard-every", type=int, default=100, help="rounds between check matches, 0 = never")
    p.add_argument("--guard-games", type=int, default=200)
    args = p.parse_args()
    if args.play_seconds:
        WORK["play_seconds"] = args.play_seconds
    torch.set_num_threads(2)
    c = Coordinator(args.folder, args.start, not args.observe, args.save_every, args.guard_every, args.guard_games,
                    args.start_timesteps)
    server = Server(("0.0.0.0", args.port), make_handler(c))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: c.stop.set())
    signal.signal(signal.SIGINT, lambda *_: c.stop.set())
    print(f"Listening on port {args.port}, round {c.round}", flush=True)
    c.run_forever()
    c.save_checkpoint()
    if c.guard:
        c.guard.terminate()
    print("Saved and stopped.")


if __name__ == "__main__":
    main()
