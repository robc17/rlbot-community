#!/usr/bin/env python3
"""
CSBot contributor: plays matches, learns from them on this computer, and sends
the server how the bot should change.

One round, about a minute: get the current bot, play on every core for
`play_seconds`, learn from those matches, send the change (about 1 MB), repeat.
The matches themselves never leave this computer.
"""
import argparse
import multiprocessing as mp
import os
import random
import select
import sys
import threading
import time
import uuid
from collections import deque

# One thread per playing process; the learning step raises its own limit.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import requests
import torch

import settings
import updater
import wire
from learning import DEVICE, Learner, Player, device_name, new_net, return_stats
from worker_version import DEPS_VERSION, WORKER_VERSION

DEFAULT_SERVER = "rlbot.playit.plus:54664"
MIN_TIMESTEPS = 5_000  # the server's minimum
SEND_GIVE_UP_SECONDS = 10 * 60
UPDATE_POLL_SECONDS = 60
UPDATE_RETRY_SECONDS = 30 * 60
DRAIN_SECONDS = 180
# Bounds on what the server may ask for.
LIMITS = {"play_seconds": (5, 600), "max_timesteps": (10_000, 2_000_000), "epochs": (1, 10), "lr": (1e-6, 1e-2), "ent_coef": (0, 0.1)}

HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "logo"), encoding="utf-8") as _f:
    LOGO_LINES = _f.read().splitlines()
GRAPH_CHARS = "⣀⣄⣤⣦⣶⣷⣿"
GRAPH_WIDTH = 45

NO_USER_HELP = """{reason}

Choose one of these and run it again (add it to the end of the docker command):

  -user YOUR_NAME    get credit on the leaderboard. Your name is remembered,
                     so next time you can leave this out.
  -anon              contribute without a name.
{volume}"""
VOLUME_HELP = """
Note: names can't be remembered right now, because the command is missing
`-v csbot:/data`. Copy the full command from the README to fix that.
"""


# ---------------------------------------------------------------- hardware


def hardware(processes: int, arenas: int) -> dict:
    """What this computer is, for the server's public totals (cores, GPUs). No names or addresses."""
    threads = os.cpu_count() or 1
    cpu, cores = "", set()
    try:
        with open("/proc/cpuinfo") as f:
            phys = core = None
            for line in f:
                key, _, value = line.partition(":")
                key, value = key.strip(), value.strip()
                if key == "model name" and not cpu:
                    cpu = value
                elif key == "physical id":
                    phys = value
                elif key == "core id":
                    core = value
                elif not key and core is not None:
                    cores.add((phys, core))
                    phys = core = None
            if core is not None:
                cores.add((phys, core))
    except OSError:
        pass
    if not cpu:
        import platform
        cpu = platform.processor()
    sockets = len({phys for phys, _ in cores if phys is not None})
    return {"cores": len(cores) or threads, "threads": threads, "sockets": sockets or 1, "processes": processes, "arenas": arenas,
            "cpu": cpu[:100], "gpu": DEVICE.type == "cuda", "device": device_name()[:80],
            "os": sys.platform, "worker_version": WORKER_VERSION}


# ---------------------------------------------------------------- playing


def player_process(conn, stop_early, seed, arenas):
    torch.set_num_threads(1)
    net, player = new_net(), Player(seed, arenas)
    while True:
        try:
            job = conn.recv()
        except EOFError:
            return
        net.load_state_dict({k: torch.from_numpy(v) for k, v in job["state"].items()})
        conn.send(player.play(net, job["seconds"], job["max_timesteps"], stop_early.is_set))


class Players:
    def __init__(self, count: int, arenas: int = 1):
        ctx = mp.get_context("spawn")
        self.stop_early = ctx.Event()
        self.conns, self.procs = [], []
        for _ in range(count):
            ours, theirs = ctx.Pipe()
            proc = ctx.Process(target=player_process, args=(theirs, self.stop_early, uuid.uuid4().int % 2**31, arenas), daemon=True)
            proc.start()
            theirs.close()  # so a dead player shows up as EOFError here
            self.conns.append(ours)
            self.procs.append(proc)

    def start(self, net, seconds: float, max_timesteps: int):
        """Start every process playing with a copy of `net`; `net` can be changed straight after."""
        state = {k: v.numpy().copy() for k, v in net.state_dict().items()}
        job = {"state": state, "seconds": seconds, "max_timesteps": max(2, max_timesteps // len(self.conns))}
        for c in self.conns:
            c.send(job)

    def collect(self) -> list[dict]:
        return [t for c in self.conns for t in c.recv()]

    def play(self, net, seconds: float, max_timesteps: int) -> list[dict]:
        self.start(net, seconds, max_timesteps)
        return self.collect()

    def close(self):
        for p in self.procs:
            p.terminate()


# ---------------------------------------------------------------- the round loop


class Stopped(Exception):
    pass


class Contributor(threading.Thread):
    """Does the rounds; the main thread only shows the screen."""

    def __init__(self, server: str, user: str, machine: str, processes: int, token: str, quiet: bool, arenas: int = 16,
                 overlap: bool = True):
        super().__init__(daemon=True)
        # With a GPU, learn from one round's matches while the cores play the next.
        self.overlap = overlap and DEVICE.type == "cuda"
        self.hw = hardware(processes, arenas)
        self.server, self.user, self.machine, self.token, self.quiet = server, user, machine, token, quiet
        self.processes = processes
        self.arenas = arenas
        self.session = requests.Session()
        self.pause, self.drain = threading.Event(), threading.Event()
        self.error: BaseException | None = None
        self.status, self.problem = "starting", ""
        self.round: int | None = None
        self.sent = self.timesteps = 0
        self.speed = 0.0
        self.last_sent: float | None = None
        self.points: dict = {}
        self.first_points: float | None = None

    def say(self, text: str):
        if not self.quiet:
            print(f"[csbot] {text}", flush=True)

    def run(self):
        players = None
        try:
            players = Players(self.processes, self.arenas)
            self._loop(players)
        except Stopped:
            pass
        except BaseException as e:
            self.error = e
        finally:
            if players:
                players.close()

    def _sleep(self, seconds: float):
        if self.drain.wait(seconds):
            raise Stopped

    def get_bot(self) -> dict:
        delay = 2
        while True:
            try:
                resp = self.session.get(f"{self.server}/model", timeout=30)
                resp.raise_for_status()
                return wire.load(resp.content)
            except Exception as e:
                self.status, self.problem = "reconnecting", "can't reach the server"
                self.say(f"can't reach the server, trying again in {delay}s ({type(e).__name__})")
            self._sleep(delay + random.random())
            delay = min(delay * 2, 30)

    def send(self, result: dict) -> bool:
        body, deadline, delay = wire.dump(result), time.monotonic() + SEND_GIVE_UP_SECONDS, 2
        while True:
            try:
                resp = self.session.post(f"{self.server}/results", data=body, timeout=60)
                if resp.status_code == 200:
                    self.points = resp.json().get("points", {})
                    if self.first_points is None:
                        self.first_points = self.points.get("points", 0.0)
                    self.problem = ""
                    return True
                try:
                    self.problem = str(resp.json().get("error"))[:200]
                except ValueError:
                    self.problem = f"server error {resp.status_code}"
                if resp.status_code < 500:
                    self.say(f"result not used: {self.problem}")
                    if resp.status_code == 403:
                        self._sleep(300)
                    return False
            except requests.RequestException:
                self.status, self.problem = "reconnecting", "can't reach the server; your result is kept"
                self.say(f"couldn't send yet, trying again in {delay}s")
            if time.monotonic() > deadline:
                return False
            time.sleep(delay + random.random())  # result_id stops a retry counting twice
            delay = min(delay * 2, 30)

    def _loop(self, players: Players):
        net = new_net()
        learner = Learner(net)
        pending = None  # a round played, not learned from yet (overlap only)
        while not self.drain.is_set():
            if self.pause.is_set():
                if pending:
                    pending = self._learn_and_send(learner, net, pending)
                self.status = "paused"
                time.sleep(0.5)
                continue
            players.stop_early.clear()
            bot = self.get_bot()
            work = {k: min(max(type(lo)(bot["work"][k]) if k in ("max_timesteps", "epochs") else float(bot["work"][k]), lo), hi)
                    for k, (lo, hi) in LIMITS.items()}
            base = bot["weights"]
            if not self._load(net, base, bot["keys"]):
                self.status, self.problem = "waiting", "the bot has changed shape; waiting for an update"
                pending = None
                self._sleep(60)
                continue
            self.round = int(bot["round"])

            self.status = "playing"
            started = time.monotonic()
            players.start(net, work["play_seconds"], work["max_timesteps"])
            if pending:
                self.status = "playing and learning"
                pending = self._learn_and_send(learner, net, pending)
                self.status = "playing"
            trajectories = players.collect()
            played = time.monotonic() - started
            timesteps = sum(len(t["rew"]) for t in trajectories)
            self.speed = timesteps / played
            if timesteps < MIN_TIMESTEPS:
                if not (self.pause.is_set() or self.drain.is_set()):
                    self.say("this computer is too busy to play enough matches this round")
                continue
            done = {"trajectories": trajectories, "base": base, "keys": bot["keys"], "round": self.round,
                    "return_std": bot["return_std"], "work": work, "started": started, "played": played,
                    "timesteps": timesteps}
            if self.overlap and not self.drain.is_set():
                pending = done
            else:
                self._learn_and_send(learner, net, done)
        if pending:
            self._learn_and_send(learner, net, pending)

    @staticmethod
    def _load(net, base, keys) -> bool:
        shapes = {k: v.shape for k, v in net.state_dict().items()}
        if list(shapes) != list(keys) or base.numel() != sum(s.numel() for s in shapes.values()):
            return False
        parts = base.split([s.numel() for s in shapes.values()])
        net.load_state_dict({k: p.reshape(s) for (k, s), p in zip(shapes.items(), parts)})
        return True

    def _learn_and_send(self, learner, net, done: dict) -> None:
        """Learn from a round's matches, starting from the bot they were played with, and send the change."""
        if not self.overlap:
            self.status = "learning"
        torch.set_num_threads(1 if self.overlap else self.processes)
        self._load(net, done["base"], done["keys"])
        trajectories, work = done["trajectories"], done["work"]
        _, std = return_stats(trajectories)
        std = max(std, 1e-4)
        learner.learn(trajectories, float(done["return_std"] or std), work["epochs"], work["lr"], work["ent_coef"])
        delta = torch.cat([v.reshape(-1) for v in net.state_dict().values()]) - done["base"]

        if not self.overlap:
            self.status = "sending"
        now = time.monotonic()
        # Rounds overlap: credit the time since the last result, not the round's whole span.
        seconds = now - max(done["started"], self.last_sent or 0.0)
        result = {
            "user": self.user, "machine": self.machine, "token": self.token, "result_id": uuid.uuid4().hex,
            "base_round": done["round"], "timesteps": done["timesteps"], "seconds": seconds,
            "return_std": std, "reward": float(np.mean(np.concatenate([t["rew"] for t in trajectories]))),
            "delta": delta, "hw": self.hw}
        if self.send(result):
            self.sent += 1
            self.timesteps += done["timesteps"]
            self.last_sent = time.monotonic()
            self.say(f"round {done['round']}: played {done['timesteps']:,} steps in {done['played']:.0f}s, "
                     f"{time.monotonic() - done['started']:.0f}s in all; {self.user} has {self.points.get('points', 0):,} points")
        return None

    def finish(self):
        """Hand in what's been played so far, then stop."""
        self.drain.set()


# ---------------------------------------------------------------- updates


def watch_for_update(server: str, state: dict, say):
    session = requests.Session()
    while True:
        time.sleep(UPDATE_POLL_SECONDS * (1 + random.random()))  # spread volunteers out
        try:
            resp = session.get(f"{server}/status", timeout=10)
            resp.raise_for_status()
            if int(resp.json().get("worker_version", 0)) <= WORKER_VERSION:
                continue
        except (requests.RequestException, ValueError, TypeError):
            continue
        try:
            version = updater.prepare(WORKER_VERSION, DEPS_VERSION)
            if version is not None:
                state["ready"] = version
                return
        except updater.NeedsRestart:
            state["message"] = "A new version is out. Please quit and run the same docker command again."
            say(state["message"])
            return
        except Exception as e:  # any problem: keep contributing on this version
            say(f"couldn't update, carrying on with version {WORKER_VERSION}: {e}")
        time.sleep(UPDATE_RETRY_SECONDS)


def self_test():
    """Run by updater.py on a downloaded version before switching to it."""
    net = new_net()
    before = torch.cat([v.reshape(-1).clone() for v in net.state_dict().values()])
    trajectories = Player(1).play(net, 60, 400)
    Learner(net).learn(trajectories, max(return_stats(trajectories)[1], 1e-4), epochs=1)
    delta = torch.cat([v.reshape(-1) for v in net.state_dict().values()]) - before
    assert torch.isfinite(delta).all() and delta.abs().sum() > 0
    wire.load(wire.dump({"delta": delta}))
    print("self-test ok")


# ---------------------------------------------------------------- screen


def duration(seconds: float) -> str:
    m, s = divmod(max(0, int(seconds)), 60)
    h, m = divmod(m, 60)
    return f"{h}h {m}m" if h else f"{m}m {s}s" if m else f"{s}s"


def screen_lines(c: Contributor, started: float, graph, update_state: dict) -> list[str]:
    doing = {
        "starting": "getting ready...", "playing": "playing matches", "learning": "learning from your matches",
        "playing and learning": "playing matches and learning from the last ones",
        "sending": "sending what your computer learned", "paused": "paused", "reconnecting": "reconnecting...",
    }.get(c.status, c.status)
    points = c.points.get("points", 0.0)
    streak = c.points.get("streak", 0)
    connection = c.problem or (f"OK (last result {duration(time.monotonic() - c.last_sent)} ago)" if c.last_sent else "OK")
    name = "anonymous (no leaderboard)" if c.user == "anonymous" else c.user
    lines = LOGO_LINES + [
        "", "".join(graph), "",
        f"CONTRIBUTING AS:     {name}",
        f"RIGHT NOW:           {doing}",
        f"YOUR POINTS:         {points:,.1f}"
        + (f"  (+{points - c.first_points:,.1f} this session)" if c.first_points is not None else "  (first points arrive in a minute or two)"),
        f"STREAK:              {streak} day{'' if streak == 1 else 's'}" + ("" if streak else "  (an hour a day builds a streak bonus)"),
        "",
        f"TIME IN SESSION:     {duration(time.monotonic() - started)}",
        f"RESULTS SENT:        {c.sent:,}",
        f"SPEED:               {c.speed:,.0f} steps/sec on {c.processes} process{'' if c.processes == 1 else 'es'}",
        f"BOT VERSION:         {'-' if c.round is None else c.round}",
        f"WORKER VERSION:      {WORKER_VERSION}",
        f"CONNECTION:          {connection}", ""]
    if "message" in update_state:
        lines += [update_state["message"], ""]
    if c.pause.is_set():
        lines += ["-- PAUSED --", ""]
    return lines + ["[P] TO RESUME" if c.pause.is_set() else "[P] TO PAUSE", "[Q] TO QUIT"]


def wait_until_handed_in(c: Contributor):
    c.finish()
    c.join(DRAIN_SECONDS)


def run_screen(c: Contributor, update_state: dict) -> bool:
    """True if it stopped to switch to a new version."""
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    started = time.monotonic()
    graph = deque((random.choice(GRAPH_CHARS) for _ in range(GRAPH_WIDTH)), maxlen=GRAPH_WIDTH)
    try:
        tty.setcbreak(fd)
        while c.is_alive():
            if select.select([sys.stdin], [], [], 1.0)[0]:
                key = sys.stdin.read(1).lower()
                if key == "q":
                    break
                if key == "p":
                    c.pause.clear() if c.pause.is_set() else c.pause.set()
            if "ready" in update_state:
                print(f"\nUpdating to version {update_state['ready']}: finishing this round, then restarting...")
                wait_until_handed_in(c)
                return True
            graph.append(random.choice(GRAPH_CHARS) if c.status in ("playing", "learning", "playing and learning") else GRAPH_CHARS[0])
            sys.stdout.write("\x1b[2J\x1b[H" + "\n".join(screen_lines(c, started, graph, update_state)) + "\n")
            sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
    if c.error is None:
        print("\nStopped. Thanks for helping!")
    return False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    who = p.add_mutually_exclusive_group()
    who.add_argument("-user", "--user", "--name", dest="user", metavar="NAME", help="your leaderboard name; remembered for next time")
    who.add_argument("-anon", "-anonymous", "--anon", "--anonymous", dest="anonymous", action="store_true", help="contribute without a name")
    p.add_argument("--processes", type=int, default=os.cpu_count() or 1, help="cores to use (default: all)")
    p.add_argument("--arenas", type=int, default=16, help="arenas per process; their moves are chosen together (default: 16)")
    p.add_argument("--no-overlap", action="store_true", help="with a GPU, don't learn while the next round plays")
    p.add_argument("--server", default=DEFAULT_SERVER, help=argparse.SUPPRESS)
    p.add_argument("--no-auto-update", action="store_true", default=bool(os.environ.get("RLBOT_NO_AUTO_UPDATE")),
                   help="never switch to a newer version while running")
    p.add_argument("--self-test", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if args.processes < 1:
        p.error("--processes must be at least 1")
    if args.arenas < 1:
        p.error("--arenas must be at least 1")

    try:
        user, source = settings.resolve_user(args.user, args.anonymous)
    except settings.NoUser as e:
        if HERE.startswith(updater.UPDATE_ROOT):
            # Updated in place from a version that didn't need a name: don't
            # stop someone's contribution halfway.
            user, source = "anonymous", "anonymous"
        else:
            print(NO_USER_HELP.format(reason=e, volume="" if settings.will_persist() else VOLUME_HELP))
            sys.exit(2)
    if source == "given" and not settings.will_persist():
        print("Your name won't be remembered: the command is missing `-v csbot:/data` (see the README).")
        time.sleep(3)

    server = args.server if args.server.startswith("http") else f"http://{args.server}"
    with_screen = sys.stdin.isatty() and sys.stdout.isatty()
    print(f"Contributing as '{user}'{' (remembered from last time)' if source == 'saved' else ''} "
          f"with {args.processes} process(es), learning on {device_name()}...", flush=True)

    c = Contributor(server, user, settings.machine_id(), args.processes, os.environ.get("CSBOT_TOKEN", ""), quiet=with_screen, arenas=args.arenas,
                    overlap=not args.no_overlap)
    update_state: dict = {}
    if not args.no_auto_update:
        threading.Thread(target=watch_for_update, args=(server, update_state, c.say), daemon=True).start()
    c.start()

    updating = False
    if with_screen:
        updating = run_screen(c, update_state)
    else:
        try:
            while c.is_alive() and not updating:
                c.join(1)
                if "ready" in update_state:
                    c.say(f"switching to version {update_state['ready']}")
                    wait_until_handed_in(c)
                    updating = True
        except KeyboardInterrupt:
            pass
    if c.error is not None:
        print(f"Something went wrong: {c.error!r}", file=sys.stderr)
        sys.exit(1)
    if updating:
        sys.exit(updater.UPDATE_EXIT_CODE)


if __name__ == "__main__":
    main()
