#!/usr/bin/env python3
"""
Volunteer worker client for the distributed RLBot training server.

Deliberately does NOT depend on rlgym_learn/rlgym_learn_algos -- that
package pulls in a compiled Rust IPC backend this worker never uses, which
would bloat the Docker image contributors download. The actor forward pass
is reimplemented directly in plain torch, matching
rlgym_learn_algos.ppo.actor_critic.discrete_actor.DiscreteFF's architecture
and state_dict key layout exactly (a "model.*"-prefixed nn.Sequential), so
it can load the actor weights the server exports from the real ActorCritic
with no conversion step.
"""
import argparse
import multiprocessing as mp
import os
import select
import socket
import sys
import termios
import time
import tty
import uuid

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# OPENBLAS_NUM_THREADS alone only constrains numpy/BLAS -- torch's own
# intra-op thread pool defaults to one thread per core *per process*. With
# --processes N spawning N independent processes that each also default to
# a full-core-count thread pool, that's N*cores threads fighting over
# `cores` logical CPUs: catastrophic oversubscription for a model this
# tiny, where thread-pool overhead dwarfs the actual forward-pass compute.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import requests
import torch
from torch import nn

torch.set_num_threads(1)  # belt-and-suspenders on top of the env vars above

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import protocol
from rlbot_training.env_config import build_env, probe_obs_action_sizes

HIDDEN_LAYER_SIZES = (256, 256, 256)  # must match rlbot_training/model.py
BATCH_TIMESTEPS = 2000  # flush a trajectory batch at least this often...
BATCH_SECONDS = 60  # ...or this often, whichever comes first -- bounds staleness exposure
POLL_RETRY_SECONDS = 5
POST_RETRIES = 3
DASHBOARD_REFRESH_SECONDS = 1.0
STALE_CONNECTION_SECONDS = 30  # no successful contribution in this long -> flagged in the dashboard

ASCII_BANNER = [
    "  /$$$$$$   /$$$$$$  /$$$$$$$   /$$$$$$  /$$$$$$$$",
    " /$$__  $$ /$$__  $$| $$__  $$ /$$__  $$|__  $$__/",
    "| $$  \\__/| $$  \\__/| $$  \\ $$| $$  \\ $$   | $$   ",
    "| $$      |  $$$$$$ | $$$$$$$ | $$  | $$   | $$   ",
    "| $$       \\____  $$| $$__  $$| $$  | $$   | $$   ",
    "| $$    $$ /$$  \\ $$| $$  \\ $$| $$  | $$   | $$   ",
    "|  $$$$$$/|  $$$$$$/| $$$$$$$/|  $$$$$$/   | $$   ",
    " \\______/  \\______/ |_______/  \\______/    |__/   ",
]

# 24-bit-color banner styling. Rotates through palettes while the worker
# runs (purely cosmetic -- "bright" colors the solid $ strokes, "mid" the
# thinner /\_| structural strokes) so long training sessions aren't stuck
# looking at the same color forever.
PALETTES = {
    "cyan":   {"bright": (85, 255, 255),  "mid": (0, 170, 170)},
    "green":  {"bright": (100, 255, 120), "mid": (0, 170, 65)},
    "red":    {"bright": (255, 105, 105), "mid": (190, 35, 35)},
    "purple": {"bright": (210, 125, 255), "mid": (135, 45, 190)},
    "orange": {"bright": (255, 185, 100), "mid": (195, 100, 20)},
    "blue":   {"bright": (100, 180, 255), "mid": (25, 105, 200)},
    "pink":   {"bright": (255, 125, 195), "mid": (195, 55, 130)},
    "gold":   {"bright": (255, 220, 100), "mid": (190, 140, 20)},
}
PALETTE_ORDER = list(PALETTES)
PALETTE_HOLD_SECONDS = 180  # spend a few minutes on each palette before cycling
_BANNER_FILL_CHARS = "$"  # solid strokes of the FIGlet font
_BANNER_EDGE_CHARS = "/\\_|"  # thinner structural strokes
_ANSI_RESET = "\x1b[0m"


def _ansi_fg(rgb):
    return f"\x1b[38;2;{rgb[0]};{rgb[1]};{rgb[2]}m"


def current_palette_name(now: float = None) -> str:
    now = time.time() if now is None else now
    return PALETTE_ORDER[int(now // PALETTE_HOLD_SECONDS) % len(PALETTE_ORDER)]


def colorize_banner(palette_name: str) -> list:
    palette = PALETTES[palette_name]
    bright, mid = _ansi_fg(palette["bright"]), _ansi_fg(palette["mid"])
    colored_lines = []
    for line in ASCII_BANNER:
        parts = []
        current_color = None
        for ch in line:
            color = bright if ch in _BANNER_FILL_CHARS else mid if ch in _BANNER_EDGE_CHARS else None
            if color != current_color:
                parts.append(_ANSI_RESET if color is None else color)
                current_color = color
            parts.append(ch)
        parts.append(_ANSI_RESET)
        colored_lines.append("".join(parts))
    return colored_lines


class Actor(nn.Module):
    def __init__(self, obs_size: int, action_size: int):
        super().__init__()
        layers = []
        prev = obs_size
        for size in HIDDEN_LAYER_SIZES:
            layers += [nn.Linear(prev, size), nn.ReLU()]
            prev = size
        layers += [nn.Linear(prev, action_size), nn.Softmax(dim=-1)]
        self.model = nn.Sequential(*layers)

    @torch.no_grad()
    def get_actions(self, obs_batch: torch.Tensor):
        probs = self.model(obs_batch)
        action = torch.multinomial(probs, 1, True)
        log_prob = torch.log(probs).gather(-1, action)
        return action, log_prob.squeeze(-1)


def fetch_policy(session: requests.Session, server: str, actor: Actor) -> int:
    resp = session.get(f"{server}/policy", timeout=15)
    resp.raise_for_status()
    snapshot = protocol.load_bytes(resp.content, expected_type=protocol.PolicySnapshot)
    actor.load_state_dict(snapshot.actor_state_dict)
    return snapshot.version


def post_batch(session: requests.Session, server: str, batch: protocol.TrajectoryBatch, quiet: bool = False) -> bool:
    payload = protocol.dump_bytes(batch)
    for attempt in range(POST_RETRIES):
        try:
            resp = session.post(f"{server}/trajectories", data=payload, timeout=30)
        except requests.RequestException as e:
            if not quiet:
                print(f"[worker] POST failed ({e}), retry {attempt + 1}/{POST_RETRIES}")
            time.sleep(2**attempt)
            continue
        if resp.status_code == 200:
            return True
        if not quiet:
            print(f"[worker] server rejected batch: {resp.status_code} {resp.text}")
        return False  # rejection (stale/invalid) -- retrying the same batch won't help
    return False


def fresh_buffers(agents):
    return {a: {"obs": [], "actions": [], "log_probs": [], "rewards": []} for a in agents}


def worker_loop(
    server: str,
    contributor_id: str,
    worker_idx: int,
    stats=None,
    pause_event=None,
    quiet: bool = False,
):
    # `stats`/`pause_event` are only set when main() is driving the live
    # dashboard (interactive terminal); `quiet` mirrors that so this worker
    # stops printing its own log lines and reports through `stats` instead
    # -- otherwise the dashboard's screen redraws and N worker processes'
    # print()s would race on the same stdout and garble each other.
    def report(**fields):
        if stats is not None:
            current = dict(stats.get(worker_idx, {}))
            current.update(fields)
            stats[worker_idx] = current

    obs_size, action_size = probe_obs_action_sizes()
    actor = Actor(obs_size, action_size)
    actor.eval()

    # One Session per process, reused for every request -- plain
    # requests.get/post each open a brand-new TCP connection and discard it,
    # which is wasteful even locally and a full extra WAN round-trip for
    # remote workers. Session keeps one connection alive across requests
    # (paired with the server's HTTP/1.1 handler, which is what actually
    # allows keep-alive instead of closing after every response).
    session = requests.Session()

    report(status="connecting")
    policy_version = None
    while policy_version is None:
        try:
            policy_version = fetch_policy(session, server, actor)
        except requests.RequestException as e:
            if not quiet:
                print(f"[worker {worker_idx}] can't reach server yet ({e}), retrying...")
            time.sleep(POLL_RETRY_SECONDS)

    report(status="running", policy_version=policy_version)

    env = build_env()
    obs_dict = env.reset()
    agents = list(obs_dict.keys())
    buffers = fresh_buffers(agents)
    batch_start = time.time()
    session_total = 0
    consecutive_failures = 0

    while True:
        if pause_event is not None and pause_event.is_set():
            report(status="paused")
            time.sleep(0.5)
            batch_start = time.time()  # don't count paused time against the next flush's BATCH_SECONDS
            continue

        obs_batch = torch.as_tensor(
            np.asarray([obs_dict[a] for a in agents]), dtype=torch.float32
        )
        action, log_prob = actor.get_actions(obs_batch)
        action_dict = {a: action[i].numpy() for i, a in enumerate(agents)}

        for i, a in enumerate(agents):
            buffers[a]["obs"].append(obs_dict[a])
            buffers[a]["actions"].append(action_dict[a])
            buffers[a]["log_probs"].append(log_prob[i].item())

        next_obs_dict, reward_dict, terminated_dict, truncated_dict = env.step(action_dict)
        for a in agents:
            buffers[a]["rewards"].append(float(reward_dict[a]))

        episode_done = all(terminated_dict.get(a) or truncated_dict.get(a) for a in agents)
        natural_truncated = {a: truncated_dict.get(a, False) for a in agents}

        n_steps = len(buffers[agents[0]]["obs"])
        elapsed = time.time() - batch_start
        should_flush = episode_done or n_steps >= BATCH_TIMESTEPS or elapsed >= BATCH_SECONDS

        if should_flush:
            trajectories = []
            batch_timesteps = 0
            for a in agents:
                b = buffers[a]
                batch_timesteps += len(b["obs"])
                final_obs = next_obs_dict.get(a, obs_dict[a])
                trajectories.append(
                    protocol.RawTrajectory(
                        agent_id=a,
                        obs=torch.as_tensor(np.asarray(b["obs"]), dtype=torch.float32),
                        actions=torch.as_tensor(np.asarray(b["actions"]), dtype=torch.int64),
                        log_probs=torch.as_tensor(b["log_probs"], dtype=torch.float32),
                        rewards=torch.as_tensor(b["rewards"], dtype=torch.float32),
                        final_obs=torch.as_tensor(final_obs, dtype=torch.float32),
                        # Any flush that isn't a genuine env episode end is,
                        # by construction, a truncation -- GAE bootstraps
                        # off final_val_pred either way, so this is safe.
                        truncated=natural_truncated[a] if episode_done else True,
                    )
                )
            batch = protocol.TrajectoryBatch(
                policy_version=policy_version,
                contributor_id=contributor_id,
                timesteps=batch_timesteps,
                trajectories=trajectories,
            )
            if post_batch(session, server, batch, quiet=quiet):
                session_total += batch_timesteps
                consecutive_failures = 0
                report(
                    status="running",
                    cumulative_steps=session_total,
                    last_success_ts=time.time(),
                    consecutive_failures=0,
                )
                if not quiet:
                    print(
                        f"[worker {worker_idx}] contributed {batch_timesteps} steps "
                        f"(session total {session_total})"
                    )
            else:
                consecutive_failures += 1
                report(status="reconnecting", consecutive_failures=consecutive_failures)

            try:
                policy_version = fetch_policy(session, server, actor)
                report(policy_version=policy_version)
            except requests.RequestException as e:
                if not quiet:
                    print(f"[worker {worker_idx}] couldn't refresh policy ({e}), keeping current weights")

            batch_start = time.time()

        if episode_done:
            obs_dict = env.reset()
            agents = list(obs_dict.keys())
            buffers = fresh_buffers(agents)
        else:
            obs_dict = next_obs_dict
            if should_flush:
                buffers = fresh_buffers(agents)


def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def run_dashboard(stats, pause_event, procs, contributor_id, server_url, n_processes, start_time):
    """
    Live status screen + [P]ause/[Q]uit keyboard control for an interactive
    terminal. Pausing sets a shared Event that every worker subprocess
    checks (see worker_loop) and idles on -- weights stay loaded and the
    connection stays warm, it just stops stepping the env -- so resuming is
    instant instead of re-handshaking with the server from scratch.
    """
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    prev_total = 0
    prev_tick = start_time
    try:
        tty.setcbreak(fd)
        while True:
            ready, _, _ = select.select([sys.stdin], [], [], DASHBOARD_REFRESH_SECONDS)
            if ready:
                ch = sys.stdin.read(1)
                if ch in ("q", "Q"):
                    break
                if ch in ("p", "P"):
                    if pause_event.is_set():
                        pause_event.clear()
                    else:
                        pause_event.set()

            now = time.time()
            snapshot = dict(stats)
            total_steps = sum(w.get("cumulative_steps", 0) for w in snapshot.values())
            dt = now - prev_tick
            steps_per_sec = (total_steps - prev_total) / dt if dt > 0 else 0.0
            prev_total, prev_tick = total_steps, now

            running = sum(1 for w in snapshot.values() if w.get("status") == "running")
            paused = sum(1 for w in snapshot.values() if w.get("status") == "paused")
            reconnecting = sum(1 for w in snapshot.values() if w.get("status") == "reconnecting")
            connecting = n_processes - running - paused - reconnecting

            policy_versions = [w["policy_version"] for w in snapshot.values() if w.get("policy_version") is not None]
            policy_version = max(policy_versions) if policy_versions else "-"

            successes = [w["last_success_ts"] for w in snapshot.values() if w.get("last_success_ts")]
            if successes:
                age = now - max(successes)
                connection = (
                    f"OK (last contribution {age:.0f}s ago)"
                    if age < STALE_CONNECTION_SECONDS
                    else f"STALE (no contribution in {age:.0f}s)"
                )
            else:
                connection = "CONNECTING..."
            total_failures = sum(w.get("consecutive_failures", 0) for w in snapshot.values())
            if total_failures:
                connection += f" -- {total_failures} workers retrying"

            paused_now = pause_event.is_set()

            lines = colorize_banner(current_palette_name()) + [
                "",
                "DISTRIBUTED TRAINING -- WORKER",
                "",
                f"CONTRIBUTING AS:     {contributor_id}",
                f"SERVER:              {server_url}",
                f"TIME IN SESSION:     {format_duration(now - start_time)}",
                f"WORKERS DEPLOYED:    {n_processes} "
                f"({running} running, {paused} paused, {reconnecting} reconnecting, {connecting} connecting)",
                f"STEPS THIS SESSION:  {total_steps:,}",
                f"THROUGHPUT:          {steps_per_sec:,.0f} steps/sec",
                f"POLICY VERSION:      {policy_version}",
                f"CONNECTION:          {connection}",
                "",
            ]
            if paused_now:
                lines.append("-- PAUSED --")
                lines.append("")
            lines.append("[P] TO RESUME" if paused_now else "[P] TO PAUSE")
            lines.append("[Q] TO QUIT")

            sys.stdout.write("\x1b[2J\x1b[H" + "\n".join(lines) + "\n")
            sys.stdout.flush()
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
        for proc in procs:
            proc.terminate()
        for proc in procs:
            proc.join(timeout=5)
        print("\nStopped.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", required=True, help="host:port of the distributed training server, no scheme")
    p.add_argument("--name", default=None, help="display name for the leaderboard; defaults to hostname-<random>")
    p.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    args = p.parse_args()

    server_url = args.server if args.server.startswith("http") else f"http://{args.server}"
    contributor_id = args.name or f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"

    # Needs BOTH: a tty to repaint in place, and stdin attached to read
    # P/Q keystrokes (`docker run -it ...`, not just a bare `docker run`).
    # If either is missing (piped/redirected output, `docker run -d`, mc-
    # server's own detached instance), fall back to the plain log lines
    # below -- that's what makes this change safe for non-interactive use.
    use_dashboard = sys.stdin.isatty() and sys.stdout.isatty()

    print(
        f"Starting {args.processes} worker process(es), contributing as "
        f"'{contributor_id}', server={server_url}"
    )

    manager = mp.Manager() if use_dashboard else None
    stats = (
        manager.dict({i: {"status": "starting"} for i in range(args.processes)})
        if use_dashboard
        else None
    )
    pause_event = mp.Event() if use_dashboard else None

    if use_dashboard:
        print("Interactive terminal detected -- switching to the live dashboard ([P] pause, [Q] quit)...")
        time.sleep(1.5)

    procs = [
        mp.Process(
            target=worker_loop,
            args=(server_url, contributor_id, i),
            kwargs={"stats": stats, "pause_event": pause_event, "quiet": use_dashboard},
            daemon=True,
        )
        for i in range(args.processes)
    ]
    for proc in procs:
        proc.start()

    if use_dashboard:
        run_dashboard(stats, pause_event, procs, contributor_id, server_url, args.processes, time.time())
    else:
        try:
            for proc in procs:
                proc.join()
        except KeyboardInterrupt:
            for proc in procs:
                proc.terminate()


if __name__ == "__main__":
    main()
