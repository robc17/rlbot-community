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
import random
import select
import socket
import sys
import termios
import threading
import time
import tty
import uuid
from collections import deque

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
import updater
from worker_version import DEPS_VERSION, WORKER_VERSION
from rlbot_training.env_config import build_env, probe_obs_action_sizes

HIDDEN_LAYER_SIZES = (256, 256, 256)  # must match rlbot_training/model.py
BATCH_TIMESTEPS = 2000  # flush a trajectory batch at least this often...
BATCH_SECONDS = 60  # ...or this often, whichever comes first -- bounds staleness exposure
POLL_RETRY_SECONDS = 5
# Keep offering a finished batch for this long if the server is full or
# restarting. While that happens the worker waits instead of playing on.
POST_GIVE_UP_SECONDS = 10 * 60
MAX_RETRY_DELAY_SECONDS = 10
FULL_POLL_SECONDS = 3
# Short waits are normal and not worth alarming a volunteer about.
WAIT_NOTICE_SECONDS = 20
CATCHING_UP_MESSAGE = "Training paused until the server catches up... (resumes automatically)"
BACKUP_POLL_SECONDS = 1
UPDATE_POLL_SECONDS = 60
UPDATE_RETRY_SECONDS = 30 * 60  # after a failed update, so GitHub isn't hammered
# Time for every process to hand in its matches before switching versions.
DRAIN_SECONDS = 120
BACKUP_UNREACHABLE_SECONDS = 15
DASHBOARD_REFRESH_SECONDS = 1.0
STALE_CONNECTION_SECONDS = 30  # no successful contribution in this long -> flagged in the dashboard

# Static, pre-colored ASCII logo -- kept in its own file (not inlined here)
# so it can be swapped out without touching worker.py.
LOGO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo")
with open(LOGO_PATH, encoding="utf-8") as _f:
    LOGO_LINES = _f.read().splitlines()

# Scrolling braille-fill activity graph, cosmetic only (not wired to real
# CPU/throughput stats) -- new random column added each dashboard tick,
# oldest falls off the left, so it reads like a live sparkline.
GRAPH_CHARS = ["⣀", "⣄", "⣤", "⣦", "⣶", "⣷", "⣿"]
GRAPH_WIDTH = 45


def new_activity_graph() -> deque:
    return deque((random.choice(GRAPH_CHARS) for _ in range(GRAPH_WIDTH)), maxlen=GRAPH_WIDTH)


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


def post_batch(
    session: requests.Session, server: str, batch: protocol.TrajectoryBatch, quiet: bool = False, on_wait=None
) -> bool:
    payload = protocol.dump_bytes(batch)
    deadline = time.monotonic() + POST_GIVE_UP_SECONDS
    delay = 1
    while True:
        try:
            resp = session.post(f"{server}/trajectories", data=payload, timeout=30)
            if resp.status_code == 200:
                return True
            problem = f"{resp.status_code} {resp.text}"
            full = resp.status_code == 503
            if not full:
                if not quiet:
                    print(f"[worker] server rejected batch: {problem}")
                return False  # stale/invalid -- retrying the same batch won't help
        except requests.RequestException as e:
            problem, full = f"POST failed ({e})", False
        if time.monotonic() >= deadline:
            if not quiet:
                print(f"[worker] giving up on batch: {problem}")
            return False
        if on_wait is not None:
            on_wait("waiting" if full else "reconnecting")
        if full:
            wait_for_room(session, server, deadline, quiet)
            continue
        if not quiet:
            print(f"[worker] {problem} -- retrying in {delay}s")
        # batch_id lets the server recognise a retry it already has.
        time.sleep(delay + random.random())
        delay = min(delay * 2, MAX_RETRY_DELAY_SECONDS)


def wait_for_room(session: requests.Session, server: str, deadline: float, quiet: bool):
    """Returns once the server has room again, or can't say -- the caller
    then simply offers its batch again."""
    notice_at = time.monotonic() + WAIT_NOTICE_SECONDS
    while time.monotonic() < deadline:
        if not quiet and time.monotonic() >= notice_at:
            print(f"[worker] {CATCHING_UP_MESSAGE}")
            notice_at = deadline  # once per wait is enough
        time.sleep(FULL_POLL_SECONDS + random.random())
        try:
            resp = session.get(f"{server}/status", timeout=10)
            resp.raise_for_status()
            if not resp.json()["full"]:
                return
        except (requests.RequestException, ValueError, KeyError):
            return


def watch_for_update(server: str, update_state: dict, quiet: bool):
    """Sets update_state["ready"] once a newer version is downloaded and
    tested. Playing continues as normal until then."""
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
                update_state["ready"] = version
                return
        except updater.NeedsRestart:
            update_state["message"] = "A new version is out. Please quit and run the same docker command again."
            if not quiet:
                print(f"[update] {update_state['message']}")
            return
        except Exception as e:  # any problem: keep contributing on this version
            if not quiet:
                print(f"[update] couldn't update, carrying on with version {WORKER_VERSION}: {e}")
        time.sleep(UPDATE_RETRY_SECONDS)


def hand_in_and_stop(procs, drain_event):
    drain_event.set()
    deadline = time.monotonic() + DRAIN_SECONDS
    for proc in procs:
        proc.join(timeout=max(0, deadline - time.monotonic()))
    for proc in procs:
        if proc.is_alive():
            proc.terminate()


def self_test():
    """Run by updater.py on a downloaded version before switching to it."""
    obs_size, action_size = probe_obs_action_sizes()
    actor = Actor(obs_size, action_size)
    env = build_env()
    obs = env.reset()
    agents = list(obs.keys())
    for _ in range(50):
        action, _ = actor.get_actions(torch.as_tensor(np.asarray([obs[a] for a in agents]), dtype=torch.float32))
        obs, _, terminated, truncated = env.step({a: action[i].numpy() for i, a in enumerate(agents)})
        if all(terminated[a] or truncated[a] for a in agents):
            obs = env.reset()
    protocol.load_bytes(protocol.dump_bytes(protocol.TrajectoryBatch(0, "self-test", 0)), protocol.TrajectoryBatch)
    print("self-test ok")


def follow_server_demand(server: str, pause_event):
    """--backup mode: play only while the server says its pile is low."""
    last_ok = time.monotonic()
    session = requests.Session()
    while True:
        try:
            resp = session.get(f"{server}/status", timeout=10)
            resp.raise_for_status()
            play = bool(resp.json()["backup_play"])
            last_ok = time.monotonic()
        except (requests.RequestException, ValueError, KeyError):
            # Brief hiccup: carry on as before. Gone for longer: stop playing.
            play = time.monotonic() - last_ok < BACKUP_UNREACHABLE_SECONDS and not pause_event.is_set()
        if play == pause_event.is_set():
            print(f"[backup] {'pile is low, playing' if play else 'enough matches waiting, pausing'}")
            pause_event.clear() if play else pause_event.set()
        time.sleep(BACKUP_POLL_SECONDS)


def fresh_buffers(agents):
    return {a: {"obs": [], "actions": [], "log_probs": [], "rewards": []} for a in agents}


def worker_loop(
    server: str,
    contributor_id: str,
    worker_idx: int,
    stats=None,
    pause_event=None,
    quiet: bool = False,
    drain_event=None,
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

    def refresh_policy():
        nonlocal policy_version
        try:
            policy_version = fetch_policy(session, server, actor)
            report(policy_version=policy_version)
        except requests.RequestException as e:
            if not quiet:
                print(f"[worker {worker_idx}] couldn't refresh policy ({e}), keeping current weights")

    def flush(final_obs_dict, truncated):
        nonlocal session_total, consecutive_failures
        trajectories = []
        for a in agents:
            b = buffers[a]
            trajectories.append(
                protocol.RawTrajectory(
                    agent_id=a,
                    obs=torch.as_tensor(np.asarray(b["obs"]), dtype=torch.float32),
                    actions=torch.as_tensor(np.asarray(b["actions"]), dtype=torch.int64),
                    log_probs=torch.as_tensor(b["log_probs"], dtype=torch.float32),
                    rewards=torch.as_tensor(b["rewards"], dtype=torch.float32),
                    final_obs=torch.as_tensor(final_obs_dict.get(a, obs_dict[a]), dtype=torch.float32),
                    truncated=truncated[a],
                )
            )
        batch_timesteps = sum(len(b["obs"]) for b in buffers.values())
        batch = protocol.TrajectoryBatch(
            policy_version=policy_version,
            contributor_id=contributor_id,
            timesteps=batch_timesteps,
            trajectories=trajectories,
            batch_id=uuid.uuid4().hex,
        )
        if post_batch(session, server, batch, quiet=quiet, on_wait=lambda status: report(status=status)):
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

    def draining():
        return drain_event is not None and drain_event.is_set()

    while True:
        if draining() or (pause_event is not None and pause_event.is_set()):
            # Hand in what's been played so far rather than let it go stale.
            if buffers[agents[0]]["obs"]:
                flush(obs_dict, {a: True for a in agents})
                buffers = fresh_buffers(agents)
            report(status="paused")
            while not draining() and pause_event.is_set():
                time.sleep(0.5)
            if draining():
                return
            refresh_policy()
            report(status="running")
            batch_start = time.time()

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

        n_steps = len(buffers[agents[0]]["obs"])
        elapsed = time.time() - batch_start
        should_flush = episode_done or n_steps >= BATCH_TIMESTEPS or elapsed >= BATCH_SECONDS

        if should_flush:
            # Any flush that isn't a genuine env episode end is, by
            # construction, a truncation -- GAE bootstraps off
            # final_val_pred either way, so this is safe.
            flush(
                next_obs_dict,
                {a: truncated_dict.get(a, False) if episode_done else True for a in agents},
            )
            refresh_policy()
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


def run_dashboard(
    stats, pause_event, procs, contributor_id, server_url, n_processes, start_time, drain_event, update_state
) -> bool:
    """
    Live status screen + [P]ause/[Q]uit keyboard control for an interactive
    terminal. Pausing sets a shared Event that every worker subprocess
    checks (see worker_loop) and idles on -- weights stay loaded and the
    connection stays warm, it just stops stepping the env -- so resuming is
    instant instead of re-handshaking with the server from scratch.

    Returns True if it stopped in order to switch to a new version.
    """
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    prev_total = 0
    prev_tick = start_time
    waiting_since = None
    updating = False
    activity_graph = new_activity_graph()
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

            if "ready" in update_state:
                updating = True
                print(f"\nUpdating to version {update_state['ready']}: sending finished matches, then restarting...")
                hand_in_and_stop(procs, drain_event)
                break

            now = time.time()
            snapshot = dict(stats)
            total_steps = sum(w.get("cumulative_steps", 0) for w in snapshot.values())
            dt = now - prev_tick
            steps_per_sec = (total_steps - prev_total) / dt if dt > 0 else 0.0
            prev_total, prev_tick = total_steps, now

            running = sum(1 for w in snapshot.values() if w.get("status") == "running")
            paused = sum(1 for w in snapshot.values() if w.get("status") == "paused")
            reconnecting = sum(1 for w in snapshot.values() if w.get("status") == "reconnecting")
            waiting = sum(1 for w in snapshot.values() if w.get("status") == "waiting")
            connecting = n_processes - running - paused - reconnecting - waiting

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
            # Workers only notice a full server when they finish a batch, so
            # some may still be playing; show it once most are waiting.
            if waiting > 0 and waiting >= running and not paused_now:
                waiting_since = waiting_since or now
            else:
                waiting_since = None
            catching_up = waiting_since is not None and now - waiting_since >= WAIT_NOTICE_SECONDS
            if waiting_since is not None:
                connection = "OK (server is busy learning)"

            activity_graph.append(random.choice(GRAPH_CHARS))

            lines = LOGO_LINES + [
                "",
                "".join(activity_graph),
                "",
                "DISTRIBUTED TRAINING -- WORKER",
                "",
                f"CONTRIBUTING AS:     {contributor_id}",
                f"SERVER:              {server_url}",
                f"TIME IN SESSION:     {format_duration(now - start_time)}",
                f"WORKERS DEPLOYED:    {n_processes} "
                f"({running} running, {paused} paused, {waiting} waiting for room, {reconnecting} reconnecting, {connecting} connecting)",
                f"STEPS THIS SESSION:  {total_steps:,}",
                f"THROUGHPUT:          {steps_per_sec:,.0f} steps/sec",
                f"POLICY VERSION:      {policy_version}",
                f"WORKER VERSION:      {WORKER_VERSION}",
                f"CONNECTION:          {connection}",
                "",
            ]
            if paused_now:
                lines.append("-- PAUSED --")
                lines.append("")
            elif catching_up:
                lines.append(f"-- {CATCHING_UP_MESSAGE} --")
                lines.append("So many people are helping that the server needs a moment. Your matches are saved and will count.")
                lines.append("")
            if "message" in update_state:
                lines += [update_state["message"], ""]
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
        if not updating:
            print("\nStopped.")
    return updating


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", help="host:port of the distributed training server, no scheme")
    p.add_argument("--name", default=None, help="display name for the leaderboard; defaults to hostname-<random>")
    p.add_argument("--processes", type=int, default=os.cpu_count() or 1)
    p.add_argument(
        "--no-auto-update", action="store_true",
        default=bool(os.environ.get("RLBOT_NO_AUTO_UPDATE")),
        help="never switch to a newer version while running",
    )
    p.add_argument("--self-test", action="store_true", help="check that this version works here, then exit")
    p.add_argument(
        "--backup", action="store_true",
        help="only play while the server is short of matches (used by the server's own worker)",
    )
    args = p.parse_args()
    if args.self_test:
        return self_test()
    if not args.server:
        p.error("--server is required")

    server_url = args.server if args.server.startswith("http") else f"http://{args.server}"
    contributor_id = args.name or f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"

    # Needs BOTH: a tty to repaint in place, and stdin attached to read
    # P/Q keystrokes (`docker run -it ...`, not just a bare `docker run`).
    # If either is missing (piped/redirected output, `docker run -d`, mc-
    # server's own detached instance), fall back to the plain log lines
    # below -- that's what makes this change safe for non-interactive use.
    use_dashboard = sys.stdin.isatty() and sys.stdout.isatty() and not args.backup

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
    pause_event = mp.Event() if use_dashboard or args.backup else None

    if use_dashboard:
        print("Interactive terminal detected -- switching to the live dashboard ([P] pause, [Q] quit)...")
        time.sleep(1.5)

    drain_event = mp.Event()
    update_state: dict = {}

    procs = [
        mp.Process(
            target=worker_loop,
            args=(server_url, contributor_id, i),
            kwargs={"stats": stats, "pause_event": pause_event, "quiet": use_dashboard, "drain_event": drain_event},
            daemon=True,
        )
        for i in range(args.processes)
    ]
    for proc in procs:
        proc.start()

    if args.backup:
        threading.Thread(target=follow_server_demand, args=(server_url, pause_event), daemon=True).start()

    if not args.no_auto_update:
        threading.Thread(
            target=watch_for_update, args=(server_url, update_state, use_dashboard), daemon=True
        ).start()

    if use_dashboard:
        updating = run_dashboard(
            stats, pause_event, procs, contributor_id, server_url, args.processes, time.time(),
            drain_event, update_state,
        )
        if updating:
            sys.exit(updater.UPDATE_EXIT_CODE)
    else:
        try:
            while any(proc.is_alive() for proc in procs):
                if "ready" in update_state:
                    print(f"[update] switching to version {update_state['ready']}")
                    hand_in_and_stop(procs, drain_event)
                    sys.exit(updater.UPDATE_EXIT_CODE)
                time.sleep(1)
        except KeyboardInterrupt:
            for proc in procs:
                proc.terminate()


if __name__ == "__main__":
    main()
