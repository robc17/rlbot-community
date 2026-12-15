#!/usr/bin/env python3
"""
Distributed learner server. Wraps the same PPOLearner/GAETrajectoryProcessor/
NumpyExperienceBuffer rlgym-learn uses locally (see rlbot_training/model.py,
config_builder.py), but sources trajectories from a network queue (volunteer
workers) instead of EnvProcessInterface. See ../README.md and the plan at
~/.claude/plans/temporal-petting-brook.md on the Claude Code host for why.

Deliberately does NOT touch ~/rlbot-training/checkpoints/<existing run>/ --
seeds from the latest checkpoint there (read-only) but saves into its own
new run directory under DISTRIBUTED_SAVE_FOLDER, so this can be developed
and run without any risk to the stable systemd-managed local run.
"""
import argparse
import json
import os
import queue
import re
import shutil
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import protocol
from pile import Pile
from rlbot_training.checkpoints import find_latest_checkpoint
from rlbot_training.env_config import TICK_SKIP, build_env
from rlbot_training.model import actor_critic_factory, optimizers_factory
from rlgym_learn_algos.ppo import (
    DerivedExperienceBufferConfig,
    DerivedPPOLearnerConfig,
    ExperienceBufferConfigModel,
    GAETrajectoryProcessor,
    GAETrajectoryProcessorConfigModel,
    NumpyExperienceBuffer,
    PPOLearner,
    PPOLearnerConfigModel,
)
from rlgym_learn_algos.ppo.trajectory import Trajectory

EXISTING_CHECKPOINT_SAVE_FOLDER = os.path.expanduser("~/rlbot-training/checkpoints")
# Overridable so a test server can run without touching the live run's files.
DISTRIBUTED_SAVE_FOLDER = os.environ.get(
    "RLBOT_DISTRIBUTED_SAVE_FOLDER", os.path.expanduser("~/rlbot-training/distributed_checkpoints")
)
RUN_NAME = "rlbot-distributed"

# Reject batches collected more than this many policy versions behind
# current -- otherwise WAN latency/jitter from volunteers lets PPO's
# importance-sampling ratio drift too far from the behavior policy that
# actually generated the data.
#
# EXPERIMENT (2026-12-09, bud): real volunteers were getting rejected
# almost constantly (4-6 versions behind) once mc-server's own throughput
# got fast enough that a version bump happens every ~2-3s -- a modest
# remote machine plus real WAN latency just can't keep up with a 3-version
# window at that cadence. Bumped alongside --timesteps-per-iteration (see
# systemd unit) and the experience buffer's max_size below, which must
# stay >= timesteps_per_iteration or a single oversized iteration's excess
# data gets silently dropped by the circular buffer before ever training
# on it.
MAX_STALE_VERSIONS = 8

# How long an older worker's upload is held while the pile is full before answering 503.
# Holding the reply is what makes a volunteer's machine wait instead of
# playing matches nobody can use. Must stay below the worker's 30s POST timeout.
FULL_PILE_HOLD_SECONDS = 20
# Workers flush at 2,000 steps x 2 cars; anything far beyond that is bogus.
MAX_BATCH_TIMESTEPS = 50_000
PROGRESS_FILE = "progress.json"

# A contributor's cumulative_seconds only grows by the gap between
# consecutive submissions, capped here -- a machine that connects,
# vanishes for three days, then reconnects should not get credited for
# three days of "contributing".
MAX_CONTRIBUTOR_GAP_SECONDS = 5 * 60
ACTIVE_WINDOW_SECONDS = 5 * 60
# Written by trigger_worker_update.py; just a version number.
WORKER_RELEASE_FILE = os.path.join(DISTRIBUTED_SAVE_FOLDER, "worker_release.txt")
STATS_FILE = os.path.join(DISTRIBUTED_SAVE_FOLDER, "contributor_stats.json")

# Rocket League's native physics rate -- RocketSim steps at this regardless
# of wall-clock speed, so headless/parallel training runs far faster than
# real-time. Used to convert raw timesteps into simulated in-game seconds.
ROCKET_LEAGUE_PHYSICS_HZ = 120
# Fixed by this project's 1v1-only design (team_size=1, spawn_opponents=True
# in env_config.py) -- every env step produces exactly 2 agent-timesteps.
AGENTS_PER_ENV = 2


def announced_worker_version() -> int:
    try:
        with open(WORKER_RELEASE_FILE) as f:
            return int(f.read())
    except (OSError, ValueError):
        return 0


def probe_spaces():
    env = build_env()
    try:
        env.reset()
        agent = env.agents[0]
        return env.observation_space(agent), env.action_space(agent)
    finally:
        env.close()


_RUN_TIMESTAMP_RE = re.compile(r"-(\d{16,})$")


def find_earliest_run_start(*save_folders: str) -> float | None:
    """Earliest run-start time (epoch seconds) across the given save
    folders, parsed from rlgym-learn's '<run_name>-<time_ns>' run directory
    naming convention (e.g. 'rlbot-1v1-1796629330908954707'). Used only to
    report total training time since project inception -- covers both the
    original solo run's folder and this one, so the number doesn't reset
    to zero just because of the 2026-12-08 cutover."""
    earliest_ns = None
    for save_folder in save_folders:
        if not os.path.isdir(save_folder):
            continue
        for name in os.listdir(save_folder):
            match = _RUN_TIMESTAMP_RE.search(name)
            if match:
                ns = int(match.group(1))
                if earliest_ns is None or ns < earliest_ns:
                    earliest_ns = ns
    return earliest_ns / 1e9 if earliest_ns is not None else None


def read_pre_cutover_timesteps() -> int:
    """Timesteps the old solo run (rlbot-training.service, retired
    2026-12-08) had processed before being stopped, read from its frozen
    final checkpoint's ppo_agent.json. That file is PPOAgentController's
    own save format, which this distributed learner doesn't write (no
    equivalent agent-controller layer here) -- so this only ever applies
    to the old run's folder, read once at startup. Needed because
    self.cumulative_timesteps on this class only counts timesteps since
    the distributed learner itself started, not the project's full
    history, and reporting total simulated game time should cover both."""
    old_checkpoint = find_latest_checkpoint(EXISTING_CHECKPOINT_SAVE_FOLDER)
    if old_checkpoint is None:
        return 0
    agent_json_path = os.path.join(old_checkpoint, "ppo_agent.json")
    if not os.path.isfile(agent_json_path):
        return 0
    with open(agent_json_path) as f:
        return json.load(f).get("cumulative_timesteps", 0)


class ContributorStats:
    def __init__(self):
        self.lock = threading.Lock()
        self.contributors: dict[str, dict] = {}
        if os.path.isfile(STATS_FILE):
            with open(STATS_FILE) as f:
                self.contributors = json.load(f)

    def _save(self):
        os.makedirs(DISTRIBUTED_SAVE_FOLDER, exist_ok=True)
        tmp = STATS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.contributors, f, indent=2)
        os.replace(tmp, STATS_FILE)

    def record(self, contributor_id: str, timesteps: int):
        now = time.time()
        with self.lock:
            entry = self.contributors.setdefault(
                contributor_id,
                {"cumulative_seconds": 0.0, "cumulative_timesteps": 0, "last_seen": now},
            )
            gap = now - entry["last_seen"]
            entry["cumulative_seconds"] += min(gap, MAX_CONTRIBUTOR_GAP_SECONDS)
            entry["cumulative_timesteps"] += timesteps
            entry["last_seen"] = now
            self._save()

    def snapshot(self, leaderboard_size: int = 10) -> dict:
        now = time.time()
        with self.lock:
            leaderboard = sorted(
                (
                    {
                        "contributor_id": cid,
                        "cumulative_timesteps": c["cumulative_timesteps"],
                        "cumulative_seconds": c["cumulative_seconds"],
                    }
                    for cid, c in self.contributors.items()
                ),
                key=lambda e: e["cumulative_timesteps"],
                reverse=True,
            )[:leaderboard_size]
            return {
                "total_machine_seconds": sum(c["cumulative_seconds"] for c in self.contributors.values()),
                "total_machines_ever": len(self.contributors),
                "machines_active_now": sum(
                    1 for c in self.contributors.values() if now - c["last_seen"] <= ACTIVE_WINDOW_SECONDS
                ),
                "leaderboard": leaderboard,
            }


class DistributedLearner:
    def __init__(self, device: str, timesteps_per_iteration: int, save_every_ts: int, pile: Pile):
        self.pile = pile
        self.stop_requested = threading.Event()
        self.discarded_timesteps = 0
        self.timesteps_per_iteration = timesteps_per_iteration
        self.save_every_ts = save_every_ts

        # Guards only the actual learner.learn() call (see _learn_step) --
        # NOT held by any HTTP reader. Previously this single lock also
        # guarded /stats and /policy reads, so both blocked for the full
        # duration of every learn() call; on CPU that's 15-90s+, which
        # cascaded into request timeouts/BrokenPipeErrors under load
        # (2026-12-09, 2026-12-10). Readers use self.state_lock + a
        # published snapshot instead (below) and never wait on this one.
        self.lock = threading.Lock()

        # Guards the fast, frequently-read bookkeeping fields -- version,
        # cumulative_timesteps, and a CPU-cloned copy of the actor
        # state_dict published right after each learn() call completes.
        # GET /policy, GET /stats, and POST /trajectories' staleness check
        # only ever take this lock, never self.lock, so a slow or hung
        # learn() call can no longer block them.
        self.state_lock = threading.Lock()
        self.published_actor_state: dict | None = None

        # rlgym_learn_algos' Rust-backed GAETrajectoryProcessor is
        # thread-pinned ("unsendable" in pyo3 terms): touching it from any
        # thread other than the one that constructed it panics the whole
        # process. ThreadingHTTPServer dispatches each request onto its own
        # thread, so HTTP handlers must never call submit_experience/learn
        # directly -- they only validate and enqueue here. The thread that
        # calls run_forever() (the main thread, by construction in main())
        # is the only thread that ever touches the trajectory processor,
        # the experience buffer, or the learner.
        self.incoming: queue.Queue[protocol.TrajectoryBatch] = queue.Queue()

        self.pending_trajectories: list[Trajectory] = []
        self.pending_timesteps = 0
        self.cumulative_timesteps = 0
        self.ts_since_last_save = 0
        self.version = 0
        self.stats = ContributorStats()

        print("Probing obs/action spaces...")
        self.obs_space, self.action_space = probe_spaces()

        # Resume our own latest checkpoint if this is a restart (crash,
        # Restart=on-failure, reboot); only fall back to bootstrapping from
        # the old solo run's checkpoint on a genuinely first start. Without
        # this check, every restart would silently reseed from the frozen
        # pre-cutover checkpoint and discard all distributed-run progress.
        seed_checkpoint = find_latest_checkpoint(DISTRIBUTED_SAVE_FOLDER)
        if seed_checkpoint is None:
            seed_checkpoint = find_latest_checkpoint(EXISTING_CHECKPOINT_SAVE_FOLDER)
            if seed_checkpoint is None:
                raise SystemExit(f"No checkpoint found under {EXISTING_CHECKPOINT_SAVE_FOLDER} to seed from.")
            print(f"No distributed checkpoint yet -- bootstrapping from old run: {seed_checkpoint}")
        else:
            print(f"Resuming distributed run from {seed_checkpoint}")
            self._load_progress(seed_checkpoint)

        self.learner = PPOLearner(actor_critic_factory, optimizers_factory)
        self.learner.load(
            DerivedPPOLearnerConfig(
                learner_config=PPOLearnerConfigModel(
                    n_epochs=4,
                    batch_size=100_000,
                    n_minibatches=4,
                    ent_coef=0.01,
                    clip_range=0.2,
                    optimizer_named_parameter_group_kwargs={
                        "actor": {"lr": 1e-3},
                        "critic": {"lr": 1e-3},
                    },
                    device=device,
                ),
                agent_controller_name=RUN_NAME,
                obs_space=self.obs_space,
                action_space=self.action_space,
                checkpoint_load_folder=os.path.join(seed_checkpoint, "ppo_learner"),
            )
        )
        self.published_actor_state = {
            k: v.detach().cpu().clone() for k, v in self.learner.actor_critic.actor.state_dict().items()
        }

        self.trajectory_processor = GAETrajectoryProcessor()
        self.experience_buffer = NumpyExperienceBuffer(self.trajectory_processor)

        def make_experience_buffer_config(checkpoint_load_folder: str | None):
            return DerivedExperienceBufferConfig(
                experience_buffer_config=ExperienceBufferConfigModel(
                    # 2x --timesteps-per-iteration, matching that flag's own
                    # default -- keeps ~2 iterations' worth of replay data
                    # available to learn() rather than just the newest
                    # iteration. Must stay >= timesteps_per_iteration or a
                    # single oversized iteration gets silently truncated by
                    # this circular buffer before ever training on it.
                    max_size=1_000_000,
                    device="cpu",
                    trajectory_processor_config=GAETrajectoryProcessorConfigModel(
                        gamma=0.99, lmbda=0.95, standardize_rewards=True
                    ),
                ),
                agent_controller_name=RUN_NAME,
                obs_space=self.obs_space,
                action_space=self.action_space,
                seed=123,
                dtype=torch.float32,
                checkpoint_load_folder=checkpoint_load_folder,
            )

        # Deliberately never persisted/reloaded across restarts (see
        # save_checkpoint() below) -- a bug in rlgym_learn_algos'
        # submit_experience() (updates the plain-Python agent_ids/
        # observations/actions lists before the tensor TensorCircularBuffers,
        # so any mid-call exception desyncs them) repeatedly corrupted this
        # buffer in production (2026-12-10), and once corrupted/oversized it
        # eventually hung the entire process -- including the HTTP server,
        # since the hang holds the GIL -- rather than crashing, requiring a
        # physical power-cycle to recover. The buffer is pure replay cache
        # (not model weights, which load via a completely separate path
        # above) and already self-heals within 1-2 iterations of fresh
        # trajectories, so it's not worth the risk of ever reloading a
        # stale one.
        self.experience_buffer.load(make_experience_buffer_config(None))

        # Fixed (not re-timestamped per process start) so find_latest_checkpoint
        # above can locate this run's checkpoints again on the next restart --
        # each individual checkpoint subfolder is still timestamped, matching
        # rlgym-learn's own convention.
        self.run_dir = os.path.join(DISTRIBUTED_SAVE_FOLDER, RUN_NAME)
        os.makedirs(self.run_dir, exist_ok=True)
        print(f"Distributed run directory: {self.run_dir}")

        self.training_start_time = find_earliest_run_start(
            EXISTING_CHECKPOINT_SAVE_FOLDER, DISTRIBUTED_SAVE_FOLDER
        )
        self.pre_cutover_timesteps = read_pre_cutover_timesteps()
        print(f"Pre-cutover timesteps (old solo run): {self.pre_cutover_timesteps:,}")

    def _load_progress(self, checkpoint_dir: str):
        """Counters saved next to the weights, so a restart doesn't reset
        them. Checkpoints from before this existed simply don't have it."""
        path = os.path.join(checkpoint_dir, PROGRESS_FILE)
        try:
            with open(path) as f:
                progress = json.load(f)
            self.version = int(progress["version"])
            self.cumulative_timesteps = int(progress["cumulative_timesteps"])
        except FileNotFoundError:
            print("No saved progress counters in this checkpoint, starting them at 0")
        except (ValueError, KeyError) as e:
            print(f"Ignoring unreadable {path}: {e}")

    def status(self) -> dict:
        """Cheap; polled by the server's own backup players and by workers
        waiting for room."""
        return {
            "backup_play": self.pile.backup_play,
            "full": self.pile.full,
            "waiting_timesteps": self.pile.waiting,
            "worker_version": announced_worker_version(),
        }

    def full_stats(self) -> dict:
        stats = self.stats.snapshot()
        with self.state_lock:
            cumulative_timesteps = self.cumulative_timesteps
            stats["version"] = self.version
            stats["discarded_timesteps"] = self.discarded_timesteps
        stats["trained_timesteps"] = cumulative_timesteps
        stats.update(self.status())
        wall_clock_seconds = (
            time.time() - self.training_start_time if self.training_start_time is not None else None
        )
        total_agent_timesteps = self.pre_cutover_timesteps + cumulative_timesteps
        env_steps = total_agent_timesteps / AGENTS_PER_ENV
        simulated_game_seconds = env_steps * TICK_SKIP / ROCKET_LEAGUE_PHYSICS_HZ
        stats["wall_clock_training_seconds"] = wall_clock_seconds
        stats["simulated_game_seconds"] = simulated_game_seconds
        stats["realtime_multiplier"] = (
            simulated_game_seconds / wall_clock_seconds if wall_clock_seconds else None
        )
        return stats

    def current_snapshot(self) -> protocol.PolicySnapshot:
        # published_actor_state is replaced wholesale (never mutated in
        # place) each time _learn_step publishes a new one, so handing out
        # the same dict reference across concurrent requests is safe.
        with self.state_lock:
            return protocol.PolicySnapshot(version=self.version, actor_state_dict=self.published_actor_state)

    def validate_batch(self, batch: protocol.TrajectoryBatch) -> str | None:
        obs_size = self.obs_space[1]
        action_size = self.action_space[1]
        for traj in batch.trajectories:
            if traj.obs.ndim != 2 or traj.obs.shape[1] != obs_size:
                return f"bad obs shape {tuple(traj.obs.shape)}, expected (*, {obs_size})"
            if tuple(traj.final_obs.shape) != (obs_size,):
                return f"bad final_obs shape {tuple(traj.final_obs.shape)}"
            if traj.actions.shape[0] != traj.obs.shape[0]:
                return "actions/obs length mismatch"
            if torch.any(traj.actions < 0) or torch.any(traj.actions >= action_size):
                return f"action out of range [0, {action_size})"
            if traj.log_probs.shape[0] != traj.obs.shape[0]:
                return "log_probs/obs length mismatch"
            if traj.rewards.shape[0] != traj.obs.shape[0]:
                return "rewards/obs length mismatch"
            if not torch.isfinite(traj.obs).all() or not torch.isfinite(traj.rewards).all():
                return "non-finite values in obs/rewards"
        return None

    def enqueue_batch(self, batch: protocol.TrajectoryBatch) -> tuple[int, str]:
        """Called from HTTP handler threads. Only validation, no Rust-backed
        objects touched -- see the comment on self.incoming above."""
        staleness = self._staleness(batch)
        if staleness > MAX_STALE_VERSIONS:
            return 409, f"stale: batch is {staleness} versions behind (max {MAX_STALE_VERSIONS})"

        error = self.validate_batch(batch)
        if error is not None:
            return 409, f"rejected: {error}"

        # Count what's actually in the batch rather than trusting the
        # client's own number -- it drives the pile's size and the leaderboard.
        batch.timesteps = sum(t.obs.shape[0] for t in batch.trajectories)
        if not 0 < batch.timesteps <= MAX_BATCH_TIMESTEPS:
            return 409, f"rejected: bad batch size {batch.timesteps}"

        # Current workers (which send a batch_id) are told right away, so they
        # can show the volunteer why they're paused, and then watch /status
        # for room. Older ones would drop the batch and play on, so their
        # upload is held instead.
        batch_id = str(getattr(batch, "batch_id", ""))
        result = self.pile.add(batch.timesteps, batch_id, max_wait=0 if batch_id else FULL_PILE_HOLD_SECONDS)
        if result == "full":
            return 503, "full: plenty of matches waiting, try again shortly"
        if result == "added":
            self.incoming.put(batch)
            self.stats.record(batch.contributor_id, batch.timesteps)
        return 200, "accepted"

    def _staleness(self, batch: protocol.TrajectoryBatch) -> int:
        with self.state_lock:
            return self.version - batch.policy_version

    def run_forever(self):
        """Must run on the same thread that constructed this object (see
        self.incoming's docstring). Pulls batches off the queue, converts
        them to Trajectory objects, and runs the learn step entirely on
        this one thread."""
        while not self.stop_requested.is_set():
            try:
                batch = self.incoming.get(timeout=1)
            except queue.Empty:
                continue
            # Checked again here because the policy moves on while a batch
            # waits. The pile is small enough that this should be rare.
            if self._staleness(batch) > MAX_STALE_VERSIONS:
                self.pile.remove(batch.timesteps)
                with self.state_lock:
                    self.discarded_timesteps += batch.timesteps
                continue
            trajectories = [
                Trajectory(
                    agent_id=t.agent_id,
                    obs_list=list(t.obs.numpy()),
                    action_list=list(t.actions.numpy()),
                    log_probs=t.log_probs,
                    reward_list=t.rewards.tolist(),  # RewardType is plain float, not np.float32
                    val_preds=None,
                    final_obs=t.final_obs.numpy(),
                    final_val_pred=torch.tensor(0.0),
                    truncated=t.truncated,
                )
                for t in batch.trajectories
            ]

            with self.lock:
                self.pending_trajectories.extend(trajectories)
                self.pending_timesteps += batch.timesteps
                should_learn = self.pending_timesteps >= self.timesteps_per_iteration
                if should_learn:
                    to_learn = self.pending_trajectories
                    timesteps = self.pending_timesteps
                    self.pending_trajectories = []
                    self.pending_timesteps = 0

            if should_learn:
                self.pile.remove(timesteps)
                self._learn_step(to_learn, timesteps)

    def _update_value_predictions(self, trajectories: list[Trajectory]):
        """Mirrors PPOAgentController._update_value_predictions -- the
        learner's critic fills in val_preds centrally, so workers never
        need the critic at all."""
        traj_ranges = []
        start = 0
        agent_ids, obs = [], []
        for traj in trajectories:
            obs_list = traj.obs_list + [traj.final_obs]
            traj_len = len(obs_list)
            agent_ids += [traj.agent_id] * traj_len
            obs += obs_list
            traj_ranges.append((start, start + traj_len))
            start += traj_len

        with torch.no_grad():
            val_preds = self.learner.actor_critic.get_value_predictions(agent_ids, obs).flatten().cpu()

        for traj, (s, e) in zip(trajectories, traj_ranges):
            traj.val_preds = val_preds[s : e - 1]
            traj.final_val_pred = val_preds[e - 1]

    def _learn_step(self, trajectories: list[Trajectory], timesteps: int):
        """Only ever called from run_forever() -- see its docstring."""
        self._update_value_predictions(trajectories)
        trajectory_processor_data = self.experience_buffer.submit_experience(trajectories)
        # Locked specifically because this mutates actor_critic's
        # parameters in place -- no reader thread touches those tensors
        # directly anymore (see self.state_lock/published_actor_state), so
        # this lock only ever has one writer and zero readers waiting on it.
        with self.lock:
            ppo_data = self.learner.learn(self.experience_buffer)

        published_actor_state = {
            k: v.detach().cpu().clone() for k, v in self.learner.actor_critic.actor.state_dict().items()
        }
        with self.state_lock:
            self.cumulative_timesteps += timesteps
            self.ts_since_last_save += timesteps
            self.version += 1
            version = self.version
            cumulative = self.cumulative_timesteps
            should_save = self.ts_since_last_save >= self.save_every_ts
            if should_save:
                self.ts_since_last_save = 0
            self.published_actor_state = published_actor_state

        print(
            f"[iter v{version}] +{timesteps} ts (cumulative {cumulative}) "
            f"entropy={ppo_data.actor_entropy:.4f} kl={ppo_data.kl_divergence:.5f} "
            f"avg_return={trajectory_processor_data.average_undiscounted_episodic_return:.2f} "
            f"avg_reward_per_tick={trajectory_processor_data.average_reward:.5f}"
        )

        if should_save:
            self.save_checkpoint()

    def save_checkpoint(self):
        # Only the actor/critic weights are persisted -- the experience
        # buffer is intentionally never checkpointed, see the comment in
        # __init__ above.
        checkpoint_dir = os.path.join(self.run_dir, str(time.time_ns()))
        self.learner.save_checkpoint(os.path.join(checkpoint_dir, "ppo_learner"))
        with open(os.path.join(checkpoint_dir, PROGRESS_FILE), "w") as f:
            json.dump({"version": self.version, "cumulative_timesteps": self.cumulative_timesteps}, f)
        print(f"Saved checkpoint: {checkpoint_dir}")
        self._prune_old_checkpoints()

    def _prune_old_checkpoints(self, keep=5):
        """Each checkpoint is a full snapshot (~175MB) saved every
        save_every_ts timesteps; only the latest is ever resumed from
        (see find_latest_checkpoint), so older ones are pure disk waste.
        Without this, the run dir grows unbounded and fills the disk
        (happened 2026-12-09: 1526 checkpoints, 182G, took down this box
        and the unrelated Minecraft server sharing the same disk)."""
        names = sorted(
            (n for n in os.listdir(self.run_dir) if n.isdigit()),
            key=int,
        )
        for name in names[:-keep]:
            shutil.rmtree(os.path.join(self.run_dir, name), ignore_errors=True)


def make_handler(state: DistributedLearner):
    class Handler(BaseHTTPRequestHandler):
        # BaseHTTPRequestHandler defaults to HTTP/1.0, which closes the
        # connection after every response regardless of what the client
        # wants -- forcing a fresh TCP handshake (full WAN round-trip for
        # remote workers) on every single GET/POST. HTTP/1.1 + the
        # Content-Length header we already send in _send() is what lets
        # keep-alive actually work, so worker.py's requests.Session can
        # reuse one connection across many requests.
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass  # keep stdout focused on training progress, not HTTP access logs

        def _send(self, code: int, body: bytes, content_type: str = "application/octet-stream"):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/policy":
                self._send(200, protocol.dump_bytes(state.current_snapshot()))
            elif self.path == "/status":
                self._send(200, json.dumps(state.status()).encode(), "application/json")
            elif self.path == "/stats":
                self._send(200, json.dumps(state.full_stats()).encode(), "application/json")
            else:
                self._send(404, b"not found")

        def do_POST(self):
            if self.path != "/trajectories":
                self._send(404, b"not found")
                return
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length)
            try:
                batch = protocol.load_bytes(body, expected_type=protocol.TrajectoryBatch)
            except Exception as e:
                self._send(400, f"bad payload: {e}".encode())
                return
            code, message = state.enqueue_batch(batch)
            self._send(code, message.encode())

    return Handler


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    """Workers routinely disconnect mid-response (WAN jitter, container
    restarts) -- that's a BrokenPipeError/ConnectionResetError while
    writing a reply nobody's left to read, not a bug worth a traceback in
    the logs. Only those two get swallowed; anything else still prints
    normally so real errors aren't hidden."""

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--timesteps-per-iteration", type=int, default=500_000)
    p.add_argument("--save-every-ts", type=int, default=1_000_000)
    p.add_argument("--pile-low", type=int, default=None, help="backup players start below this (default: 1 iteration)")
    p.add_argument("--pile-backup-stop", type=int, default=None, help="...and pause at this (default: 1.25 iterations)")
    p.add_argument("--pile-capacity", type=int, default=None, help="uploads wait at this (default: 4 iterations)")
    args = p.parse_args()
    it = args.timesteps_per_iteration
    pile = Pile(args.pile_low or it, args.pile_backup_stop or it * 5 // 4, args.pile_capacity or it * 4)
    if pile.low < it:
        raise SystemExit("--pile-low below one iteration would leave the learner starved")

    # Constructed here, on the process's main thread -- run_forever() below
    # must stay on this same thread (see DistributedLearner.incoming).
    state = DistributedLearner(args.device, args.timesteps_per_iteration, args.save_every_ts, pile)

    server = QuietThreadingHTTPServer(("0.0.0.0", args.port), make_handler(state))
    server_thread = threading.Thread(target=server.serve_forever, daemon=True)
    server_thread.start()
    print(f"Listening on 0.0.0.0:{args.port}")

    # Finish the current training step and save before exiting on a normal
    # `systemctl stop`/`restart`, instead of dying mid-step.
    signal.signal(signal.SIGTERM, lambda *_: state.stop_requested.set())

    try:
        state.run_forever()
    except KeyboardInterrupt:
        pass
    finally:
        state.save_checkpoint()
        server.shutdown()


if __name__ == "__main__":
    main()
