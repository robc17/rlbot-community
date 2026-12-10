#!/usr/bin/env python3
"""
STEP 2: sweeps worker counts (and NUMA placement) to find the best n_proc for
this machine, by repeatedly shelling out to smoke_test.py for a fixed
wall-clock budget per trial and parsing the steps/sec it prints.

Each trial: start smoke_test.py with a very high --timestep-limit (so it
never finishes on its own) and a small --timesteps-per-iteration (so it
prints progress often), let it run for TRIAL_SECONDS, then kill it and take
the last few "Collected"/"Overall Steps per Second" lines it printed.
"Overall" includes PPO update time each iteration and is what actually
matters for wall-clock training speed; "Collected" is pure env throughput.

    python3 benchmark.py                      # default sweep, no NUMA pinning
    python3 benchmark.py --test-numa          # also test numactl --interleave=all
    python3 benchmark.py --n-procs 24,32,40   # custom sweep
"""
import argparse
import os
import re
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PYTHON = sys.executable

COLLECTED_RE = re.compile(r"Collected Steps per Second:\s*([0-9.eE+-]+)")
OVERALL_RE = re.compile(r"Overall Steps per Second:\s*([0-9.eE+-]+)")

TRIAL_SECONDS = 60
WARMUP_SECONDS = 15  # excluded from the numbers we report -- process/arena spin-up


def run_trial(n_proc: int, numa_mode: str) -> dict:
    cmd = []
    if numa_mode == "interleave":
        cmd = ["numactl", "--interleave=all"]
    elif numa_mode == "node0":
        cmd = ["numactl", "--cpunodebind=0", "--membind=0"]

    cmd += [
        PYTHON, os.path.join(HERE, "smoke_test.py"),
        "--n-proc", str(n_proc),
        "--timestep-limit", "100000000000",
        "--timesteps-per-iteration", "5000",
    ]

    print(f"\n=== n_proc={n_proc} numa={numa_mode} ===")
    proc = subprocess.Popen(
        cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, start_new_session=True,
    )

    lines: list[str] = []
    deadline = time.time() + TRIAL_SECONDS
    try:
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                if proc.poll() is not None:
                    print("  (process exited early -- see output above)")
                    break
                continue
            lines.append(line)
            print("  " + line.rstrip())
    finally:
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass

    collected = [float(m.group(1)) for line in lines if (m := COLLECTED_RE.search(line))]
    overall = [float(m.group(1)) for line in lines if (m := OVERALL_RE.search(line))]

    # Drop samples from the warmup window (arena/process spin-up skews them low).
    n_drop = 0
    running_t = 0.0
    # We don't have per-line timestamps, so approximate: drop the first
    # min(len, 2) samples, which corresponds to the first iteration or two.
    n_drop = min(2, max(0, len(collected) - 1))

    collected = collected[n_drop:] or collected
    overall = overall[n_drop:] or overall

    return {
        "n_proc": n_proc,
        "numa": numa_mode,
        "collected_sps": sum(collected) / len(collected) if collected else 0.0,
        "overall_sps": sum(overall) / len(overall) if overall else 0.0,
        "n_samples": len(overall),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-procs", default="16,24,32,36,40")
    p.add_argument("--test-numa", action="store_true", help="Also sweep numactl --interleave=all at each worker count.")
    args = p.parse_args()

    n_procs = [int(x) for x in args.n_procs.split(",")]
    numa_modes = ["none", "interleave"] if args.test_numa else ["none"]

    results = []
    for numa_mode in numa_modes:
        for n_proc in n_procs:
            results.append(run_trial(n_proc, numa_mode))

    print("\n\n===== BENCHMARK RESULTS =====")
    header = f"{'n_proc':>8} {'numa':>12} {'collected sps':>15} {'overall sps':>13} {'samples':>8}"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['n_proc']:>8} {r['numa']:>12} {r['collected_sps']:>15.1f} {r['overall_sps']:>13.1f} {r['n_samples']:>8}")

    best = max(results, key=lambda r: r["overall_sps"])
    print(f"\nBest config: n_proc={best['n_proc']} numa={best['numa']} "
          f"({best['overall_sps']:.1f} overall steps/sec)")
    print("\nThis is not applied automatically -- pass --n-proc to train.py "
          "once you've reviewed these numbers.")


if __name__ == "__main__":
    main()
