#!/usr/bin/env python3
"""
What the Docker image starts. Runs worker.py, and when the worker exits to
update itself (see updater.py), starts the new version in its place. If an
updated version crashes, goes back to the one built into the image.
"""
import os
import signal
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILT_IN = os.path.join(HERE, "worker.py")
CURRENT_FILE = "/tmp/rlbot-update/current"
UPDATE_EXIT_CODE = 75


def updated_worker() -> str | None:
    try:
        with open(CURRENT_FILE) as f:
            path = os.path.join(f.read().strip(), "distributed", "worker.py")
        return path if os.path.isfile(path) else None
    except OSError:
        return None


def main() -> int:
    child = None
    stopping = False

    def stop(signum, _frame):
        nonlocal stopping
        stopping = True
        if child is not None:
            child.terminate()

    signal.signal(signal.SIGTERM, stop)
    # Ctrl+C reaches the worker directly; wait for it to finish cleaning up.
    signal.signal(signal.SIGINT, lambda *_: None)

    # Left over from before a `docker restart`: start from the image again.
    if os.path.exists(CURRENT_FILE):
        os.remove(CURRENT_FILE)
    script = BUILT_IN
    env = dict(os.environ)
    while True:
        child = subprocess.Popen([sys.executable, script, *sys.argv[1:]], env=env)
        code = child.wait()
        if stopping:
            return 0
        if code == UPDATE_EXIT_CODE and updated_worker():
            script = updated_worker()
            continue
        # 0 = quit normally, -2/130 = Ctrl+C
        if script != BUILT_IN and code not in (0, -signal.SIGINT, 130):
            print(f"Updated version stopped unexpectedly (code {code}); going back to the built-in one.")
            script = BUILT_IN
            env["RLBOT_NO_AUTO_UPDATE"] = "1"  # don't walk straight back into it
            continue
        return code if code >= 0 else 128 - code


if __name__ == "__main__":
    sys.exit(main())
