#!/usr/bin/env python3
"""
Tells every connected worker to update to the version now on GitHub.

1. Bump WORKER_VERSION in worker_version.py and push to main.
2. Run this on the training server. No restart needed; workers notice
   within a couple of minutes.

`--cancel` stops announcing an update (workers that already moved stay put).
"""
import argparse
import os

import updater

WORKER_RELEASE_FILE = os.path.join(
    os.environ.get("CSBOT_FOLDER", os.path.expanduser("~/rlbot-training/swarm")), "worker_release.txt")


def announce(version: int):
    with open(WORKER_RELEASE_FILE + ".tmp", "w") as f:
        f.write(str(version))
    os.replace(WORKER_RELEASE_FILE + ".tmp", WORKER_RELEASE_FILE)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cancel", action="store_true")
    if p.parse_args().cancel:
        announce(0)
        print("No update is being announced now.")
        return
    # Announce what GitHub really serves, not what this checkout says.
    version, _ = updater.read_versions(updater.download()["distributed/worker_version.py"].decode())
    announce(version)
    print(f"Announcing worker version {version}. Workers older than that will update themselves.")


if __name__ == "__main__":
    main()
