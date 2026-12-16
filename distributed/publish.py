#!/usr/bin/env python3
"""
Publishes the latest distributed-training checkpoint and live contributor
stats to the public GitHub repo (robc17/rlbot-community), via the `gh` CLI
(already authenticated on this box). Run periodically by a systemd timer.

Uses the GitHub Contents/Releases APIs directly (via `gh api`/`gh release`)
rather than a local git clone + push -- simpler and more robust for an
unattended recurring job (no local working tree to go stale or conflict).
"""
import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import requests

from build_bot_package import build as build_bot_package
from rlbot_training.checkpoints import find_latest_checkpoint

REPO = "robc17/rlbot-community"
DISTRIBUTED_SAVE_FOLDER = os.environ.get("CSBOT_FOLDER", os.path.expanduser("~/rlbot-training/swarm"))
SERVER_URL = os.environ.get("CSBOT_SERVER", "http://localhost:8000")
LEADERBOARD_SIZE = 10
BOT_ZIP_NAME = "CSBot.zip"
RELEASE_NOTES = (
    "Auto-updated every couple hours by publish.py.\n\n"
    f"- **`{BOT_ZIP_NAME}`**: play against this checkpoint in real Rocket League with RLBot v5. "
    "Unzip it and follow the README inside.\n"
    "- **`actor_critic.pt`**: raw training weights (actor + critic) for this checkpoint. "
    "See the repo README for how to load it."
)

def gh(*args):
    result = subprocess.run(["gh", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed: {result.stderr}")
    return result.stdout


def render_stats_section(stats: dict) -> str:
    # Names are restricted by the server (settings.py); the backticks stop
    # GitHub from turning one into a link or formatting.
    rows = "\n".join(
        f"| {i + 1} | `{e['user']}` | {e['points']:,.0f} | {e['hours']:,.0f} | {e['streak']} |"
        for i, e in enumerate(stats["leaderboard"][:LEADERBOARD_SIZE])
    ) or "| - | _no contributors yet_ | - | - | - |"
    anonymous = stats["anonymous"]["points"]
    thanks = f"Anonymous volunteers have earned **{anonymous:,.0f}** points together.\n\n" if anonymous >= 1 else ""
    return (
        "<!-- STATS:START -->\n"
        f"**{stats['machines_active']}** machines contributing right now, "
        f"**{stats['machines_ever']}** so far.\n\n"
        "| # | Contributor | Points | Hours | Days in a row |\n"
        "|---|---|---|---|---|\n"
        f"{rows}\n\n"
        f"{thanks}"
        f"_Last updated: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}_\n"
        "<!-- STATS:END -->"
    )


def update_readme(stats_section: str):
    existing = json.loads(gh("api", f"repos/{REPO}/contents/README.md"))
    content = base64.b64decode(existing["content"]).decode()
    new_content = re.sub(
        r"<!-- STATS:START -->.*<!-- STATS:END -->",
        lambda _: stats_section,
        content,
        flags=re.DOTALL,
    )
    if new_content == content:
        print("Stats unchanged, skipping README commit")
        return
    gh(
        "api", "-X", "PUT", f"repos/{REPO}/contents/README.md",
        "-f", f"message=Update stats {time.strftime('%Y-%m-%d %H:%M UTC')}",
        "-f", f"content={base64.b64encode(new_content.encode()).decode()}",
        "-f", f"sha={existing['sha']}",
    )
    print("README updated")


def publish_checkpoint():
    checkpoint_dir = find_latest_checkpoint(DISTRIBUTED_SAVE_FOLDER)
    if checkpoint_dir is None:
        print("No checkpoint yet, skipping release upload")
        return
    weights_path = os.path.join(checkpoint_dir, "ppo_learner", "actor_critic.pt")
    if not os.path.isfile(weights_path):
        print(f"No weights file at {weights_path}, skipping")
        return

    # A fresh release per publish (rather than re-uploading one static
    # "latest" release via --clobber) because GitHub's release card shows
    # the release's *publish* date, not the asset's last-upload date --
    # clobbering the same release forever made the project look abandoned
    # (e.g. "18 hours ago" while actually updating every 2 hours). GitHub
    # auto-marks whichever release is newest as "Latest", and the special
    # /releases/latest/download/<file> URL always follows that -- it's not
    # tied to a literal tag named "latest" -- so this is a drop-in change.
    tag = f"checkpoint-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
    with tempfile.TemporaryDirectory(prefix="rlbot-publish-") as tmp:
        assets = [weights_path]
        # The playable RLBot v5 bot built from this same checkpoint. A failed
        # bot build must never block the checkpoint itself from publishing.
        try:
            assets.append(build_bot_package(checkpoint_dir, os.path.join(tmp, BOT_ZIP_NAME)))
        except Exception:
            traceback.print_exc()
            print("Bot package build failed; publishing the checkpoint without it")
        gh(
            "release", "create", tag, *assets, "-R", REPO,
            "--title", "Latest bot checkpoint",
            "--notes", RELEASE_NOTES,
        )
    print(f"Published checkpoint from {checkpoint_dir} as release {tag} ({len(assets)} assets)")
    prune_old_releases()


def prune_old_releases(keep=3):
    releases = json.loads(gh("release", "list", "-R", REPO, "--json", "tagName,createdAt"))
    releases.sort(key=lambda r: r["createdAt"], reverse=True)
    for r in releases[keep:]:
        gh("release", "delete", r["tagName"], "-R", REPO, "--yes", "--cleanup-tag")
        print(f"Pruned old release {r['tagName']}")


def main():
    stats = requests.get(f"{SERVER_URL}/stats", timeout=90).json()
    section = render_stats_section(stats)
    if "--dry-run" in sys.argv:  # build everything, publish nothing
        print(section)
        with tempfile.TemporaryDirectory(prefix="rlbot-publish-") as tmp:
            build_bot_package(find_latest_checkpoint(DISTRIBUTED_SAVE_FOLDER), os.path.join(tmp, BOT_ZIP_NAME))
        return
    update_readme(section)
    publish_checkpoint()


if __name__ == "__main__":
    main()
