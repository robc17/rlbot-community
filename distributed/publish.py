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
DISTRIBUTED_SAVE_FOLDER = os.path.expanduser("~/rlbot-training/distributed_checkpoints")
SERVER_URL = "http://localhost:8000"
LEADERBOARD_SIZE = 10
BOT_ZIP_NAME = "rlbot-community-bot.zip"
RELEASE_NOTES = (
    "Auto-updated every couple hours by publish.py.\n\n"
    f"- **`{BOT_ZIP_NAME}`**: play against this checkpoint in real Rocket League with RLBot v5. "
    "Unzip it and follow the README inside.\n"
    "- **`actor_critic.pt`**: raw training weights (actor + critic) for this checkpoint. "
    "See the repo README for how to load it."
)

YEAR = 365.25 * 86400
MONTH = 30 * 86400
DAY = 86400
HOUR = 3600


def gh(*args):
    result = subprocess.run(["gh", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed: {result.stderr}")
    return result.stdout


def format_duration(total_seconds: float) -> str:
    remaining = total_seconds
    years, remaining = divmod(remaining, YEAR)
    months, remaining = divmod(remaining, MONTH)
    days, remaining = divmod(remaining, DAY)
    hours, _ = divmod(remaining, HOUR)
    return f"{int(years)} years, {int(months)} months, {int(days)} days, {int(hours)} hours"


def render_stats_section(stats: dict) -> str:
    rows = "\n".join(
        f"| {i + 1} | {e['contributor_id']} | {e['cumulative_timesteps']:,} |"
        for i, e in enumerate(stats["leaderboard"][:LEADERBOARD_SIZE])
    ) or "| - | _no contributors yet_ | - |"
    game_time = format_duration(stats["simulated_game_seconds"])
    wall_clock = (
        format_duration(stats["wall_clock_training_seconds"])
        if stats.get("wall_clock_training_seconds") is not None
        else "unknown"
    )
    multiplier = stats.get("realtime_multiplier")
    multiplier_str = f"~{multiplier:.0f}x real-time" if multiplier else "unknown speed"
    return (
        "<!-- STATS:START -->\n"
        f"**Total in-game play time:** {game_time} of simulated Rocket League "
        f"({multiplier_str} -- RocketSim runs physics far faster than real-time, "
        f"across many parallel matches at once). That's over {wall_clock} of "
        "wall-clock training.\n\n"
        f"**Total compute contributed by the community:** {format_duration(stats['total_machine_seconds'])} "
        f"across **{stats['total_machines_ever']}** machines ever "
        f"({stats['machines_active_now']} contributing right now).\n\n"
        "| # | Contributor | Timesteps contributed |\n"
        "|---|---|---|\n"
        f"{rows}\n\n"
        f"_Last updated: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}_\n"
        "<!-- STATS:END -->"
    )


def update_readme(stats_section: str):
    existing = json.loads(gh("api", f"repos/{REPO}/contents/README.md"))
    content = base64.b64decode(existing["content"]).decode()
    new_content = re.sub(
        r"<!-- STATS:START -->.*<!-- STATS:END -->",
        stats_section,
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
    update_readme(render_stats_section(stats))
    publish_checkpoint()


if __name__ == "__main__":
    main()
