"""Starts RLBot, Rocket League, and a 1v1 match against CSBot (see rlbot.toml)."""
import sys

if sys.version_info >= (3, 14):
    sys.exit(
        "rlgym 2.0.1 (needed by this bot) does not work on Python 3.14+. "
        "Recreate the venv with Python 3.11 or 3.12, e.g.: "
        "rm -rf venv && uv venv --python 3.12 venv && uv pip install -p venv -r requirements.txt"
    )
from pathlib import Path
from time import sleep

from rlbot import flat
from rlbot.managers import MatchManager

if __name__ == "__main__":
    match_manager = MatchManager()
    match_manager.start_match(Path(__file__).parent / "rlbot.toml")
    sleep(5)
    try:
        while (
            match_manager.packet is None
            or match_manager.packet.match_info.match_phase != flat.MatchPhase.Ended
        ):
            sleep(0.1)
    finally:
        match_manager.shut_down()
