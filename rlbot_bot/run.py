"""Starts RLBot, Rocket League, and a 1v1 match against the bot (see rlbot.toml)."""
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
