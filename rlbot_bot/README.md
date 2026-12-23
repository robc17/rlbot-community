# Play against CSBot

CSBot is a 1v1 Rocket League bot trained from scratch with PPO on CPU time donated by
the community. This folder is a ready-to-run [RLBot v5](https://wiki.rlbot.org/v5/)
bot. `src/policy.npz` holds the trained weights from the checkpoint named in
`src/policy.json`.

## Quick start

You need Rocket League (Steam or Epic; on Linux via Steam Proton, Heroic, or Legendary).
The start script takes care of the rest.

1. Extract the whole zip.
2. Using the Epic version? Change the launcher in `rlbot.toml` first: `launcher = "Epic"` on
   Windows, or `launcher = "Custom"` with `launcher_arg = "heroic"` or `"legendary"` on Linux.
3. Start it:
   - **Windows:** double-click `Windows.bat`
   - **Linux:** open a terminal in this folder and run `bash Linux.sh`

The first run needs internet and a few minutes: the script sets up Python (3.11 or 3.12) and
its packages in this folder, and downloads RLBotServer if you don't have it. After that it
goes straight to the game.

**Don't open Rocket League yourself.** The bot can only join a game started in RLBot mode,
and the script starts it that way for you. It warns you if the game isn't running, or if
it's open in normal mode and needs closing first.

Then it's a 5-minute 1v1: you are blue, CSBot is orange. Edit `rlbot.toml` to change the
map or teams.

## Manual setup

Only needed if the script doesn't work for you, or you want to use the RLBot GUI.

### What you need

- Rocket League (Steam or Epic; on Linux via Steam Proton, Heroic, or Legendary)
- RLBotServer from RLBot v5:
  - **Windows:** the [RLBot v5 installer](https://github.com/RLBot/launcher/releases/tag/installer)
    sets it up (the RLBot GUI is optional).
  - **Linux:** there's no installer. Download the server binary into this folder
    (see Setup below).
- Python 3.11 or 3.12. **Not 3.13 or newer**: rlgym 2.0.1, which the bot needs, requires
  numpy 1.x, which has no ready-made package for 3.13, and it crashes on import on 3.14.
  Check with `python --version` (Windows) or `python3 --version` (Linux).

No GPU, torch, or RLGym training stack needed: the network runs in numpy.

### Setup (once)

Open a terminal in this folder (the one with `requirements.txt`).

**Windows.** `py -3.12` uses Python 3.12 even if you also have a newer one installed;
change it to `py -3.11` if that's the version you have. If you have neither,
install 3.12 from [python.org](https://www.python.org/downloads/) first.
```
py -3.12 -m venv venv
venv\Scripts\pip install -r requirements.txt
```

**Linux**, if `python3 --version` says 3.11 or 3.12:
```
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```
If it says 3.13 or newer (or you don't have a suitable Python), use [uv](https://docs.astral.sh/uv/),
which downloads Python 3.12 for you. A uv venv has no `pip` of its own, so install with `uv pip`:
```
curl -LsSf https://astral.sh/uv/install.sh | sh     # only if `uv --version` fails
uv venv --python 3.12 venv
uv pip install -p venv -r requirements.txt
```

**Linux also needs RLBotServer** in this folder: there's no installer, and `run.py`
looks for it in the folder you run from. Core v5.0.1 matches the pinned `rlbot` version:
```
curl -LO https://github.com/RLBot/core/releases/download/v5.0.1/RLBotServer
chmod +x RLBotServer
```

`src/bot.toml` expects the venv to be called `venv` and sit right here, next to `src/`.
If you ever need to redo the setup, delete the `venv` folder and start again.

### Play

- **Terminal:** `venv\Scripts\python run.py` (Windows) or `venv/bin/python run.py` (Linux).
  This starts Rocket League and a 5-minute 1v1: you are blue, CSBot is orange.
  Edit `rlbot.toml` to change the launcher, map, or teams. On Linux, `"Steam"` covers
  Proton; for the Epic version use `launcher = "Custom"` with `launcher_arg = "heroic"`
  or `"legendary"`. Run it from this folder so it finds `RLBotServer`.
- **RLBot GUI:** add this folder (or `src/bot.toml`) and pick the bot like any other.

For the best timing, cap Rocket League's frame rate at 120 or 240 FPS (not 360 or uncapped).

## Good to know

- It was trained 1v1 in an Octane and plays best that way. In 2v2 or 3v3 it still
  runs, but it only pays attention to itself and the nearest opponent.
- Set the environment variable `CSBOT_TEMPERATURE` to change how freely it picks
  among its likely moves: `0` always takes its top choice, `1` plays the way it did
  during training (less predictable, sometimes sillier). The default is `0.25`.
- It only knows standard soccer rules on a standard map. Mutators and other modes are untested.

Source, training setup, and how to donate CPU time: https://github.com/robc17/rlbot-community
