# Play against CSBot

CSBot is a 1v1 Rocket League bot trained from scratch with PPO on CPU time donated by
the community. This folder is a ready-to-run [RLBot v5](https://wiki.rlbot.org/v5/)
bot. `src/policy.npz` holds the trained weights from the checkpoint named in
`src/policy.json`.

## What you need

- Rocket League (Steam or Epic; on Linux via Steam Proton, Heroic, or Legendary)
- RLBotServer from RLBot v5:
  - **Windows:** the [RLBot v5 installer](https://github.com/RLBot/launcher/releases/tag/installer)
    sets it up (the RLBot GUI is optional).
  - **Linux:** there's no installer. Download the server binary into this folder
    (see Setup below).
- Python 3.11, 3.12 or 3.13. **Not 3.14**: rlgym 2.0.1, which the bot needs,
  crashes on import there. Check with `python --version` (Windows) or `python3 --version` (Linux).

No GPU, torch, or RLGym training stack needed: the network runs in numpy.

## Setup (once)

Open a terminal in this folder (the one with `requirements.txt`).

**Windows.** `py -3.12` uses Python 3.12 even if you also have 3.14 installed; change
it to `py -3.11` or `py -3.13` to match the version you have. If you have no 3.11-3.13,
install 3.12 from [python.org](https://www.python.org/downloads/) first.
```
py -3.12 -m venv venv
venv\Scripts\pip install -r requirements.txt
```

**Linux**, if `python3 --version` says 3.11-3.13:
```
python3 -m venv venv
venv/bin/pip install -r requirements.txt
```
If it says 3.14 (or you don't have a suitable Python), use [uv](https://docs.astral.sh/uv/),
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

## Play

- **Quickest:** `venv\Scripts\python run.py` (Windows) or `venv/bin/python run.py` (Linux).
  This starts Rocket League and a 5-minute 1v1: you are blue, CSBot is orange.
  Edit `rlbot.toml` to change the launcher, map, or teams. On Linux, `"Steam"` covers
  Proton; for the Epic version use `launcher = "Custom"` with `launcher_arg = "heroic"`
  or `"legendary"`. Run it from this folder so it finds `RLBotServer`.
- **RLBot GUI:** add this folder (or `src/bot.toml`) and pick the bot like any other.

For the best timing, cap Rocket League's frame rate at 120 or 240 FPS (not 360 or uncapped).

## Good to know

- It was trained 1v1 in an Octane and plays best that way. In 2v2 or 3v3 it still
  runs, but it only pays attention to itself and the nearest opponent.
- Set the environment variable `CSBOT_STOCHASTIC=1` to make it sample
  moves the way it did during training, rather than always taking its top choice.
  That makes it less predictable, and sometimes sillier.
- It only knows standard soccer rules on a standard map. Mutators and other modes are untested.

Source, training setup, and how to donate CPU time: https://github.com/robc17/rlbot-community
