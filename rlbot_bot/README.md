# Play against the rlbot-community bot

A 1v1 Rocket League bot trained from scratch with PPO on CPU time donated by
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
- Python 3.11, 3.12 or 3.13 (**not 3.14**: rlgym 2.0.1 crashes on import there).
  If your system Python is 3.14, `uv venv --python 3.12 venv` gets you a working one.

No GPU, torch, or RLGym training stack needed: the network runs in numpy.

## Setup (once)

From inside this folder (the one with `requirements.txt`):

```
python -m venv venv
```
Windows:
```
venv\Scripts\pip install -r requirements.txt
```
Linux:
```
venv/bin/pip install -r requirements.txt
```

Linux only: `run.py` looks for RLBotServer in the folder you run it from, so put
the native Linux binary here (core v5.0.1 matches the pinned `rlbot` version):
```
curl -LO https://github.com/RLBot/core/releases/download/v5.0.1/RLBotServer
chmod +x RLBotServer
```

`src/bot.toml` expects the venv to be called `venv` and sit right here, next to `src/`.

## Play

- **Quickest:** `venv\Scripts\python run.py` (Windows) or `venv/bin/python run.py` (Linux).
  This starts Rocket League and a 5-minute 1v1: you're blue, the bot is orange.
  Edit `rlbot.toml` to change the launcher, map, or teams. On Linux, `"Steam"` covers
  Proton; for the Epic version use `launcher = "Custom"` with `launcher_arg = "heroic"`
  or `"legendary"`. Run it from this folder so it finds `RLBotServer`.
- **RLBot GUI:** add this folder (or `src/bot.toml`) and pick the bot like any other.

For the best timing, cap Rocket League's frame rate at 120 or 240 FPS (not 360 or uncapped).

## Good to know

- It was trained 1v1 in an Octane and plays best that way. In 2v2 or 3v3 it still
  runs, but it only pays attention to itself and the nearest opponent.
- Set the environment variable `RLBOT_COMMUNITY_STOCHASTIC=1` to make it sample
  moves the way it did during training, rather than always taking its top choice.
  That makes it less predictable, and sometimes sillier.
- It only knows standard soccer rules on a standard map. Mutators and other modes are untested.

Source, training setup, and how to donate CPU time: https://github.com/robc17/rlbot-community
