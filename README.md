<img width="440" height="192" alt="csblogo" src="https://github.com/user-attachments/assets/561a5792-f54e-498b-bde9-c540beab3ecd" />

## A 1v1 RLBot training with community donated CPU time

The "CS" is for crowd sourced and was inspired by other distributed projects like
sheepit and SETI. 

It's pretty simple. You run a small docker container (about 290M) that donates
CPU time to train the bot. Your computer plays matches, learns from them, and sends back what it
learned. The server combines everyone's results into one bot. You can help anonymously or pick a
username and earn points on the leaderboard below.

The latest version of the bot (CSBot) is automatically released every 2 hours.

**Watch it train live: http://rlbot.playit.plus:54664/** (speed, check matches, contributors, hardware, and a log of what the server is doing and why).

## Play against it

Every release includes **[`CSBot.zip`](https://github.com/robc17/rlbot-community/releases/latest/download/CSBot.zip)**,
a ready-to-run [RLBot v5](https://wiki.rlbot.org/v5/) bot built from that release's checkpoint.
No GPU or ML libraries needed, just Rocket League. Extract the whole zip, then:

- **Windows:** double-click `Windows.bat`
- **Linux:** open a terminal in the folder and run `bash Linux.sh`

The script sets up Python, the bot's packages and RLBotServer the first time, then starts
Rocket League for you. Don't open the game yourself: the bot can only join when the script
starts it. On the Epic version, change the launcher in `rlbot.toml` first. The README in the
zip covers that and manual setup.

That starts a 1v1: you're blue, CSBot is orange.

## If you are good at training these things and can give me tips I'm 'buddgaf' on discord.


## How to contribute your CPU

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows, Mac, or Linux — one installer, nothing to configure).
-  ⚠️ On Windows, start Docker Desktop from the Start menu first, so the Docker service is running before the next step.
2. Open a terminal and run:
   ```
   docker run --rm -it --pull=always -v csbot:/data ghcr.io/robc17/rlbot-worker-cpu:latest -user YOUR_NAME
   ```
   Replace `YOUR_NAME` with any nickname. It's how you'll show up on the leaderboard.
3. That's it. Leave it running as long as you like. Press `P` to pause or `Q` to quit.

Next time you can leave the name out, because it's remembered:

| To... | End the command with |
|---|---|
| use a name (and remember it) | `-user YOUR_NAME` |
| use the name you used last time | nothing |
| help without a name | `-anon` |

`-v csbot:/data` is the part that remembers your name, so keep it in the command.

It uses all available CPU cores by default. To leave some for other things you're doing, add
`--processes N` with a smaller number.

### Have an NVIDIA GPU? Use the GPU image

`rlbot-worker-gpu` is the same worker, but it runs the learning step on your NVIDIA graphics
card. Matches are still played on your CPU cores. Add `--gpus all` and change the image name:

```
docker run --rm -it --pull=always --gpus all -v csbot:/data ghcr.io/robc17/rlbot-worker-gpu:latest -user YOUR_NAME
```

- You need an up-to-date NVIDIA driver, version 580 or newer.
- **Windows:** Docker Desktop with the WSL 2 backend (the default) handles `--gpus all` for you.
- **Linux:** install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) first.
- The download is much bigger than the CPU image (about 3 GB), because it includes NVIDIA's CUDA libraries.
- When it starts, it says `learning on <your GPU>`. If it says `learning on CPU`, it can't see the
  GPU, but it still works and still counts.
- It's not for Macs. Use the CPU image there.

Using the old `rlbot-worker` command? It still works: that name points to the CPU image.
Updates while it runs only change the worker's code, never the image, so to switch to the GPU
image, quit and run the command above.

### How points work

Points reward showing up, not having the biggest computer:

- **10 points for every hour** you contribute. Running several computers under one name is still
  one hour per hour.
- **Up to 5 extra points an hour for speed.** An ordinary 8-core computer gets about 3, and no
  machine gets more than 5.
- **A bonus for days in a row** (at least an hour a day): 5% more for each day after the first, up to 50%.

### Automatic updates

While it's running, the worker can update itself when a new version comes out. It hands in its
result, then restarts on the new version in the same window. The server can only announce
that a version exists; the code always comes over HTTPS from this repo, never from the server. It
runs inside the same container with the same limits. To turn this off, add `--no-auto-update`.

## Is this safe?

- **The full source is in this repo** — the server, the worker, the training code. Nothing about what runs on your machine is hidden.
- All connections to the training server are relayed anonymously through [playit.gg](https://playit.gg) — your machine never talks directly to anything we control, and your IP isn't visible to the project.
- **What your computer sends:** your username (or "anonymous"), a random ID for your computer, how
  much it played, and what it learned. Nothing else from your computer is sent.
- **Every result is checked** before it's used. Ones that look very different from everyone else's
  are left out and kept for review.
- Usernames aren't protected by a password, so anyone could type yours. Pick a nickname, not
  anything private.

## Source code

Everything that runs, on your machine and on the server, is in this repo:

- [`distributed/worker.py`](distributed/worker.py) — the volunteer client, what the Docker image actually runs
- [`distributed/launcher.py`](distributed/launcher.py), [`distributed/updater.py`](distributed/updater.py) — start the client and handle automatic updates
- [`distributed/Dockerfile`](distributed/Dockerfile) — builds `rlbot-worker-cpu:latest`, the exact CPU image you pull above
- [`distributed/Dockerfile.gpu`](distributed/Dockerfile.gpu) — builds `rlbot-worker-gpu:latest`, the same worker with CUDA for NVIDIA GPUs
- [`distributed/learning.py`](distributed/learning.py) — playing matches and learning from them (PPO)
- [`distributed/settings.py`](distributed/settings.py), [`distributed/points.py`](distributed/points.py) — remembered username, and how points are counted
- [`distributed/coordinator.py`](distributed/coordinator.py) — the server: hands out the bot, collects and merges results
- [`distributed/screening.py`](distributed/screening.py) — spots results that don't look right
- [`distributed/match.py`](distributed/match.py) — plays two versions of the bot against each other, to make sure it isn't getting worse
- [`distributed/wire.py`](distributed/wire.py) — the format of messages between worker and server
- [`distributed/publish.py`](distributed/publish.py) — publishes the checkpoint release (weights + playable bot) and rewrites the stats below, every 2 hours
- [`rlbot_training/`](rlbot_training/) — the RL environment, reward shaping, and model architecture
  - [`rewards.py`](rlbot_training/rewards.py), [`env_config.py`](rlbot_training/env_config.py), [`model.py`](rlbot_training/model.py), [`state_setters.py`](rlbot_training/state_setters.py), [`config_builder.py`](rlbot_training/config_builder.py), [`checkpoints.py`](rlbot_training/checkpoints.py)
- [`rlbot_bot/`](rlbot_bot/) — the RLBot v5 bot in the release zip; [`build_bot_package.py`](build_bot_package.py) builds it from a checkpoint
- [`train.py`](train.py), [`benchmark.py`](benchmark.py), [`smoke_test.py`](smoke_test.py), [`watch_checkpoint.py`](watch_checkpoint.py), [`export_checkpoint.py`](export_checkpoint.py) — training entrypoint and tooling
- [`systemd/`](systemd/) — the service units running the server, local worker, and publish timer

## Stats

<!-- STATS:START -->
**2** machines contributing right now, **4** so far.

| # | Contributor | Points | Hours | Days in a row |
|---|---|---|---|---|
| 1 | `helper` | 2,727 | 175 | 11 |
| 2 | `bud` | 299 | 19 | 0 |

_Last updated: 2026-12-26 04:49 UTC_
<!-- STATS:END -->

## Using the trained weights

Each release's `actor_critic.pt` is a plain PyTorch state dict (actor + critic), safe to load directly:

```python
import torch
state_dict = torch.load("actor_critic.pt", weights_only=True)
```

See [`rlbot_training/model.py`](rlbot_training/model.py) in this repo for the exact network architecture (three 256-wide hidden layers, discrete action space) to reconstruct before loading the state dict into it.
