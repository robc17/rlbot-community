<img width="440" height="192" alt="csblogo" src="https://github.com/user-attachments/assets/561a5792-f54e-498b-bde9-c540beab3ecd" />

## A 1v1 RLBot training with community donated CPU time

The "CS" is for crowd sourced and was inspired by other distributed projects like
sheepit and SETI. 

It's pretty simple. You run a small docker container (about 290M) that donates
CPU time to train the bot. Your computer plays matches, learns from them, and sends back what it
learned. The server combines everyone's results into one bot. You can help anonymously or pick a
username and earn points on the leaderboard below.

The latest version of the bot (CSBot) is automatically released every 2 hours.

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
   docker run --rm -it --pull=always -v csbot:/data ghcr.io/robc17/rlbot-worker:latest -user YOUR_NAME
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
- [`distributed/Dockerfile`](distributed/Dockerfile) — builds `rlbot-worker:latest`, the exact image you pull above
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
**Total compute contributed by the community:** 0 years, 0 months, 10 days, 13 hours across **9** machines ever (2 contributing right now).

| # | Contributor | Timesteps contributed |
|---|---|---|
| 1 | mc-server | 16,314,819,200 |
| 2 | qu.ack_ | 322,489,184 |
| 3 | buddgaf | 130,251,536 |
| 4 | tommy | 94,663,692 |
| 5 | helper | 84,478,968 |
| 6 | Animentors | 588,136 |
| 7 | wsl2-benchmark | 128,744 |
| 8 | YOUR_NAME | 5,740 |
| 9 | helpersudo | 1,944 |

_Last updated: 2026-12-16 03:56 UTC_
<!-- STATS:END -->

## Using the trained weights

Each release's `actor_critic.pt` is a plain PyTorch state dict (actor + critic), safe to load directly:

```python
import torch
state_dict = torch.load("actor_critic.pt", weights_only=True)
```

See [`rlbot_training/model.py`](rlbot_training/model.py) in this repo for the exact network architecture (three 256-wide hidden layers, discrete action space) to reconstruct before loading the state dict into it.
