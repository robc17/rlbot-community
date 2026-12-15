<img width="440" height="192" alt="csblogo" src="https://github.com/user-attachments/assets/561a5792-f54e-498b-bde9-c540beab3ecd" />

## A 1v1 RLBot training with community donated CPU time

The "CS" is for crowd sourced and was inspired by other distributed projects like
sheepit and SETI. 

It's pretty simple. You run a small docker container (about 290M) that donates
CPU time to train the bot. You can do so anonymously or supply a username and take
credit for your contribution on the leaderboard below.

The latest version of the bot (CSBot) is automatically released every 2 hours.

## Play against it

Every release includes **[`CSBot.zip`](https://github.com/robc17/rlbot-community/releases/latest/download/CSBot.zip)**,
a ready-to-run [RLBot v5](https://wiki.rlbot.org/v5/) bot built from that release's checkpoint.
No GPU or ML libraries needed. You need:

- Rocket League
- RLBotServer: on Windows, the [RLBot v5 installer](https://github.com/RLBot/launcher/releases/tag/installer)
  sets it up; on Linux, you download it into the bot folder (one command, in the zip's README)
- **Python 3.11, 3.12 or 3.13.** Not 3.14: a library the bot depends on doesn't work on it yet.

Unzip it and follow the README inside, which covers Windows and Linux. In short, on Windows:

```
py -3.12 -m venv venv
venv\Scripts\pip install -r requirements.txt
venv\Scripts\python run.py
```

That starts a 1v1: you're blue, CSBot is orange.

## If you are good at training these things and can give me tips I'm 'buddgaf' on discord.


## How to contribute your CPU

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows, Mac, or Linux — one installer, nothing to configure).
-  ⚠️ On Windows, start Docker Desktop from the Start menu first, so the Docker service is running before the next step.
2. Open a terminal and run:
   ```
   docker run --rm -it --pull=always ghcr.io/robc17/rlbot-worker:latest --server rlbot.playit.plus:54664 --name YOUR_NAME
   ```
   Replace `YOUR_NAME` with any nickname — it's how you'll show up on the leaderboard below. The
   `-it` gives you a live status screen (steps contributed, throughput, connection health) with
   `[P]` to pause and `[Q]` to quit.
3. That's it. Leave it running as long as you like. Pause with `P` in that screen, or stop it
   entirely any time with `Ctrl+C` or `docker stop`.

It uses all available CPU cores by default. If you want to leave some headroom for other things you're doing, add `--processes N` with a smaller number.

## Is this safe?

- **The full source is in this repo** — the server, the worker, the training code. Nothing about what runs on your machine is hidden.
- All connections are relayed anonymously through [playit.gg](https://playit.gg) — your machine never talks directly to anything we control, and your IP isn't visible to the project.
- ⚠️ **Your `--name` is the only way your donated time gets credited.** Reuse the same name every time if you want your contributions to add up on the leaderboard. If you don't provide one, a random name is generated for you automatically.

## Source code

Everything that runs, on your machine and on the server, is in this repo:

- [`distributed/worker.py`](distributed/worker.py) — the volunteer client, what the Docker image actually runs
- [`distributed/Dockerfile`](distributed/Dockerfile) — builds `rlbot-worker:latest`, the exact image you pull above
- [`distributed/server.py`](distributed/server.py) — the learner (PPO training server)
- [`distributed/protocol.py`](distributed/protocol.py) — the wire format between worker and server
- [`distributed/publish.py`](distributed/publish.py) — publishes the checkpoint release (weights + playable bot) and rewrites the stats below, every 2 hours
- [`rlbot_training/`](rlbot_training/) — the RL environment, reward shaping, and model architecture
  - [`rewards.py`](rlbot_training/rewards.py), [`env_config.py`](rlbot_training/env_config.py), [`model.py`](rlbot_training/model.py), [`state_setters.py`](rlbot_training/state_setters.py), [`config_builder.py`](rlbot_training/config_builder.py), [`checkpoints.py`](rlbot_training/checkpoints.py)
- [`rlbot_bot/`](rlbot_bot/) — the RLBot v5 bot in the release zip; [`build_bot_package.py`](build_bot_package.py) builds it from a checkpoint
- [`train.py`](train.py), [`benchmark.py`](benchmark.py), [`smoke_test.py`](smoke_test.py), [`watch_checkpoint.py`](watch_checkpoint.py), [`export_checkpoint.py`](export_checkpoint.py) — training entrypoint and tooling
- [`systemd/`](systemd/) — the service units running the server, local worker, and publish timer

## Stats

<!-- STATS:START -->
**Total in-game play time:** 2 years, 6 months, 4 days, 18 hours of simulated Rocket League (~118x real-time -- RocketSim runs physics far faster than real-time, across many parallel matches at once). That's over 0 years, 0 months, 7 days, 18 hours of wall-clock training.

**Total compute contributed by the community:** 0 years, 0 months, 8 days, 22 hours across **9** machines ever (1 contributing right now).

| # | Contributor | Timesteps contributed |
|---|---|---|
| 1 | mc-server | 14,816,626,820 |
| 2 | qu.ack_ | 322,489,184 |
| 3 | buddgaf | 130,251,536 |
| 4 | tommy | 94,663,692 |
| 5 | helper | 29,639,632 |
| 6 | Animentors | 588,136 |
| 7 | wsl2-benchmark | 128,744 |
| 8 | YOUR_NAME | 5,740 |
| 9 | helpersudo | 1,944 |

_Last updated: 2026-12-15 02:18 UTC_
<!-- STATS:END -->

## Using the trained weights

Each release's `actor_critic.pt` is a plain PyTorch state dict (actor + critic), safe to load directly:

```python
import torch
state_dict = torch.load("actor_critic.pt", weights_only=True)
```

See [`rlbot_training/model.py`](rlbot_training/model.py) in this repo for the exact network architecture (three 256-wide hidden layers, discrete action space) to reconstruct before loading the state dict into it.
