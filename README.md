# RLBot Community

A community-trained Rocket League 1v1 bot. Donate idle CPU time and help
train it faster — every contributor's machine adds to the *same* bot's
training throughput, not a separate copy.

## How to contribute your CPU

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows, Mac, or Linux — one installer, nothing to configure).
2. Open a terminal and run:
   ```
   docker run --rm ghcr.io/robc17/rlbot-worker:latest --server rlbot.playit.plus:54664 --name YOUR_NAME
   ```
   Replace `YOUR_NAME` with any nickname — it's how you'll show up on the leaderboard below.
3. That's it. Leave it running as long as you like. Stop it any time with `Ctrl+C` or `docker stop`.

It uses all available CPU cores by default. If you want to leave some headroom for other things you're doing, add `--processes N` with a smaller number.

## Is this safe?

- **The full source is in this repo** — the server, the worker, the training code. Nothing about what runs on your machine is hidden.
- All connections are relayed anonymously through [playit.gg](https://playit.gg) — your machine never talks directly to anything we control, and your IP isn't visible to the project.
- ⚠️ **Your `--name` is the only way your donated time gets credited.** Reuse the same name every time if you want your contributions to add up on the leaderboard. If you don't provide one, a random name is generated for you automatically.

## Stats

<!-- STATS:START -->
**Total in-game play time:** 2 years, 6 months, 3 days, 9 hours of simulated Rocket League (~486x real-time -- RocketSim runs physics far faster than real-time, across many parallel matches at once). That's over 0 years, 0 months, 1 days, 21 hours of wall-clock training.

**Total compute contributed by the community:** 0 years, 0 months, 0 days, 5 hours across **2** machines ever (2 contributing right now).

| # | Contributor | Timesteps contributed |
|---|---|---|
| 1 | mc-server | 788,132,252 |
| 2 | buddgaf | 49,496 |

_Last updated: 2026-12-09 04:50 UTC_
<!-- STATS:END -->

## Using the trained weights

Each release's `actor_critic.pt` is a plain PyTorch state dict (actor + critic), safe to load directly:

```python
import torch
state_dict = torch.load("actor_critic.pt", weights_only=True)
```

See `rlbot_training/model.py` in this repo for the exact network architecture (three 256-wide hidden layers, discrete action space) to reconstruct before loading the state dict into it.
