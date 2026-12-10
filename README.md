<img width="440" height="192" alt="csblogo" src="https://github.com/user-attachments/assets/561a5792-f54e-498b-bde9-c540beab3ecd" />

## A 1v1 RLBot training with community donated CPU time

The "CS" is for crowd sourced and was inspired by other distributed projects like
sheepit and SETI. 

It's pretty simple. You run a small docker container (about 290M) that donates
CPU time to train the bot. You can do so anonymously or supply a username and take
credit for your contribution on the leaderboard below.

The latest version of the bot automatically released every couple of hours.

## If you are good at training these things and can give me tips I'm 'buddgaf' on discord.


## How to contribute your CPU

1. Install [Docker Desktop](https://www.docker.com/products/docker-desktop/) (Windows, Mac, or Linux — one installer, nothing to configure).
-  ⚠️ If you're using Windows you have start docker from the start menu to get the service running before the next step.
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
**Total in-game play time:** 2 years, 9 months, 24 days, 20 hours of simulated Rocket League (~363x real-time -- RocketSim runs physics far faster than real-time, across many parallel matches at once). That's over 0 years, 0 months, 2 days, 19 hours of wall-clock training.

**Total compute contributed by the community:** 0 years, 0 months, 1 days, 3 hours across **2** machines ever (1 contributing right now).

| # | Contributor | Timesteps contributed |
|---|---|---|
| 1 | mc-server | 3,139,379,444 |
| 2 | buddgaf | 80,752,000 |

_Last updated: 2026-12-10 03:27 UTC_
<!-- STATS:END -->

## Using the trained weights

Each release's `actor_critic.pt` is a plain PyTorch state dict (actor + critic), safe to load directly:

```python
import torch
state_dict = torch.load("actor_critic.pt", weights_only=True)
```

See `rlbot_training/model.py` in this repo for the exact network architecture (three 256-wide hidden layers, discrete action space) to reconstruct before loading the state dict into it.
# RLBot Community

An AI that's learning to play Rocket League 1v1 — trained by whoever wants
to pitch in, not just one person's computer.

## What is this, actually?

This is a Rocket League bot that learns by playing against itself, over
and over, millions of times. After every little stretch of play, its
strategy gets nudged slightly toward whatever worked and away from
whatever didn't. Do that enough times and a bot that starts out just
flailing around eventually learns to chase the ball, then to hit it
on purpose, then to actually aim for the goal. This is a well-established
way to train game-playing AI (it's roughly how AlphaGo and a lot of
competitive-game bots work), just applied to Rocket League.

The catch is that this takes an enormous number of practice matches to get
good, and those matches have to be simulated somewhere. One computer can
only run so many games at once. **So instead of training this on one
machine, anyone can lend their computer some spare CPU time to run extra
practice matches in parallel** — more machines running matches means more
practice happening at the same time, which means the *same* bot improves
faster. It's not "everyone trains their own copy and we pick the best
one" — every contributor's matches feed into one shared, ever-improving
bot.

You don't need to know anything about AI or Rocket League's code to help.
It's one command (see below), it runs quietly in the background, and you
can stop it whenever you want. The project is fully open source (this
whole repo), and you can watch the bot's progress and your own
contribution on the live stats below.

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
**Total in-game play time:** 3 years, 0 months, 12 days, 2 hours of simulated Rocket League (~381x real-time -- RocketSim runs physics far faster than real-time, across many parallel matches at once). That's over 0 years, 0 months, 2 days, 21 hours of wall-clock training.

**Total compute contributed by the community:** 0 years, 0 months, 1 days, 5 hours across **2** machines ever (1 contributing right now).

| # | Contributor | Timesteps contributed |
|---|---|---|
| 1 | mc-server | 3,416,333,528 |
| 2 | buddgaf | 80,752,000 |

_Last updated: 2026-12-10 05:27 UTC_
<!-- STATS:END -->

## Using the trained weights

Each release's `actor_critic.pt` is a plain PyTorch state dict (actor + critic), safe to load directly:

```python
import torch
state_dict = torch.load("actor_critic.pt", weights_only=True)
```

See `rlbot_training/model.py` in this repo for the exact network architecture (three 256-wide hidden layers, discrete action space) to reconstruct before loading the state dict into it.
