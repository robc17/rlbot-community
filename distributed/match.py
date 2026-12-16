#!/usr/bin/env python3
"""Plays two saved bots against each other: match.py A.pt B.pt [--games N]"""
import argparse
import json
import multiprocessing as mp
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from learning import new_net
from rlbot_training.env_config import build_env


def _games(job):
    seed, n, path_a, path_b = job
    seen = []
    torch.set_num_threads(1)
    np.random.seed(seed)
    torch.manual_seed(seed)
    nets = []
    for path in (path_a, path_b):
        net = new_net()
        net.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        nets.append(net)
    env, score = build_env(), [0, 0, 0]
    for game in range(n):
        obs = env.reset()
        agents = sorted(obs)
        side = (game + seed) % 2
        who = {agents[side]: nets[0], agents[1 - side]: nets[1]}
        while True:
            with torch.no_grad():
                act = {a: torch.multinomial(torch.softmax(
                    who[a].actor(torch.from_numpy(np.asarray(obs[a], np.float32))[None]), -1), 1)[0].numpy() for a in agents}
            seen.append(obs[agents[side]])
            obs, _, terminated, truncated = env.step(act)
            if all(terminated[a] or truncated[a] for a in agents):
                break
        state = env.state
        if state.goal_scored:
            winner = next(a for a in agents if state.cars[a].team_num == state.scoring_team)
            score[0 if winner == agents[side] else 1] += 1
        else:
            score[2] += 1
    return score, np.asarray(seen[:: max(1, len(seen) // 1000)], np.float32)


def play(a: str, b: str, games: int, processes: int = 8, seed: int = 0, save_situations: str | None = None) -> tuple[int, int, int]:
    """Goals for a, goals for b, games without a goal."""
    per = max(1, games // processes)
    with mp.get_context("spawn").Pool(processes) as pool:
        results = pool.map(_games, [(seed + i, per, a, b) for i in range(processes)])
    total = np.sum([score for score, _ in results], axis=0)
    if save_situations:
        with open(save_situations + ".tmp", "wb") as f:
            np.save(f, np.concatenate([seen for _, seen in results]))
        os.replace(save_situations + ".tmp", save_situations)
    return tuple(int(x) for x in total)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("a"); p.add_argument("b")
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--processes", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-situations")
    args = p.parse_args()
    print(json.dumps(dict(zip(("a_goals", "b_goals", "no_goal"), play(args.a, args.b, args.games, args.processes, args.seed, args.save_situations)))))
