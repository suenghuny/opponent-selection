"""Fixed RNN panel and one independent full match per checkpoint."""
import csv
import json
import random

import numpy as np
import torch

from evaluation.official_ppo import record
from games.sb3_slime import Native


def panel(model, games):
    # Batch only the deterministic forward pass. Each match has its own RNN.
    for start in range(0, games, 32):
        active = {}
        for seed in range(start, min(start + 32, games)):
            env = Native()
            env.seed(seed)
            active[seed] = (env, env.reset(), 0)
        while active:
            obs = np.array([state[1] for state in active.values()], dtype=np.float32)
            actions, _ = model.predict(obs, deterministic=True)
            for seed, action in zip(list(active), actions):
                env, _, score = active[seed]
                nxt, reward, done, _ = env.step(action)
                score += int(reward)
                if done:
                    yield dict(seed=seed, payoff=score, length=env.t)
                    env.close()
                    del active[seed]
                else:
                    active[seed] = (env, nxt, score)


def evaluate(model, folder, step, games=1000):
    if (folder / "summary.json").is_file():
        return
    state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        rows = sorted(panel(model, games), key=lambda r: r["seed"])
        with (folder / "episodes.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        scores = np.array([row["payoff"] for row in rows])
        video = record(model, folder, step, factory=Native, label="SB3")
        summary = dict(step=step, games=games, payoff=float(scores.mean()), std=float(scores.std()),
                       wins=int(sum(scores > 0)), draws=int(sum(scores == 0)), losses=int(sum(scores < 0)),
                       mean_length=float(np.mean([row["length"] for row in rows])), video=video)
        tmp = folder / "pending.json"
        tmp.write_text(json.dumps(summary, indent=2))
        tmp.replace(folder / "summary.json")
        print(summary, flush=True)
    finally:
        random.setstate(state[0])
        np.random.set_state(state[1])
        torch.set_rng_state(state[2])
