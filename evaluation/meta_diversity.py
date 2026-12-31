"""Read only committed candidate artifacts. Every candidate sees the same states."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from evaluation.multi_slime import digest, save, table
from games.sb3_slime import Native
from policies.multi_slime import Actor, load_policy

POP = Path("results/slimevolley-population-v1/population-000")
META = {"cma", "cma-selfplay", "ga-selfplay"}


def candidates(root):
    if digest(root/"plan.json") != (root/"approved.sha256").read_text().strip():
        raise ValueError("Plan digest mismatch")
    for run in json.loads((root/"plan.json").read_text())["runs"]:
        method, seed = run["method"], run["seed"]
        if method not in META:
            continue
        folder = root / method / f"seed-{seed}"
        state = json.loads((folder/"status.json").read_text())
        for pct in (70, 80, 90, 100):
            rows = [p for p in state["policies"] if p["marker"] == pct]
            if len(rows) > 1:
                raise ValueError("Duplicate marker")
            yield f"{method}-{seed}-{pct}", method, folder, rows[0] if rows else None


def probes():
    env = Native()
    for i in range(8):
        actor = Actor("rnn" if i % 2 else "random")
        env.seed(810000+i)
        actor.reset(810000+i)
        obs = env.reset()
        for _ in range(512):
            yield obs
            obs, _, done, _ = env.step(actor.act(obs))
            if done:
                obs = env.reset()
    env.close()


def analyze(root, out):
    states = list(probes())
    actions, rows, missing = {}, [], []
    for name, method, folder, row in candidates(root):
        if row is None:
            missing.append(name)
            continue
        path = folder / row["path"]
        if not row["eligible"] or digest(path) != row["sha256"]:
            raise ValueError(f"Invalid candidate {name}")
        actor = load_policy(path, method, row)
        a = np.stack([actor.act(x) for x in states])
        actions[name] = a[:, 1]-a[:, 0]+3*a[:, 2]
        rows.append(dict(name=name, method=method, policy_hash=actor.policy_hash,
                         jump=float(a[:, 2].mean()), stationary=float((a[:, 0] == a[:, 1]).mean())))
    pairs = [dict(a=i, b=j, disagreement=float(np.mean(actions[i] != actions[j])))
             for i, j in combinations(actions, 2)]
    counts = Counter(r["policy_hash"] for r in rows)
    summary = dict(expected=len(rows)+len(missing), saved=len(rows), missing=missing,
                   distinct=len(counts), distinct_actions=len({a.tobytes() for a in actions.values()}),
                   states=len(states), pairs=len(pairs), identical_pairs=sum(p["disagreement"] == 0 for p in pairs),
                   median=float(np.median([p["disagreement"] for p in pairs])),
                   nearest_nonzero=min((p["disagreement"] for p in pairs if p["disagreement"]), default=None))
    out.mkdir(parents=True, exist_ok=False)
    table(out/"candidates.csv", rows)
    table(out/"pairs.csv", pairs)
    save(out/"summary.json", summary)
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=POP)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.output)
