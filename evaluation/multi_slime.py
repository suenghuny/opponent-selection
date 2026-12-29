"""Independent native matches, monitors, video and public zoo checks."""
import csv
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from evaluation.official_ppo import render
from games.sb3_slime import Native
from policies.multi_slime import Actor, public


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def match(actor, other, seed, role=0, deterministic=True, frame=None, env=None):
    env = Native() if env is None else env
    env.seed(seed)
    players = (actor, other) if role == 0 else (other, actor)
    obs = env.reset(), env.game.agent_left.getObservation()
    for i, p in enumerate(players):
        p.reset([seed, i])
    scored = conceded = 0
    if frame:
        frame(env.game, False)
    while True:
        a, b = (p.act(o, deterministic) for p, o in zip(players, obs))
        right, reward, done, info = env.step(a, otherAction=b)
        obs = right, info["otherObs"]
        signed = reward if role == 0 else -reward
        scored += int(signed > 0)
        conceded += int(signed < 0)
        if frame:
            frame(env.game, done)
        if done:
            diff = env.game.agent_right.life - env.game.agent_left.life
            if scored - conceded != diff * (1 - 2*role):
                raise RuntimeError("Role/reward mismatch")
            return dict(seed=seed, role=role, payoff=scored-conceded, scored=scored,
                        conceded=conceded, length=env.t, win=int(scored > conceded),
                        draw=int(scored == conceded), loss=int(scored < conceded))


def summary(rows):
    values = np.array([r["payoff"] for r in rows])
    return dict(games=len(rows), std=float(values.std()), steps=sum(r["length"] for r in rows),
                **{k: float(np.mean([r[k] for r in rows]))
                   for k in ("payoff", "scored", "conceded", "length", "win", "draw", "loss")})


def panel(actor, other, pairs, start, deterministic=True):
    return [match(actor, other, start+i, role, deterministic)
            for i in range(pairs) for role in (0, 1)]


def video(path, actor, other, seed, step, caption, name, stochastic=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 30, (864, 460))
    if not writer.isOpened():
        raise RuntimeError(f"mp4v unavailable: {path}")

    def frame(game, done):
        img = render(game, step, name, done, "TRAIN")
        img = cv2.copyMakeBorder(img, 0, 40, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(img, caption, (20, 447), cv2.FONT_HERSHEY_SIMPLEX, .62, (230, 230, 230), 1, cv2.LINE_AA)
        for _ in range(30 if done else 1):
            writer.write(img)
    try:
        result = match(actor, other, seed, deterministic=not stochastic, frame=frame)
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(tmp))
    try:
        if not cap.isOpened() or any(not cap.read()[0] for _ in range(result["length"]+30)):
            raise RuntimeError(f"Video decode failed: {path}")
    finally:
        cap.release()
    tmp.replace(path)
    return dict(result, opponent_hash=other.policy_hash, step=step, file=path.name)


def assess(folder, actor, pairs, start, upstream=None):
    opponents = {"rnn": Actor("rnn"), "random": Actor("random")}
    if upstream:
        for method in ("ppo", "ga-selfplay", "cma"):
            opponents["public-"+method] = public(upstream, method)
    rows, stats = [], {}
    for name, other in opponents.items():
        games = panel(actor, other, pairs, start)
        rows.extend(dict(opponent=name, **r) for r in games)
        stats[name] = dict(summary(games), opponent_hash=other.policy_hash)
    table(folder / "episodes.csv", rows)
    save(folder / "summary.json", stats)
    return stats


def benchmark(upstream, method, output, count=1000):
    """eval_agents.py seed 721, persistent baseline, same initial obs for both."""
    actor = public(upstream, method)
    env, other = Native(), Actor("rnn")
    rows = []
    folder = output / method
    folder.mkdir(parents=True, exist_ok=False)
    for seed in range(721, 721+count):
        env.seed(seed)
        obs = left = env.reset()
        done = False
        score = 0
        while not done:
            obs, reward, done, info = env.step(actor.act(obs), other.act(left))
            left = info["otherObs"]
            score += int(reward)
        rows.append(dict(seed=seed, length=env.t, payoff=score, scored=5-env.game.agent_left.life,
                         conceded=5-env.game.agent_right.life, win=int(score>0), loss=int(score<0),
                         draw=int(score==0)))
    table(folder / "episodes.csv", rows)
    result = dict(summary(rows), method=method, policy_hash=actor.policy_hash)
    save(folder / "summary.json", result)
    print(result, flush=True)
