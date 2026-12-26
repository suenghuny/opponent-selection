"""Seeded, stochastic SlimeVolley evaluation and headless match recording."""
from contextlib import contextmanager

import cv2
import numpy as np

from algorithms.deep_ppo import act
from algorithms.historical_self_play import check_obs, transition
from games.deep_rl import SlimeVolley

OPPONENTS = ("rnn", "random", "initial")
LEFT, RIGHT = (60, 168, 255), (211, 227, 57)
SIZE = (672, 432)


def frame(game, run, step, opponent, scored, conceded, done):
    screen = np.full((SIZE[1], SIZE[0], 3), (43, 29, 18), np.uint8)

    def label(x, y, text, color=(240, 240, 240)):
        cv2.putText(screen, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .55, color, 1, cv2.LINE_AA)

    def center(obj):
        return round(336 + 14 * obj.x), round(432 - 14 * obj.y)

    cv2.rectangle(screen, (0, 411), (671, 431), (92, 78, 60), -1)
    cv2.rectangle(screen, (329, 383), (343, 411), (172, 164, 149), -1)
    cv2.circle(screen, (336, 383), 7, (172, 164, 149), -1)
    for player, color in ((game.agent_left, LEFT), (game.agent_right, RIGHT)):
        radius = round(14 * player.r)
        cv2.ellipse(screen, center(player), (radius, radius), 0, 180, 360, color, -1, cv2.LINE_AA)
    cv2.circle(screen, center(game.ball), 7, (240, 245, 255), -1, cv2.LINE_AA)
    label(18, 24, f"Seed {run}    Step {step:,}")
    label(18, 53, f"{opponent.upper()} (LEFT)    {conceded}", LEFT)
    label(438, 53, f"{scored}    PPO (RIGHT)", RIGHT)
    if done:
        result = "WIN" if scored > conceded else "LOSS" if scored < conceded else "DRAW"
        label(273, 53, f"PPO {result}")
    return screen


@contextmanager
def movie(path):
    tmp = path.with_suffix(".partial.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 30, SIZE)
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open mp4v encoder for {path}")
    count = 0

    def write(*args):
        nonlocal count
        writer.write(frame(*args))
        count += 1

    try:
        yield write
    finally:
        writer.release()
    reader = cv2.VideoCapture(str(tmp))
    try:
        if not count or not reader.isOpened() or any(not reader.read()[0] for _ in range(count)):
            raise RuntimeError(f"Incomplete or unreadable MP4: {tmp}")
    finally:
        reader.release()
    tmp.replace(path)


def simulator():
    # Upstream Game() draws from legacy NumPy RNG before the first seeded reset.
    state = np.random.get_state()
    try:
        return SlimeVolley()
    finally:
        np.random.set_state(state)


def play(env, actor, initial, run, step, opponent, episode_seed, role, phase, write=None):
    from slimevolleygym.slimevolley import BaselinePolicy

    obs = check_obs(env.reset(episode_seed, role))
    learner, enemy = [np.random.default_rng(s) for s in np.random.SeedSequence(episode_seed).spawn(2)]
    rnn = BaselinePolicy() if opponent == "rnn" else None
    scored = conceded = length = 0
    if write:
        write(env.native.game, run, step, opponent, 0, 0, False)
    while True:
        if rnn is not None:
            other = rnn.predict(obs[1])
        elif opponent == "random":
            other = env.native.action_table[enemy.integers(6)]
        else:
            other = act(initial, obs[1], enemy)
        result = transition(env, (act(actor, obs[0], learner), other))
        obs = result.observations
        length += 1
        scored += int(result.rewards[0] > 0)
        conceded += int(result.rewards[0] < 0)
        if write:
            for _ in range(30 if result.done else 1):
                write(env.native.game, run, step, opponent, scored, conceded, result.done)
        if result.done:
            payoff = scored - conceded
            return dict(run_seed=run, learner_step=step, phase=phase, opponent=opponent,
                        episode_seed=episode_seed, role=("right", "left")[role], payoff=payoff,
                        win=int(payoff > 0), draw=int(payoff == 0), loss=int(payoff < 0),
                        length=length, scored=scored, conceded=conceded)


def summarize(rows):
    out = {k: rows[0][k] for k in ("run_seed", "learner_step", "phase", "opponent")}
    for key in ("payoff", "win", "draw", "loss", "length", "scored", "conceded"):
        out[key] = float(np.mean([r[key] for r in rows]))
    return dict(out, games=len(rows), payoff_std=float(np.std([r["payoff"] for r in rows])))


def plot(path, summary):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(7, 4), layout="constrained")
    ax = fig.subplots()
    for name in OPPONENTS:
        data = [r for r in summary if r["phase"] == "monitor" and r["opponent"] == name]
        ax.plot([r["learner_step"] for r in data], [r["payoff"] for r in data], "o-", label=name)
    ax.set(xlabel="Learner steps", ylabel="Mean native payoff", ylim=(-5.2, 5.2))
    ax.legend()
    fig.savefig(path, format="png")
