"""Headless SlimeVolley recordings. Models receive native state only."""
import cv2
import numpy as np
from slimevolleygym import slimevolley as native


def render(game, step, name, done, label="PPO1"):
    # Use upstream RGB drawing primitives without activating pixel observations.
    saved = native.PIXEL_MODE
    try:
        native.PIXEL_MODE = True
        image = cv2.cvtColor(game.display(None), cv2.COLOR_RGB2BGR)
    finally:
        native.PIXEL_MODE = saved
    field = cv2.resize(image, (864, 360), interpolation=cv2.INTER_AREA)
    screen = cv2.copyMakeBorder(field, 60, 0, 0, 0, cv2.BORDER_CONSTANT, value=(30, 22, 16))
    scored, conceded = 5 - game.agent_left.life, 5 - game.agent_right.life
    result = "WIN" if scored > conceded else "LOSS" if scored < conceded else "DRAW"
    title = "PRETRAINED" if step is None else f"Step {step:,}"
    labels = [(22, f"{name.upper()} (LEFT)   {conceded}", (255, 165, 90)),
              (325, title if not done else f"{label} {result}", (245, 245, 245)),
              (606, f"{scored}   {label} (RIGHT)", (0, 236, 255))]
    for x, text, color in labels:
        cv2.putText(screen, text, (x, 38), cv2.FONT_HERSHEY_SIMPLEX, .75, color, 2, cv2.LINE_AA)
    return screen


def record(model, folder, step, name="rnn", initial=None, *, factory=native.SlimeVolleyEnv, label="PPO1"):
    seed = {"rnn": 30001, "random": 30002, "initial": 30003}[name]
    env = factory()
    env.seed(seed)
    obs = env.reset()
    rng = np.random.RandomState(seed)
    path = folder / f"vs_{name}.mp4"
    tmp = path.with_suffix(".partial.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), 30, (864, 420))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open mp4v writer: {path}")
    done = False
    payoff = 0
    try:
        writer.write(render(env.game, step, name, False, label))
        while not done:
            other = None
            if name == "random":
                other = env.action_table[rng.randint(6)]
            elif name == "initial":
                other, _ = initial.predict(env.game.agent_left.getObservation(), deterministic=True)
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _ = env.step(action, otherAction=other)
            payoff += reward
            frame = render(env.game, step, name, done, label)
            for _ in range(30 if done else 1):
                writer.write(frame)
    finally:
        writer.release()
        env.close()
    if payoff != env.game.agent_right.life - env.game.agent_left.life:
        raise RuntimeError("Scoreboard mismatch")
    cap = cv2.VideoCapture(str(tmp))
    try:
        if not cap.isOpened() or any(not cap.read()[0] for _ in range(env.t + 30)):
            raise RuntimeError(f"Cannot decode complete match: {path}")
    finally:
        cap.release()
    tmp.replace(path)
    return dict(opponent=name, seed=seed, length=env.t, payoff=int(payoff))
