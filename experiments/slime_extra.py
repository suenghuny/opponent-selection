"""Independent CPU population additions. Existing population plans stay sealed."""
import hashlib
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import A2C, DQN
from stable_baselines3.common.callbacks import BaseCallback

from evaluation.multi_slime import assess, digest, save
from games.sb3_slime import Native
from policies.multi_slime import Actor, load_policy as legacy_policy

MODELS = {"a2c": A2C, "dqn": DQN}
OPPONENTS = ("rnn", "random", "rule-chase", "rule-guard", "rule-intercept")


def buttons(code):
    return np.array([(int(code) >> i) & 1 for i in range(3)], dtype=np.int8)


class Rule:
    def __init__(self, params):
        self.params = params
        self.policy_hash = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()

    def reset(self, seed):
        pass

    def act(self, observation, deterministic=True, rng=None):
        x, _, _, _, bx, by, vx, vy = observation[:8]
        p = self.params
        target = bx + vx*p["lead"]
        if target < 0:
            target = p["home"]
        dx = np.clip(target, p["limit"], 2.2)-x
        jump = abs(x-bx) < p["reach"] and by < p["height"] and vy < .5
        return np.array([dx < -p["dead"], dx > p["dead"], jump], dtype=np.int8)


def rule(style, seed):
    rng = np.random.default_rng(seed)
    lead, limit = {"chase": (0., .2), "guard": (.1, .95), "intercept": (.35, .25)}[style]
    return Rule(dict(style=style, lead=lead, limit=limit, home=rng.uniform(.7, 1.6),
                     dead=rng.uniform(.03, .15), reach=rng.uniform(.25, .65), height=rng.uniform(.6, 1.25)))


class Frozen:
    def __init__(self, model):
        self.model = model
        h = hashlib.sha256(type(model).__name__.encode())
        net = model.q_net if isinstance(model, DQN) else model.policy
        for key, value in sorted(net.state_dict().items()):
            h.update(key.encode())
            h.update(value.detach().cpu().numpy().tobytes())
        self.policy_hash = h.hexdigest()

    def reset(self, seed):
        pass

    def act(self, observation, deterministic=True, rng=None):
        return buttons(self.model.predict(np.asarray(observation, np.float32), deterministic=True)[0].item())


def load_policy(path, method, metadata=None):
    if method in MODELS:
        actor = Frozen(MODELS[method].load(path, device="cpu"))
    elif method == "rule":
        actor = Rule(json.loads(Path(path).read_text()))
    else:
        return legacy_policy(path, method, metadata)
    if metadata and actor.policy_hash != metadata["policy_hash"]:
        raise ValueError("Policy mismatch")
    return actor


class Against(gym.Env):
    observation_space = gym.spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)
    action_space = gym.spaces.Discrete(8)

    def __init__(self, opponents):
        self.env = Native()
        self.opponents = opponents

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.env.seed(seed)
        self.other = self.opponents[self.np_random.integers(len(self.opponents))]
        self.other.reset(int(self.np_random.integers(2**32)))
        return self.env.reset().astype(np.float32), {}

    def step(self, action):
        left = self.env.game.agent_left.getObservation()
        obs, reward, done, _ = self.env.step(buttons(action), otherAction=self.other.act(left))
        return obs.astype(np.float32), float(reward), bool(done), False, {}

    def close(self):
        self.env.close()


def validate(job):
    method = job["method"]
    budget = job["budget"]
    if type(budget) is not int or type(job["seed"]) is not int or not 0 < job["seed"] < 2**31:
        raise ValueError("Invalid seed or budget")
    if method == "rule":
        if job["style"] not in ("chase", "guard", "intercept") or budget != 1:
            raise ValueError("Invalid rule design")
    elif method in MODELS:
        names = job["opponents"]
        if not isinstance(names, list) or not names or len(set(names)) != len(names) or not set(names) <= set(OPPONENTS):
            raise ValueError("Invalid opponent set")
        if budget < 200 or budget % 200:
            raise ValueError("Use multiples of 200 for exact rollout boundaries")
    else:
        raise ValueError("Unknown method")


def generate(root, job):
    validate(job)
    torch.set_num_threads(1)
    method, seed, budget = job["method"], job["seed"], job["budget"]
    folder = root/method/f"seed-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    save(folder/"run.json", dict(job, unit="policies" if method == "rule" else "steps"))
    start = time.monotonic()
    state = dict(policies=[], monitors=[], steps=0, unit=0)

    def progress(unit, status):
        state.update(unit=unit, steps=0 if method == "rule" else unit, seconds=time.monotonic()-start, status=status)
        save(folder/"status.json", state)

    def checkpoint(unit, pct, model):
        if method == "rule":
            path = folder/"rule.json"
            save(path, model.params)
            actor = model
        else:
            path = folder/f"{unit}.zip"
            model.save(path)
            actor = Frozen(model)
        state["policies"].append(dict(marker=pct, unit=unit, path=path.name, sha256=digest(path),
                                      policy_hash=actor.policy_hash, eligible=True))
        progress(unit, "evaluating")
        stats = assess(folder/"evaluations"/str(unit), actor, 10, 20000000000)
        state["monitors"].append(dict(unit=unit, steps=state["steps"], actor=actor.policy_hash, stats=stats))
        progress(unit, "complete" if unit == budget else "running")

    class Markers(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % 5000 == 0:
                progress(self.num_timesteps, "running")
            return True

        def _on_rollout_start(self):
            for pct in (70, 80, 90):
                if self.num_timesteps == budget*pct//100:
                    checkpoint(self.num_timesteps, pct, self.model)

    progress(0, "running")
    try:
        if method == "rule":
            checkpoint(1, 100, rule(job["style"], seed))
        else:
            opponents = [rule(name[5:], seed) if name.startswith("rule-") else Actor(name)
                         for name in job["opponents"]]
            env = Against(opponents)
            try:
                model = MODELS[method]("MlpPolicy", env, seed=seed, device="cpu")
                model.learn(budget, callback=Markers())
                if model.num_timesteps != budget or len(state["policies"]) != 3:
                    raise RuntimeError("Unexpected checkpoint schedule")
                checkpoint(budget, 100, model)
            finally:
                env.close()
    except BaseException:
        progress(state["unit"], "needs_review")
        raise
