"""One locked native-budget run. Commit only complete artifacts, then update the restart pointer."""
import fcntl
import json
import os
from pathlib import Path
import pickle
import random
import signal
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

from algorithms.multi_evolution import Evolution, Tournament
from algorithms.multi_ppo import SlimePPO, create, frozen, promote, signature
from algorithms.sb3_ppo import ROLLOUT
from evaluation.multi_slime import assess, digest, match, save, summary, table, video
from policies.multi_slime import Actor, mlp


def read(path):
    return json.loads(path.read_text())


def progress(root, state, cfg):
    seconds = state["seconds"]
    speed = state["steps"] / seconds if seconds else 0
    eta = seconds * (cfg["budget"] / state["unit"] - 1) if state["unit"] else None
    print(root, state["status"], f'{cfg["unit"]}={state["unit"]}/{cfg["budget"]}',
          f'steps={state["steps"]} elapsed={seconds:.1f}s steps/s={speed:.1f} eta={eta}', flush=True)


def rng_state():
    return random.getstate(), np.random.get_state(), torch.get_rng_state()


def reset_rng(state):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])


def write_model(model, path):
    tmp = path.with_suffix(".pending.zip")
    model.save(tmp)
    tmp.replace(path)


class Run:
    def __init__(self, root, cfg, resume):
        self.root, self.cfg = root, cfg
        self.paused = False
        self.state = dict(unit=0, steps=0, games=0, promotion_steps=0, evaluation_steps=0,
                          video_steps=0, seconds=0., cpu_seconds=0., monitor_seconds=0.,
                          status="starting", policies=[], promotions=[], monitors=[])
        self.payload = None
        if resume:
            from experiments.multi_compat import compatible
            if not compatible(read(root / "run.json"), cfg):
                raise ValueError("Changed config, source or runtime")
            state = self.state = read(root / "status.json")
            if state["status"] == "complete":
                raise ValueError("Already complete")
            for row in state["policies"]:
                if digest(root / row["path"]) != row["sha256"]:
                    raise ValueError("Saved policy changed")
            for row in state["promotions"]:
                if row["promoted"] and digest(root / row["archive"]) != row["archive_sha256"]:
                    raise ValueError("Champion archive changed")
            path = root / "resume" / state["restart"]
            if digest(path) != state["checksum"]:
                raise ValueError("Damaged restart file")
            with path.open("rb") as stream:
                self.payload = pickle.load(stream)
        else:
            save(root / "run.json", cfg)
            for name in ("checkpoints", "resume", "evaluations", "videos", "champions"):
                (root / name).mkdir()
        self.tick = time.monotonic()
        self.cpu = time.process_time()

    def pause(self, *_):
        self.paused = True

    def commit(self, payload):
        s = self.state
        # Alternate slots, so an interrupted write never damages the committed state.
        index = 1 if s.get("restart") == "0.pkl" else 0
        path = self.root / "resume" / f"{index}.pkl"
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            pickle.dump(payload, stream, protocol=5)
        os.replace(tmp, path)
        now, cpu = time.monotonic(), time.process_time()
        s["seconds"] += now - self.tick
        s["cpu_seconds"] += cpu - self.cpu
        self.tick, self.cpu = now, cpu
        s.update(restart=path.name, checksum=digest(path))
        save(self.root / "status.json", s)
        progress(self.root, s, self.cfg)

    def monitor(self, actor, opponent):
        cfg, s = self.cfg, self.state
        start = time.monotonic()
        key = f'step-{s["steps"]:012d}'
        folder = self.root / "evaluations" / key
        stats = assess(folder, actor, cfg["pairs"], 20000000000)
        s["evaluation_steps"] += sum(v["steps"] for v in stats.values())
        caption = f'{cfg["method"]}    seed {cfg["seed"]}    {cfg["unit"]} {s["unit"]}'
        matches = [("rnn", Actor("rnn")), ("random", Actor("random"))]
        if opponent is not None:
            matches.append(("current_opponent", opponent))
        videos = []
        for i, (name, other) in enumerate(matches):
            path = self.root / "videos" / key / f"vs_{name}.mp4"
            row = video(path, actor, other, 30000000000+i, s["steps"], caption,
                        "current" if i == 2 else name, i == 2 and cfg["method"] == "ppo-selfplay")
            videos.append(row)
            s["video_steps"] += row["length"]
        entry = dict(unit=s["unit"], steps=s["steps"], actor=actor.policy_hash, stats=stats, videos=videos)
        save(folder / "monitor.json", entry)
        s["monitors"].append(entry)
        print("Monitor", key, {k: v["payoff"] for k, v in stats.items()}, flush=True)
        s["monitor_seconds"] += time.monotonic() - start

    def log_policy(self, actor, path, eligible=True):
        s = self.state
        marker = self.cfg["markers"].get(str(s["unit"]))
        s["policies"].append(dict(unit=s["unit"], steps=s["steps"], marker=marker,
                                  eligible=eligible, policy_hash=actor.policy_hash,
                                  path=str(path.relative_to(self.root)), sha256=digest(path)))

    def evolution(self, stop):
        s, cfg = self.state, self.cfg
        ga = cfg["method"] == "ga-selfplay"
        if self.payload:
            engine, rng = self.payload
            reset_rng(rng)
        else:
            engine = Tournament(cfg) if ga else Evolution(cfg)
            self.commit((engine, rng_state()))
        history = []
        while True:
            old = s["steps"]
            event = engine.advance()
            s["unit"] += 1
            s["steps"] += event["steps"]
            s["games"] += event["games"]
            n = s["unit"]
            history.append(dict(unit=n, total_steps=s["steps"], **event))
            monitor = s["steps"] // cfg["interval"] > old // cfg["interval"]
            monitor |= n == cfg["budget"] and not s["monitors"]
            pause = self.paused or n >= stop
            save_now = monitor or pause or str(n) in cfg["markers"] or n % (1000 if ga else 1) == 0
            if not save_now:
                continue
            table(self.root / "training" / f"through-{n:010d}.csv", history)
            history.clear()
            s["last"] = event
            params = engine.representative()
            actor = mlp(params[0], cfg["method"])
            path = self.root / "checkpoints" / f"{n:010d}.json"
            save(path, params)
            self.log_policy(actor, path, ga or params[1] is not None)
            if monitor:
                other = engine.opponent if ga else actor if cfg["method"] == "cma-selfplay" else None
                rng = rng_state()
                self.monitor(actor, other)
                reset_rng(rng)
            s["status"] = "complete" if n == cfg["budget"] else "paused" if pause else "running"
            self.commit((engine, rng_state()))
            if pause:
                return

    def ppo(self, stop):
        if self.payload:
            origin, expected = self.payload
            env, obs, starts, rng, games = pickle.loads(origin)
            path = self.root / self.state["policies"][-1]["path"]
            if digest(path) != self.state["policies"][-1]["sha256"]:
                raise ValueError("Damaged SB3 checkpoint")
            model = SlimePPO.load(path, env=DummyVecEnv([lambda: env]), device="cpu", force_reset=False)
            model.num_timesteps = ((self.state["unit"] - 1) // ROLLOUT) * ROLLOUT
            model._last_obs, model._last_episode_starts = obs, starts
            reset_rng(rng)
        else:
            model = create(self.cfg)
            expected, games = None, 0
        callback = Collector(self, stop, expected, games)
        model.learn(self.cfg["horizon"] - model.num_timesteps, callback=callback,
                    reset_num_timesteps=self.payload is None, log_interval=None)


class Collector(BaseCallback):
    def __init__(self, run, stop, expected, games):
        super().__init__()
        self.run, self.stop, self.expected, self.games = run, stop, expected, games

    def _on_rollout_start(self):
        self.env = self.training_env.envs[0]
        self.origin = pickle.dumps((self.env, self.model._last_obs, self.model._last_episode_starts,
                                    rng_state(), self.games))

    def _on_step(self):
        r, n = self.run, self.num_timesteps
        s, cfg = r.state, r.cfg
        self.games += int(self.locals["dones"][0])
        sp = cfg["method"] == "ppo-selfplay"
        if self.expected is not None:
            if sp and n % cfg["promotion_interval"] == 0:
                if any(p["unit"] == n and p["promoted"] for p in s["promotions"]):
                    self.env.champion = frozen(self.model)
            if n == s["unit"]:
                if signature(self.env, self.locals["new_obs"]) != self.expected or self.games != s["games"]:
                    raise RuntimeError("Rollout replay mismatch")
                self.expected = None
            return True
        promotion = sp and n % cfg["promotion_interval"] == 0
        monitor = n % cfg["interval"] == 0
        pause = r.paused or n >= self.stop
        if not (n == 1 or pause or monitor or promotion or str(n) in cfg["markers"] or n % 100000 == 0):
            return True
        s.update(unit=n, steps=n, games=self.games, updated_steps=((n-1)//ROLLOUT)*ROLLOUT)
        actor = frozen(self.model)
        path = r.root / "checkpoints" / f"{n:010d}.zip"
        write_model(self.model, path)
        r.log_policy(actor, path)
        rng = rng_state()
        if promotion:
            other = pickle.loads(pickle.dumps(self.env.champion))
            games = [match(actor, other, 10000000000+n+i, deterministic=False)
                     for i in range(cfg["promotion_games"])]
            result = summary(games)
            event = dict(unit=n, opponent=other.policy_hash, learner=actor.policy_hash, **result)
            event["promoted"] = promote(self.env, self.model, result["payoff"])
            if event["promoted"]:
                archive = r.root / "champions" / path.name
                write_model(self.model, archive)
                event.update(archive=str(archive.relative_to(r.root)), archive_sha256=digest(archive))
            table(r.root / "evaluations" / f"promotion-{n}.csv", games)
            s["promotions"].append(event)
            s["promotion_steps"] += result["steps"]
        if monitor:
            r.monitor(actor, pickle.loads(pickle.dumps(self.env.champion)) if sp else None)
        reset_rng(rng)
        s["status"] = "complete" if n == cfg["budget"] else "paused" if pause else "running"
        r.commit((self.origin, signature(self.env, self.locals["new_obs"])))
        return not pause


def train(root, cfg, resume, stop=None, **rainbow_options):
    stop = cfg["budget"] if stop is None else stop
    if not 0 < stop <= cfg["budget"]:
        raise ValueError("Invalid stop point")
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        torch.set_num_threads(1)
        random.seed(cfg["seed"])
        np.random.seed(cfg["seed"])
        torch.manual_seed(cfg["seed"])
        run = Run(root, cfg, resume)
        if stop <= run.state["unit"]:
            raise ValueError("Stop must be after last saved point")
        previous = {s: signal.signal(s, run.pause) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            if cfg["method"] == "rainbow":
                from algorithms.multi_rainbow import learn
                learn(run, stop, **rainbow_options)
            elif cfg["method"].startswith("ppo"):
                run.ppo(stop)
            else:
                run.evolution(stop)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
