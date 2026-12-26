"""Single-run SlimeVolley PPO1 reproduction using SB3 PPO.learn."""
import argparse
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import pickle
import platform
import random
import signal
import time

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from slimevolleygym import slimevolley as native

from algorithms.sb3_ppo import ROLLOUT, SEED, TOTAL, SlimePPO, create
from evaluation.sb3_ppo import evaluate
from games.sb3_slime import Slime

INTERVAL = 500_000


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def identity():
    root = Path(__file__).resolve().parents[1]
    sources = ["algorithms/sb3_ppo.py", "games/sb3_slime.py", "experiments/sb3_ppo.py",
               "evaluation/sb3_ppo.py", "evaluation/official_ppo.py"]
    if digest(Path(native.__file__)) != "09c398e913cdad00d9a4d17a11faf4fcbf00a412e42baa725ef0e354fe6a8fcd":
        raise RuntimeError("Unexpected SlimeVolley source")
    packages = ["numpy", "torch", "gym", "gymnasium", "stable-baselines3", "slimevolleygym"]
    return dict(seed=SEED, total=TOTAL, interval=INTERVAL, python=platform.python_version(),
                versions={p: version(p) for p in packages}, sources={p: digest(root / p) for p in sources})


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def fingerprint(env, obs):
    game = env.game
    h = sha256(obs.tobytes())
    h.update(env.policy.outputState.tobytes())
    h.update(torch.get_rng_state().numpy().tobytes())
    h.update(str((env.t, game.agent_left.life, game.agent_right.life)).encode())
    return h.hexdigest()


class Checkpoints(BaseCallback):
    def __init__(self, root, stop, replay=None):
        super().__init__()
        self.root, self.stop, self.replay = root, stop, replay
        self.interrupt = False
        self.started = time.monotonic()

    def pause(self, *_):
        self.interrupt = True

    def _on_rollout_start(self):
        m = self.model
        # Parameters and Adam remain constant throughout collection. A snapshot
        # here lets SB3 itself rebuild even a partially collected rollout.
        self.origin = pickle.dumps((self.training_env.envs[0], m._last_obs, m._last_episode_starts,
                                    random.getstate(), np.random.get_state(), torch.get_rng_state()))
        if m.num_timesteps % (10 * ROLLOUT) == 0:
            print(f"step={m.num_timesteps} elapsed={time.monotonic()-self.started:.1f}s", flush=True)

    def _on_step(self):
        step = self.num_timesteps
        if self.replay:
            if step == self.replay["step"]:
                if self.signature() != self.replay["signature"]:
                    raise RuntimeError("Replay diverged from the saved RNN match")
                self.replay = None
                print(f"Verified replay through step {step}", flush=True)
            return True
        pause = self.interrupt or step == self.stop
        if step % INTERVAL == 0 or pause:
            folder = self.save(step)
            if step % INTERVAL == 0:
                evaluate(self.model, folder, step)
        return not (pause or self.interrupt)

    def signature(self):
        return fingerprint(self.training_env.envs[0].native, self.locals["new_obs"])

    def save(self, step):
        folder = self.root / f"step-{step:08d}"
        folder.mkdir(exist_ok=True)
        model_path = folder / "model.zip"
        self.model.save(folder / "saving.zip")
        (folder / "saving.zip").replace(model_path)
        state = folder / "rollout.pkl"
        state.write_bytes(self.origin)
        data = dict(step=step, updated_steps=((step-1)//ROLLOUT)*ROLLOUT,
                    signature=self.signature(), model=digest(model_path), rollout=digest(state))
        save_json(folder / "checkpoint.json", data)
        save_json(self.root / "latest.json", data)
        print(f"Checkpoint {folder}", flush=True)
        return folder


def restore(root):
    data = json.loads((root / "latest.json").read_text())
    step = data["step"]
    folder = root / f"step-{step:08d}"
    state, path = folder / "rollout.pkl", folder / "model.zip"
    if digest(state) != data["rollout"] or digest(path) != data["model"]:
        raise RuntimeError("Checkpoint checksum mismatch")
    env, obs, starts, py_rng, np_rng, torch_rng = pickle.loads(state.read_bytes())
    model = SlimePPO.load(path, env=DummyVecEnv([lambda: env]), device="cpu", force_reset=False)
    if model.num_timesteps != step:
        raise RuntimeError("Checkpoint step mismatch")
    if step % INTERVAL == 0:
        evaluate(model, folder, step)
    model.num_timesteps = data["updated_steps"]
    model._last_obs, model._last_episode_starts = obs, starts
    random.setstate(py_rng)
    np.random.set_state(np_rng)
    torch.set_rng_state(torch_rng)
    return model, data


def run(root, resume, stop):
    torch.set_num_threads(1)
    metadata = identity()
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if resume:
            if json.loads((root / "run.json").read_text()) != metadata:
                raise ValueError("Code or environment differs from the original run")
            if (root / "final.zip").exists():
                raise ValueError("Training already completed")
            model, replay = restore(root)
        else:
            save_json(root / "run.json", metadata)
            model = create(DummyVecEnv([Slime]))
            replay = None
        if stop is not None and not (replay["step"] if replay else 0) < stop <= TOTAL:
            raise ValueError("stop-at must be a future absolute step within the training horizon")
        callback = Checkpoints(root, stop, replay)
        previous = {s: signal.signal(s, callback.pause) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            model.learn(total_timesteps=TOTAL-model.num_timesteps, reset_num_timesteps=not resume,
                        callback=callback, log_interval=None)
            if model.num_timesteps >= TOTAL and model.num_timesteps % ROLLOUT == 0:
                model.save(root / "final.zip")
        finally:
            for s, handler in previous.items():
                signal.signal(s, handler)
            model.get_env().close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-at", type=int)
    args = parser.parse_args()
    run(args.output, args.resume, args.stop_at)
