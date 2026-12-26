"""Run from the project root with python -m experiments.official_ppo."""
import argparse
import csv
from hashlib import sha256
import importlib.util
import json
import random
from pathlib import Path
import sys

import gym
import numpy as np
import slimevolleygym as slime

from evaluation.official_ppo import record
from experiments.official_population import CANDIDATES
from experiments.sb2_runtime import load_backend, tensorflow

sb = load_backend()
from stable_baselines.common.policies import MlpPolicy
from stable_baselines.common.callbacks import BaseCallback, EvalCallback
from mpi4py import MPI

FILES = {
    "ppo": ("zoo/ppo/best_model.zip", "a1aed108d545892d5f3faccaec1e6a37badc4b801f97f789e0f04394160ffbf8"),
    "selfplay": ("zoo/ppo_sp/history_00000144.zip", "ed4e277cfad052eec4f18a5b2351458d02daae353760ee3439f53306ac889009"),
}


def verify(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected upstream file: {path}")


def evaluate(model, env, folder, games, start=0):
    scores = []
    with (folder / "episodes.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "payoff", "length"])
        for seed in range(start, start + games):
            env.seed(seed)
            obs = env.reset()
            done = False
            score = length = 0
            while not done:
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, done, _ = env.step(action)
                score += int(reward)
                length += 1
            writer.writerow([seed, score, length])
            scores.append(score)
            if len(scores) % 50 == 0:
                stream.flush()
                print(folder, len(scores), np.mean(scores), flush=True)
    x = np.asarray(scores)
    result = dict(games=games, payoff=float(x.mean()), std=float(x.std()),
                  wins=int(sum(x > 0)), draws=int(sum(x == 0)), losses=int(sum(x < 0)))
    (folder / "summary.json").write_text(json.dumps(result, indent=2))
    print(folder, result, flush=True)
    return result


def load_pretrained(upstream, mode):
    name, digest = FILES[mode]
    path = upstream / name
    verify(path, digest)
    env = gym.make("SlimeVolley-v0")
    objects = dict(policy=MlpPolicy, observation_space=env.observation_space, action_space=env.action_space)
    model = sb.PPO1.load(str(path), env=env, custom_objects=objects)
    return model, env


def pretrained(args):
    model, env = load_pretrained(args.upstream, args.mode)
    try:
        evaluate(model, env, args.output, args.games)
        video = record(model, args.output, None)
        (args.output / "video.json").write_text(json.dumps(video, indent=2))
    finally:
        env.close()
        model.sess.close()


PPO_SETTINGS = dict(timesteps_per_actorbatch=4096, clip_param=0.2, entcoeff=0.0,
                    optim_epochs=10, optim_stepsize=3e-4, optim_batchsize=64,
                    gamma=0.99, lam=0.95, schedule="linear", verbose=2)


class Monitor(BaseCallback):
    def __init__(self, folder, smoke):
        super().__init__()
        self.folder = folder
        self.interval = 8192 if smoke else 500000
        self.games = 2 if smoke else 100

    def _on_step(self):
        # PPO1.num_timesteps advances only when a complete rollout is consumed.
        if self.n_calls % self.interval == 0 or self.n_calls in CANDIDATES:
            numpy_state, python_state = np.random.get_state(), random.getstate()
            try:
                self.report()
            finally:
                np.random.set_state(numpy_state)
                random.setstate(python_state)
        return True

    def report(self):
        folder = self.folder / f"step-{self.n_calls:010d}"
        folder.mkdir()
        if not all(np.isfinite(v).all() for v in self.model.get_parameters().values()):
            raise FloatingPointError("Nonfinite PPO1 parameters")
        path = folder / "model.zip"
        temporary = folder / "pending.zip"
        self.model.save(str(temporary))
        temporary.replace(path)
        checkpoint = dict(step=self.n_calls, updated_steps=int(self.model.num_timesteps),
                          model_sha256=sha256(path.read_bytes()).hexdigest())
        (folder / "checkpoint.json").write_text(json.dumps(checkpoint, indent=2))
        if self.n_calls % self.interval:
            return
        # Keep evaluation graph and RNG separate from the learner.
        frozen = sb.PPO1.load(str(path))
        initial = sb.PPO1.load(str(self.folder / "initial.zip"))
        env = gym.make("SlimeVolley-v0")
        try:
            result = evaluate(frozen, env, folder, self.games, start=10000)
            videos = [record(frozen, folder, self.n_calls, name, initial)
                      for name in ("rnn", "random", "initial")]
            result.update(checkpoint, videos=videos)
            (folder / "report.json").write_text(json.dumps(result, indent=2))
        finally:
            env.close()
            frozen.sess.close()
            initial.sess.close()


def selfplay_module(upstream, folder):
    path = upstream / "training_scripts/train_ppo_selfplay.py"
    verify(path, "e2a42e19315eaf498824f19993907fd4c30f2d1cbb11267d0e94d73a556e882d")
    spec = importlib.util.spec_from_file_location("official_slime_selfplay", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.LOGDIR = str(folder)
    return module


def train(args):
    smoke = args.stage == "smoke"
    folder = args.output
    sb.logger.configure(folder=str(folder))
    if args.mode == "selfplay":
        source = selfplay_module(args.upstream, folder)
        make_env = source.SlimeVolleySelfPlayEnv
        callback = source.SelfPlayCallback
        seed, total = source.SEED, source.NUM_TIMESTEPS
        freq, games = source.EVAL_FREQ, source.EVAL_EPISODES
    else:
        verify(args.upstream / "training_scripts/train_ppo.py",
               "9bc6c451fcde65e8c2a68aba82fe43d955c45217255a70bedc6ed7c7e07ccdcb")
        make_env = lambda: gym.make("SlimeVolley-v0")
        callback = EvalCallback
        seed, total = 721, 20000000
        freq, games = 250000, 1000
    if smoke:
        total, freq, games = 8192, 4096, 2
    env = make_env()
    env.seed(seed)
    # The official scripts seed the simulator only. Do not seed PPO1.
    model = sb.PPO1(MlpPolicy, env, **PPO_SETTINGS)
    model.save(str(folder / "initial.zip"))
    before = model.get_parameters()
    official = callback(env, best_model_save_path=str(folder), log_path=str(folder),
                        eval_freq=freq, n_eval_episodes=games, deterministic=args.mode == "ppo")
    monitor = Monitor(folder, smoke)
    settings = dict(environment_seed=seed, total_timesteps=total, eval_freq=freq,
                    episodes=games, monitor_interval=monitor.interval, ppo=PPO_SETTINGS)
    (folder / "settings.json").write_text(json.dumps(settings, indent=2))
    try:
        model.learn(total_timesteps=total, callback=[official, monitor])
        after = model.get_parameters()
        if not any(not np.array_equal(before[k], after[k]) for k in before if "/pi" in k):
            raise RuntimeError("PPO1 actor did not update")
        if not all(np.isfinite(v).all() for v in after.values()):
            raise FloatingPointError("Nonfinite final model")
        model.save(str(folder / "final_model.zip"))
        print("Completed", monitor.n_calls, "environment steps", flush=True)
    finally:
        env.close()
        model.sess.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pretrained", "train", "smoke"])
    parser.add_argument("--mode", choices=list(FILES), default="ppo")
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=1000)
    args = parser.parse_args()
    if args.games < 1 or MPI.COMM_WORLD.size != 1:
        parser.error("Expected positive games and a single MPI process")
    verify(Path(slime.slimevolley.__file__), "09c398e913cdad00d9a4d17a11faf4fcbf00a412e42baa725ef0e354fe6a8fcd")
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(python=sys.version, gym=gym.__version__, tf=tensorflow.__version__,
                    sb=sb.__version__, numpy=np.__version__, mode=args.mode, stage=args.stage)
    (args.output / "runtime.json").write_text(json.dumps(metadata, indent=2))
    if args.stage == "pretrained":
        pretrained(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
