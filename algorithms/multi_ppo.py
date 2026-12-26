"""SB3 PPO with the existing PPO1 numerical corrections and explicit run seeds."""
from hashlib import sha256
import pickle

import numpy as np
import torch
from stable_baselines3.common.vec_env import DummyVecEnv

from algorithms.sb3_ppo import Policy, ROLLOUT, SingleWorkerAdam, SlimePPO, clip, learning_rate
from games.sb3_slime import Slime
from policies.multi_slime import Actor, frozen


class ChampionEnv(Slime):
    def __init__(self):
        super().__init__()
        self.champion = Actor("bits")
        self.active = None

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        if seed is not None:
            self.enemy_rng = np.random.default_rng([seed, 55])
        self.active = self.champion
        return obs, info

    def step(self, action):
        view = self.native.game.agent_left.getObservation()
        other = self.active.act(view, False, self.enemy_rng)
        obs, reward, done, _ = self.native.step(action, otherAction=other)
        return obs.astype(np.float32), float(reward), bool(done), False, {}


def create(config):
    env = ChampionEnv if config["method"] == "ppo-selfplay" else Slime
    return SlimePPO(
        Policy, DummyVecEnv([env]), seed=config["seed"], device="cpu", n_steps=ROLLOUT,
        batch_size=64, n_epochs=10, gamma=.99, gae_lambda=.95, learning_rate=learning_rate,
        clip_range=clip, clip_range_vf=None, vf_coef=1., ent_coef=0.,
        normalize_advantage=False, max_grad_norm=float("inf"), target_kl=None,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]),
                           activation_fn=torch.nn.Tanh, ortho_init=False,
                           optimizer_class=SingleWorkerAdam,
                           optimizer_kwargs=dict(betas=(.9, .999), eps=1e-5, foreach=False)))


def signature(env, obs):
    h = sha256(obs.tobytes())
    h.update(torch.get_rng_state().numpy().tobytes())
    h.update(env.native.policy.outputState.tobytes())
    if isinstance(env, ChampionEnv):
        h.update(pickle.dumps(env.enemy_rng.bit_generator.state))
        h.update(env.active.policy_hash.encode())
        h.update(env.champion.policy_hash.encode())
    return h.hexdigest()


def promote(env, model, score):
    if score > .5:
        env.champion = frozen(model)
        return True
    return False
