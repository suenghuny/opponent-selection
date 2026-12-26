"""Stable-Baselines3 PPO with the single-worker PPO1 numerical conventions."""
from math import sqrt

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy

ROLLOUT = 4096
TOTAL = 20_000_000
SEED = 721


def learning_rate(remaining):
    return 3e-4 * remaining


def clip(remaining):
    return 0.2 * remaining


class SingleWorkerAdam(torch.optim.Adam):
    """Match MpiAdam's epsilon before second-moment bias correction."""
    def step(self, closure=None):
        for group in self.param_groups:
            # All connected MLP parameters advance together.
            param = group["params"][0]
            t = int(self.state[param].get("step", 0)) + 1
            group["eps"] = 1e-5 / sqrt(1 - group["betas"][1] ** t)
        return super().step(closure)


class Policy(ActorCriticPolicy):
    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        # TF dense kernels are [in, out]. Draw in PPO1's pi/vf interleaved order.
        layers = self.mlp_extractor
        for i in (0, 2):
            self.initialize(layers.policy_net[i], sqrt(2))
            self.initialize(layers.value_net[i], sqrt(2))
        self.initialize(self.value_net, 1.)
        self.initialize(self.action_net, .01)

    @staticmethod
    @torch.no_grad()
    def initialize(layer, gain):
        shape = (layer.in_features, layer.out_features)
        u, _, vh = np.linalg.svd(np.random.normal(size=shape), full_matrices=False)
        weights = u if u.shape == shape else vh
        layer.weight.copy_(torch.from_numpy((gain * weights).T))
        layer.bias.zero_()


class SlimePPO(PPO):
    def _update_current_progress_remaining(self, num_timesteps, total_timesteps):
        # SB3 calls this AFTER collecting the rollout. PPO1 schedules BEFORE it.
        start = num_timesteps - self.n_steps
        self._current_progress_remaining = max(0., 1 - start / total_timesteps)

    def train(self):
        adv = self.rollout_buffer.advantages
        std = adv.std()
        if not np.isfinite(std) or std == 0:
            raise FloatingPointError("Invalid rollout advantage variance")
        adv[:] = (adv - adv.mean()) / std
        super().train()
        if not all(torch.isfinite(p).all() for p in self.policy.parameters()):
            raise FloatingPointError("Nonfinite policy after SB3 update")


def create(env):
    return SlimePPO(
        Policy, env, seed=SEED, device="cpu", n_steps=ROLLOUT, batch_size=64,
        n_epochs=10, gamma=.99, gae_lambda=.95, learning_rate=learning_rate,
        clip_range=clip, clip_range_vf=None, vf_coef=1., ent_coef=0.,
        normalize_advantage=False, max_grad_norm=float("inf"), target_kl=None,
        policy_kwargs=dict(net_arch=dict(pi=[64, 64], vf=[64, 64]),
                           activation_fn=torch.nn.Tanh, ortho_init=False,
                           optimizer_class=SingleWorkerAdam,
                           optimizer_kwargs=dict(betas=(.9, .999), eps=1e-5, foreach=False)))
