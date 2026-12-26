"""Continuous CPU PPO against a per-run archive of immutable actors."""
from types import MappingProxyType

import numpy as np
import torch

from algorithms.deep_ppo import ActorCritic, act, advantages, policy_hash, seed, update
from games.deep_rl import SlimeVolley


def freeze(weights):
    # Immutable backing bytes also prevent re-enabling ndarray writes.
    return MappingProxyType({
        k: np.frombuffer(v.tobytes(), dtype=v.dtype).reshape(v.shape)
        for k, v in weights.items()
    })


def check_obs(obs):
    if np.shape(obs) != (2, 12) or not np.isfinite(obs).all():
        raise ValueError("Invalid native observation")
    return obs


def transition(env, actions):
    result = env.step(actions)
    check_obs(result.observations)
    if result.rewards[0] not in (-1, 0, 1) or sum(result.rewards) != 0:
        raise ValueError("Invalid native reward")
    return result


def opponent_index(rng, size):
    return int(rng.integers(size))


class Learner:
    def __init__(self, run, ppo, archive):
        self.run, self.ppo, self.archive = run, ppo, archive
        self.env = SlimeVolley()
        self.model = ActorCritic(12, self.env.actions, ppo["width"], run)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=ppo["lr"])
        self.match, self.shuffle, self.enemy = [
            np.random.default_rng(seed(run, i)) for i in (11, 12, 13)
        ]
        self.step = self.episode = 0
        self.obs = None
        self.actions = []
        self.index = None

    def reset(self):
        return check_obs(self.env.reset(seed(self.run, 21, self.episode), self.episode % 2))

    @torch.no_grad()
    def sample(self):
        if self.obs is None:
            self.obs = self.reset()
            self.index = opponent_index(self.match, len(self.archive))
        action, lp, _, value = self.model(torch.as_tensor(self.obs[0], dtype=torch.float32))
        pair = (action.numpy(), act(self.archive[self.index], self.obs[1], self.enemy))
        result = transition(self.env, pair)
        # Both elimination and the native 3000-step limit end the payoff horizon.
        bootstrap = 0.
        if not result.done:
            nxt = torch.as_tensor(result.observations[0], dtype=torch.float32)
            bootstrap = self.model.critic(self.model.body(nxt * self.model.scale)).item()
        if not np.isfinite([lp.item(), value.item(), bootstrap]).all():
            raise ValueError("Nonfinite PPO prediction")
        row = (self.obs[0], pair[0], lp.item(), value.item(), result.rewards[0],
               bootstrap, int(result.done))
        self.step += 1
        if result.done:
            self.obs = None
            self.episode += 1
            self.actions.clear()
        else:
            self.actions.append(np.asarray(pair, dtype=np.int8).tolist())
            self.obs = result.observations
        return row

    def rollout(self):
        batch = [self.sample() for _ in range(self.ppo["rollout"])]
        _, _, _, values, rewards, bootstrap, ends = zip(*batch)
        adv = advantages(rewards, values, bootstrap, ends, self.ppo["gamma"], self.ppo["gae_lambda"])
        if not np.isfinite(adv).all():
            raise ValueError("Nonfinite advantage")
        # Shared update checks loss and gradient norm before each Adam step.
        loss = update(self.model, self.opt, batch, self.ppo, self.shuffle)
        if not all(torch.isfinite(p).all() for p in self.model.parameters()):
            raise ValueError("Nonfinite PPO parameters")
        return dict(step=self.step, loss=loss, reward=sum(rewards), completed=self.episode,
                    last_opponent=self.index)

    def state(self):
        return dict(step=self.step, model=self.model.state_dict(), optimizer=self.opt.state_dict(),
                    torch_rng=torch.get_rng_state(), match=self.match.bit_generator.state,
                    shuffle=self.shuffle.bit_generator.state, enemy=self.enemy.bit_generator.state,
                    episode=self.episode, index=self.index, actions=self.actions,
                    obs=None if self.obs is None else np.asarray(self.obs).tolist())

    def restore(self, state, step):
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["optimizer"])
        if state["step"] != step or policy_hash(self.model.frozen()) != policy_hash(self.archive[-1]):
            raise RuntimeError("Resume checkpoint mismatch")
        self.step, self.episode = step, state["episode"]
        self.actions, self.index = state["actions"], state["index"]
        if self.actions:
            self.obs = self.reset()
            for actions in self.actions:
                result = transition(self.env, actions)
                if result.done:
                    raise RuntimeError("Unexpected terminal during replay")
                self.obs = result.observations
        if not np.array_equal(self.obs, state["obs"]):
            raise RuntimeError("Cannot reproduce active game")
        for name in ("match", "shuffle", "enemy"):
            getattr(self, name).bit_generator.state = state[name]
        torch.set_rng_state(state["torch_rng"])
