"""Gymnasium interface with the original Gym 0.19 seed stream and finite horizon."""
from hashlib import sha512

import gymnasium as gym
import numpy as np
from slimevolleygym import slimevolley as native


class Native(native.SlimeVolleyEnv):
    def seed(self, seed):
        # Gym 0.19: split the first 64 bits of the seed hash into uint32 words.
        raw = sha512(str(int(seed)).encode()).digest()[:8]
        lo, hi = np.frombuffer(raw, dtype="<u4")
        rng = np.random.RandomState([lo, hi] if hi else [lo])
        self.game = native.Game(np_random=rng)
        self.ale = self.game.agent_right
        return [seed]


class Slime(gym.Env):
    def __init__(self):
        self.native = Native()
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (12,), dtype=np.float32)
        self.action_space = gym.spaces.MultiBinary(3)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.native.seed(seed)
        return self.native.reset().astype(np.float32), {}

    def step(self, action):
        obs, reward, done, _ = self.native.step(action)
        # The built-in BaselinePolicy is the only left player. PPO1 treats
        # both a lost final life and the 3000-step limit as done.
        return obs.astype(np.float32), float(reward), bool(done), False, {}
