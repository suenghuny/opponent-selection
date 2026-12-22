"""Small deterministic checks for the calibration runner and frozen inference."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from algorithms.deep_ppo import ActorCritic, act, affine, learn, policy_hash
from experiments.calibration import configuration, trajectory
from games.deep_rl import ActionSpec, Transition
from population.deep_rl import load_actor


class Game:
    features = 12
    actions = ActionSpec("binary", 3, 0, 1)

    def reset(self, game_seed, role):
        self.t = 0
        return (np.ones(self.features),)*2

    def step(self, actions):
        self.t += 1
        return Transition((np.ones(self.features),)*2,(1,-1),self.t==7,False)


class CalibrationTests(unittest.TestCase):
    def test_design(self):
        for game in ("slimevolley","sumo-ants"):
            cfg = configuration(game,"full")
            self.assertEqual(cfg["checkpoints"],[32768,131072,524288,1048576])
            self.assertEqual(cfg["population_size"],10)
            self.assertEqual(len(set(cfg["learner_seeds"])),3)
            self.assertEqual(len(set(cfg["pool_seeds"])),2)
            self.assertNotIn("ood",cfg)
            self.assertNotIn(cfg["validation"]["root"],cfg["pool_seeds"])
            self.assertEqual(cfg["psro_steps"],cfg["learner_steps"])

    def test_checkpoint_continuity(self):
        torch.set_num_threads(1)
        cfg = configuration("slimevolley","smoke")
        actor = ActorCritic(12,Game.actions,64,91).frozen()
        args = (Game(),[actor],[1.],cfg,123)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"test"
            final,log = trajectory(path,Game(),cfg,[actor],[1.],123)
            plain,ref = learn(*args,128)
            self.assertEqual(policy_hash(final),policy_hash(plain))
            self.assertEqual(log["curve"],ref["curve"])
            self.assertEqual(log["episodes"],ref["episodes"])
            for r in log["snapshots"]:
                step = r["steps"]
                prefix,_ = learn(*args,step)
                self.assertEqual(policy_hash(load_actor(path,r)),policy_hash(prefix))
                self.assertEqual(r["completed_episodes"],step//7)
            with self.assertRaises(ValueError):
                learn(*args,128,checkpoints=[33],on_checkpoint=lambda *x: None)

    def test_frozen_finite(self):
        policy = ActorCritic(12,Game.actions,64,42).frozen()
        x = np.ones(64,dtype=np.float32)
        with np.errstate(all="raise"):
            y = affine(policy,"body.2",x)
            expected = np.sum(policy["body.2.weight"].astype(float)*x,axis=1)+policy["body.2.bias"]
            np.testing.assert_allclose(y,expected,atol=1e-6)
        rng = np.random.default_rng(42)
        for bad in (np.nan,np.inf):
            with self.assertRaises(ValueError):
                act(policy,np.full(12,bad),rng)
            policy["body.2.bias"][0] = bad
            with self.assertRaises(ValueError):
                act(policy,np.ones(12),rng)
