"""Small CPU checks for the opt-in Rainbow population extension."""
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch


@unittest.skipUnless(all(find_spec(name) for name in ("pfrl", "stable_baselines3", "slimevolleygym")),
                     "requires requirements-rainbow.txt")
class Rainbow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments import multi_algorithm
        from algorithms import multi_rainbow
        cls.cli = multi_algorithm
        cls.rainbow = multi_rainbow
        torch.set_num_threads(1)

    def test_legacy_and_extended_plans(self):
        c = self.cli
        budgets = dict.fromkeys(c.METHODS, 50000)
        old = c.plan(0, budgets)
        p = c.plan(0, budgets, rainbow=True)
        c.validate(old)
        c.validate(p)
        self.assertEqual(old["runs"], p["runs"][:10])
        self.assertEqual(len(set(r["seed"] for r in p["runs"])), 12)
        self.assertEqual(p["runs"][-1]["budget"], 2000000)
        self.assertEqual(c.config("rainbow", 10005, "pilot", 2000000)["markers"],
                         {"1400000":70,"1600000":80,"1800000":90,"2000000":100})
        p["runs"][-1]["budget"] = 500000
        with self.assertRaises(ValueError):
            c.validate(p)

    def test_legacy_bridge_is_narrow(self):
        from experiments.multi_compat import BASE, BRIDGE, compatible
        current = self.cli.config("cma", 10001, "pilot", 10)
        saved = deepcopy(current)
        saved["source"]["git"] = BASE
        for key, (old, _) in BRIDGE.items():
            saved["source"]["sources"][key] = old
        self.assertTrue(compatible(saved, current))
        saved["source"]["sources"]["algorithms/multi_evolution.py"] = "changed"
        self.assertFalse(compatible(saved, current))

    def test_independent_seeds_and_actions(self):
        r = self.rainbow
        for i in range(8):
            self.assertEqual(i, sum(int(v) << k for k,v in enumerate(r.buttons(i))))
        actors = []
        for seed in (7, 7, 8):
            torch.manual_seed(seed)
            actors.append(r.RainbowPolicy(r.network(r.settings(False))))
        a,b,c = actors
        self.assertEqual(a.policy_hash,b.policy_hash)
        self.assertNotEqual(a.policy_hash,c.policy_hash)
        state = torch.get_rng_state()
        for _ in range(10):
            np.testing.assert_equal(a.act(np.ones(12), False), b.act(np.ones(12), False))
        self.assertTrue(torch.equal(state,torch.get_rng_state()))

    def test_replay_and_population_inference(self):
        from experiments.multi_run import Run, read, train
        from policies.multi_slime import load_policy, Actor
        from evaluation.multi_slime import panel, summary
        from evaluation.multi_population import ordered
        c = self.cli
        cfg = c.config("rainbow", 20005, "smoke", 100)
        with TemporaryDirectory() as tmp, patch.object(Run, "monitor"):
            root = Path(tmp)
            a, b = root / "straight", root / "split"
            train(a, cfg, False)
            train(b, cfg, False, 63)
            train(b, cfg, True)
            def restore(path):
                s = read(path / "status.json")
                with (path / "resume" / s["restart"]).open("rb") as f:
                    agent, _, obs, _ = pickle.load(f)
                return s, agent, obs
            sa, x, obs = restore(a)
            sb, y, obs2 = restore(b)
            np.testing.assert_equal(obs,obs2)
            self.assertGreater(sb["updates"],0)
            self.assertEqual((x.t, x.optim_t), (100,y.optim_t))
            for lhs,rhs in ((x.model,y.model),(x.target_model,y.target_model),(x.optimizer,y.optimizer)):
                torch.testing.assert_close(lhs.state_dict(),rhs.state_dict(),rtol=0,atol=0)
            self.assertEqual(x.replay_buffer.beta, y.replay_buffer.beta)
            self.assertEqual(x.replay_buffer.memory.priority_sums.sum(),
                             y.replay_buffer.memory.priority_sums.sum())
            def candidates(state):
                return [(v["unit"],v["policy_hash"]) for v in state["policies"] if v["marker"]]
            self.assertEqual(candidates(sa),candidates(sb))
            self.assertEqual([n for n,_ in candidates(sb)], [70,80,90,100])
            last = sb["policies"][-1]
            policy = load_policy(b / last["path"], "rainbow", last)
            rows = panel(policy,Actor("random"),1,123)
            self.assertEqual(summary(rows)["games"],2)
            entries = [dict(id=m, method=m) for m in ("rainbow","random")]
            ordered(root, entries, [policy,Actor("random")], 2)
            with np.load(root/"payoff/game.npz") as z:
                self.assertEqual(z["payoff"].shape, (2,2))
