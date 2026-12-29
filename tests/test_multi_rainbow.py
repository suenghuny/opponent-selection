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

    def test_packed_replay_matches_pfrl_through_eviction_and_restart(self):
        r = self.rainbow
        original = r.pfrl.replay_buffers.PrioritizedReplayBuffer(37, num_steps=3)
        packed = deepcopy(original)
        for replay in (original, packed):
            replay.last_n_transitions.default_factory = r.partial(r.deque, maxlen=3)
        for step in range(250):
            for replay in (original, packed):
                replay.append(np.full(12, step/7), np.int64(step % 8), step%3-1,
                              np.full(12, (step+1)/7), is_state_terminal=step%11 == 10)
            if step == 18:
                r.compact(packed)
            if step < 18:
                continue
            if step % 9 == 0:
                packed = pickle.loads(pickle.dumps(packed, protocol=5))
            np.random.seed(step)
            expected = original.sample(5)
            np.random.seed(step)
            actual = packed.sample(5)
            self.assertEqual(original.memory.sampled_indices, packed.memory.sampled_indices)
            for a, b in zip(expected, actual):
                self.assertEqual(a[0]["weight"], b[0]["weight"])
                self.assertEqual(len(a), len(b))
                for x, y in zip(a, b):
                    for key in ("state", "next_state"):
                        np.testing.assert_array_equal(r.phi(x[key]), y[key])
                    for key in ("action", "reward", "is_state_terminal"):
                        self.assertEqual(x[key], y[key])
            for replay in (original, packed):
                replay.update_errors(np.linspace(.01, 2., 5, dtype=np.float32))
        self.assertEqual(len(packed), 37)
        self.assertEqual(sum(map(len, packed.memory.data.blocks)), 37)

    def test_device_and_profile(self):
        import json
        from experiments.multi_run import train
        r = self.rainbow
        with patch.object(torch.cuda, "is_available", return_value=False):
            self.assertEqual(r.device_for("auto"), torch.device("cpu"))
            with self.assertRaises(ValueError):
                r.device_for("cuda:0")
        cfg = self.cli.config("rainbow", 20005, "smoke", 100)
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "profile"
            train(root, cfg, False, 55, log_every=50, profile=True)
            rows = [json.loads(line) for line in (root / "memory.jsonl").read_text().splitlines()]
            self.assertIn(("train", 50), [(row["event"], row["step"]) for row in rows])
            self.assertGreater(rows[-1]["checkpoint_bytes"], 0)
            self.assertGreater(rows[-1]["rss_mib"], 0)
            self.assertGreater(rows[-1]["steps_per_second"], 0)
            self.assertEqual(rows[-1]["grad_fn"], 0)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_cpu_restart(self):
        from experiments.multi_run import train
        cfg = self.cli.config("rainbow", 20005, "smoke", 100)
        with TemporaryDirectory() as tmp:
            root = Path(tmp) / "gpu"
            train(root, cfg, False, 55, device=self.rainbow.device_for("cuda"))
            train(root, cfg, True, 65, device=self.rainbow.device_for("cuda"))
            train(root, cfg, True, 75, device=torch.device("cpu"))

    def test_original_rainbow_provenance(self):
        from experiments.multi_compat import RAINBOW_BASE, MEMORY_BRIDGE, compatible
        current = self.cli.config("rainbow", 10112, "pilot", 2000000)
        old = deepcopy(current)
        old["source"]["git"] = RAINBOW_BASE
        for name, (digest, _) in MEMORY_BRIDGE.items():
            old["source"]["sources"][name] = digest
        self.assertTrue(compatible(old, current))
        old["rainbow"]["capacity"] //= 2
        self.assertFalse(compatible(old, current))
