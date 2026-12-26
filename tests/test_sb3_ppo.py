"""Numerical conventions and in-rollout recovery for the SB3-only experiment."""
from importlib.util import find_spec
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch


@unittest.skipUnless(find_spec("stable_baselines3") and find_spec("slimevolleygym"), "optional SB3")
class Reproduction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments import sb3_ppo
        cls.exp = sb3_ppo
        torch.set_num_threads(1)

    def test_fixed_rnn_and_gym019_seed(self):
        env = self.exp.Slime()
        obs, _ = env.reset(seed=721)
        # From unmodified Gym 0.19 / SlimeVolley-v0.
        expected = [1.2, .15, 0, 0, 0, 1.2, -1.142759220796529, 1.4748192722319011, 1.2, .15, 0, 0]
        np.testing.assert_array_equal(obs, np.float32(expected))
        policy = env.native.policy
        self.assertIsInstance(policy, self.exp.native.BaselinePolicy)
        with patch.object(policy, "predict", wraps=policy.predict) as predict:
            env.native.t = 2999
            obs, reward, done, truncated, _ = env.step([0, 1, 1])
            predict.assert_called_once()
            self.assertEqual((reward, done, truncated), (0, True, False))
            np.testing.assert_allclose(obs[:4], [1.25833333, .195, 1.75, 1.35])

    def test_initialization_schedules_and_losses(self):
        from stable_baselines3 import PPO
        e = self.exp
        m = e.create(e.DummyVecEnv([e.Slime]))
        self.assertIsInstance(m, PPO)
        self.assertEqual((m.n_steps, m.batch_size, m.n_epochs), (4096, 64, 10))
        self.assertEqual((m.gamma, m.gae_lambda, m.vf_coef, m.ent_coef), (.99, .95, 1, 0))
        self.assertFalse(m.normalize_advantage)
        self.assertIsNone(m.clip_range_vf)
        self.assertTrue(np.isinf(m.max_grad_norm))
        for start in (0, 4096, 9998336, 19996672):
            m._update_current_progress_remaining(start + 4096, e.TOTAL)
            progress = m._current_progress_remaining
            self.assertAlmostEqual(m.lr_schedule(progress), 3e-4 * (1 - start / e.TOTAL))
            self.assertAlmostEqual(m.clip_range(progress), .2 * (1 - start / e.TOTAL))
        for name, module in m.policy.named_modules():
            if isinstance(module, torch.nn.Linear):
                w = module.weight.detach()
                gain = {"action_net": .01, "value_net": 1}.get(name, np.sqrt(2))
                gram = w @ w.T if w.shape[0] <= w.shape[1] else w.T @ w
                torch.testing.assert_close(gram, torch.eye(len(gram)) * gain**2, atol=1e-6, rtol=1e-5)
                self.assertEqual(module.bias.count_nonzero().item(), 0)
        m.rollout_buffer.advantages[:] = np.arange(4096)[:, None]
        with patch.object(PPO, "train"):
            m.train()
        adv = m.rollout_buffer.advantages
        self.assertAlmostEqual(float(adv.mean()), 0., places=6)
        self.assertAlmostEqual(float(adv.std()), 1., places=6)

    def test_adam_against_mpiadam_formula(self):
        from algorithms.sb3_ppo import SingleWorkerAdam
        parameter = torch.nn.Parameter(torch.zeros(3))
        opt = SingleWorkerAdam([parameter], lr=3e-4, foreach=False)
        x = m = v = np.zeros(3)
        for t in range(1, 31):
            g = np.array([.1, 1e-6, -.3]) / t
            parameter.grad = torch.tensor(g, dtype=torch.float32)
            opt.step()
            m = .9 * m + .1 * g
            v = .999 * v + .001 * g**2
            alpha = 3e-4 * np.sqrt(1 - .999**t) / (1 - .9**t)
            x = x - alpha * m / (np.sqrt(v) + 1e-5)
            np.testing.assert_allclose(parameter.detach().numpy(), x, atol=3e-9, rtol=1e-5)

    def test_resume_equivalence(self):
        # Branch from a single run, including an interrupted rollout with nonempty Adam state.
        e = self.exp
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            if "SB3_CHECKPOINT" in os.environ:
                saved = Path(os.environ["SB3_CHECKPOINT"])
                a.mkdir()
                shutil.copy(saved.parent / "run.json", a)
                shutil.copy(saved / "checkpoint.json", a / "latest.json")
                shutil.copytree(saved, a / saved.name)
            else:
                e.run(a, False, 6000)
            shutil.copytree(a, b)
            step = json.loads((a / "latest.json").read_text())["step"]
            end = step + 4200
            e.run(a, True, end)
            e.run(b, True, step + 57)
            e.run(b, True, end)
            def load(root):
                return e.SlimePPO.load(root / f"step-{end:08d}" / "model.zip").get_parameters()
            left, right = load(a), load(b)
            torch.testing.assert_close(left["policy"], right["policy"], rtol=0, atol=0)
            torch.testing.assert_close(left["policy.optimizer"]["state"],
                                       right["policy.optimizer"]["state"], rtol=0, atol=0)
            for key in ("signature", "updated_steps", "step"):
                self.assertEqual(json.loads((a / "latest.json").read_text())[key],
                                 json.loads((b / "latest.json").read_text())[key])
            (b / f"step-{end:08d}" / "rollout.pkl").write_bytes(b"bad")
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                e.restore(b)
