"""Set SLIME_UPSTREAM to a verified upstream checkout in the dedicated SB2 venv."""
import ast
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.official_population import CANDIDATES, export


class PopulationGate(unittest.TestCase):
    def test_no_automatic_export(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            output = run / "population"
            (run / "runtime.json").write_text('{"stage":"smoke"}')
            for approved in (False, True):
                with self.assertRaises(ValueError):
                    export(run, output, approved)
            self.assertFalse(output.exists())
            self.assertEqual(len(CANDIDATES), 10)
            self.assertEqual(CANDIDATES[0], 2750000)
            self.assertEqual(CANDIDATES[-1], 5000000)


@unittest.skipUnless(os.getenv("SLIME_UPSTREAM"), "requires isolated Stable-Baselines 2 environment")
class Official(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments import official_ppo
        cls.ppo = official_ppo
        cls.upstream = Path(os.environ["SLIME_UPSTREAM"])

    def test_official_settings(self):
        for script in ("train_ppo.py", "train_ppo_selfplay.py"):
            tree = ast.parse((self.upstream / "training_scripts" / script).read_text())
            calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
                     and isinstance(n.func, ast.Name) and n.func.id == "PPO1"]
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0].args[0].id, "MlpPolicy")
            self.assertEqual({kw.arg: ast.literal_eval(kw.value) for kw in calls[0].keywords},
                             self.ppo.PPO_SETTINGS)

    def test_exact_monitor_boundaries(self):
        monitor = self.ppo.Monitor(Path("."), False)
        with patch.object(monitor, "report") as report:
            for step in [499999, 500000, 500001, 1000000, 2750000]:
                monitor.n_calls = step
                monitor._on_step()
            self.assertEqual(report.call_count, 3)

    def test_champion_load(self):
        with TemporaryDirectory() as tmp:
            module = self.ppo.selfplay_module(self.upstream, Path(tmp))
            env = module.SlimeVolleySelfPlayEnv()
            env.reset()
            self.assertIsNone(env.best_model)
            self.assertEqual(module.BEST_THRESHOLD, 0.5)
            for generation in (1, 2):
                Path(tmp, f"history_{generation:08d}.zip").touch()
            with patch.object(module.PPO1, "load") as load:
                env.reset()
                env.reset()
                load.assert_called_once_with(str(Path(tmp, "history_00000002.zip")), env=env)
            env.close()

    def test_pretrained(self):
        import numpy as np
        for mode in ("ppo", "selfplay"):
            model, env = self.ppo.load_pretrained(self.upstream, mode)
            try:
                with TemporaryDirectory() as tmp:
                    result = self.ppo.evaluate(model, env, Path(tmp), 2)
                    self.assertEqual(result["games"], 2)
                    self.assertEqual(json.loads(Path(tmp, "summary.json").read_text()), result)
                    self.assertTrue(np.isfinite(result["payoff"]))
            finally:
                env.close()
                model.sess.close()
