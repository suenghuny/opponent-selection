import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from evaluation.leduc_large_report import comparison, holm, sign_flip
from experiments import leduc_large as large
from experiments.exp2 import read
from games.leduc import leduc


def config():
    cfg = read(Path("configs/leduc-large.json"))
    cfg["panel"] = read(Path(cfg["ood_config"]))
    return cfg


class LargeLeducTests(unittest.TestCase):
    def test_crossed_design(self):
        cfg = config()
        cfg["historical"].update(pools=0, ood=None)
        large.design(cfg)
        self.assertEqual(len(list(large.tasks(cfg))), 105)
        self.assertEqual(len(set(s for _, _, s in large.tasks(cfg) if s is not None)), 10)
        cfg["ood_seeds"][1] = cfg["ood_seeds"][0]
        with self.assertRaisesRegex(ValueError, "ood_seeds"):
            large.design(cfg)

    def test_sign_flip_and_holm(self):
        stats = config()["stats"]
        p, count, exact = sign_flip(np.ones(4), stats, np.random.default_rng(0))
        self.assertEqual((p, count, exact), (2/16, 16, True))
        rows = [dict(raw_p=p) for p in [.04, .01, .03]]
        holm(rows, .05)
        np.testing.assert_allclose([r["holm_p"] for r in rows], [.06, .03, .06])
        self.assertEqual([r["significant"] for r in rows], [False, True, False])

    def test_conditional_and_crossed_units(self):
        stats = dict(config()["stats"], permutations=500, bootstrap=2000)
        # Only the population axis varies. Conditional training-pool uncertainty is zero.
        panel_effect = np.tile(np.arange(10.)-4., (30, 1))
        job = ("ood", 3, "Random", panel_effect, stats)
        result = comparison(job)
        self.assertEqual(result, comparison(job))
        self.assertEqual(result["training_pools"], 30)
        self.assertEqual(result["wins"], 30)
        self.assertEqual(result["sd"], 0.)
        self.assertAlmostEqual(result["conditional_se"], 0.)
        self.assertGreater(result["crossed_se"], 0.)
        self.assertFalse(result["exact"])
        self.assertGreaterEqual(result["raw_p"], 1/501)
        self.assertIsNone(result["cohen_dz"])

    def test_no_gp_and_reuse(self):
        cfg = config()
        cfg["historical"].update(pools=0, ood=None)
        cfg.update(k_values=[], seeds=[11])
        game = leduc()
        tables = np.repeat(game.uniform[None], 40, axis=0)
        with tempfile.TemporaryDirectory() as tmp, patch("experiments.exp2.train", side_effect=AssertionError), \
                patch("experiments.exp2.evolve", side_effect=AssertionError), \
                patch("experiments.exp2.load_pool", return_value=(tables, {"pool_hash": "pool"})), \
                patch("experiments.exp2.load_matrix", return_value=(np.zeros((40, 40)), {"matrix_hash": "matrix"})):
            root = Path(tmp)
            large.freeze_job((root, cfg, 0))
            with patch("experiments.leduc_large.optimal_policies", side_effect=AssertionError):
                large.freeze_job((root, cfg, 0))
            record, = read(root/"frozen/pool-0/records.json")
            self.assertEqual(record["optimizer"], "exact_br")
            self.assertEqual(record["weights"], [1/40]*40)

    def test_incomplete_checkpoint_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"cell"
            def interrupt(folder):
                (folder/"data").write_text("partial")
                raise KeyboardInterrupt
            with self.assertRaises(KeyboardInterrupt):
                large.commit(path, interrupt)
            self.assertFalse(path.exists())
            large.commit(path, lambda folder: (folder/"data").write_text("complete"))
            large.commit(path, interrupt)
            (path/"data").write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "Changed checkpoint"):
                large.commit(path, interrupt)
