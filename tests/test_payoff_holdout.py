import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyspiel

from evaluation.payoff_holdout import evaluate, leduc_specs, read_snapshot, score, summaries
from experiments.exp1 import run
from experiments.exp2 import REDUCED, digest, read
from experiments.payoff_freeze import freeze
from games.leduc import leduc
from gp import matrix as matrix_gp


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


class HoldoutTests(unittest.TestCase):
    def test_two_holdouts_same_frozen_decisions(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = read(Path(__file__).parents[1]/"configs/exp1-smoke.json")
            cfg.update(instance_seeds=[11], k_values=[1, 3], random_replicates=2)
            base, frozen = root/"base", root/"frozen"
            run(cfg, base, methods=[*REDUCED, "All"])
            with patch("experiments.exp1.trial", side_effect=AssertionError("no reselection")):
                freeze("matrix", base, None, frozen)
            _, _, instances = read_snapshot(frozen)
            name, item, file = instances[0]
            with np.load(base/f"raw/instances/{name}.npz") as training, np.load(file) as snapshot:
                half = len(item["records"])//2
                np.testing.assert_allclose(matrix_gp.policies(snapshot["gp_trees"]), snapshot["policies"][half:])
                for br, gp in zip(item["records"][:half], item["records"][half:], strict=True):
                    self.assertEqual(br["weights"], gp["weights"])
                    self.assertEqual(br["selection_hash"], gp["selection_hash"])
                    self.assertEqual((br["optimizer"], gp["optimizer"]), ("exact_br", "gp_soft"))
                for record, policy in zip(item["records"], snapshot["policies"], strict=True):
                    values = training["B"] @ training["P"] @ record["weights"]
                    self.assertAlmostEqual(policy @ values, record["train_payoff"])
                    if record["optimizer"] == "exact_br":
                        self.assertAlmostEqual(values.max(), record["train_payoff"])
            before = {p: digest(p) for p in frozen.iterdir()}
            results = []
            with (patch("evaluation.payoff_holdout.plot"),
                  patch("experiments.exp1.trial", side_effect=AssertionError("no reselection")),
                  patch("gp.matrix.evolve", side_effect=AssertionError("no retraining")),
                  patch("gp.evolution.evolve", side_effect=AssertionError("no retraining"))):
                for seed in (100, 200):
                    dest = root/str(seed)
                    evaluate(frozen, dest, seed)
                    self.assertEqual(before, {p: digest(p) for p in frozen.iterdir()})
                    rows = csv_rows(dest/"runs.csv")
                    self.assertEqual({r["method"] for r in rows}, {*REDUCED, "All"})
                    self.assertEqual(len({r["holdout_hash"] for r in rows}), len(instances))
                    details = csv_rows(dest/"opponents.csv")
                    with np.load(dest/f"{name}.npz") as test, np.load(file) as snap:
                        expected = np.einsum("ra,ab,nb->rn", snap["policies"], snap["B"], test["opponents"])
                    for row in rows:
                        self.assertAlmostEqual(float(row["test_payoff"]), expected[int(row["run"])].mean())
                        scores = [r for r in details if r["run"] == row["run"]]
                        self.assertEqual({int(s["opponent"]) for s in scores}, set(range(cfg["population_size"])))
                        self.assertEqual({float(s["weight"]) for s in scores}, {1/cfg["population_size"]})
                        self.assertAlmostEqual(float(row["test_payoff"]), np.mean([float(s["payoff"]) for s in scores]))
                        self.assertEqual(row["training_objective"], row["evaluation_objective"])
                    results.append(rows)
            for a, b in zip(*results, strict=True):
                self.assertNotEqual(a.pop("holdout_hash"), b.pop("holdout_hash"))
                a.pop("test_payoff")
                b.pop("test_payoff")
                self.assertEqual(a, b)
            with self.assertRaisesRegex(ValueError, "fresh"):
                evaluate(frozen, base, 42)
            (frozen/f"{name}.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Changed"):
                evaluate(frozen, root/"changed", 42)

    def test_holdout_chips_both_seats(self):
        game = leduc()
        candidate = game.uniform
        opponents = np.stack([np.eye(3)[game.mask.argmax(axis=1)], np.eye(3)[2-game.mask[:, ::-1].argmax(axis=1)]])
        data = dict(policies=np.array([candidate]), keys=np.array(game.keys))
        values = score("leduc", data, opponents)[0]
        for idx, opponent in enumerate(opponents):
            pair = [game.policy(candidate), game.policy(opponent)]
            def value(order):
                return pyspiel.expected_returns(game.game.new_initial_state(), order, -1, True)[0]
            self.assertAlmostEqual(values[idx], (value(pair)-value(pair[::-1]))/2)
        self.assertFalse(np.all((values >= 0) & (values <= 1)))

    def test_seed_separation_and_fixed_size(self):
        cfg = read(Path(__file__).parents[1]/"configs/exp2.json")
        all_seeds = set()
        for seed in (100, 200):
            for pool in range(cfg["pools"]):
                specs = leduc_specs(cfg, pool, seed)
                self.assertEqual(len(specs), 40)
                self.assertTrue(all(s["iterations"] > 0 for s in specs))
                all_seeds.update(s["seed"] for s in specs)
        self.assertEqual(len(all_seeds), 240)
        self.assertFalse(all_seeds.intersection(range(cfg["pool_seed"], cfg["pool_seed"]+120)))

    def test_equal_instance_weight(self):
        rows = [dict(instance=i, method="Random", K=1, optimizer="exact_br", test_payoff=v)
                for i, v in ((0, -1.), (0, 1.), (1, 1.))]
        self.assertEqual(summaries(rows)[0][0]["mean_holdout_payoff"], .5)
