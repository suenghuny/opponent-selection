import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from evaluation.exp2_exact_br import distribution, evaluate, optimal_policies, probe_errors, solve
from experiments.exp1 import save_csv, save_json
from experiments.exp2 import REDUCED, archive, digest, metadata, read
from games.leduc import leduc
from main import main


class ExactResponseTests(unittest.TestCase):
    def test_secondary_values_propagate_through_unreachable_sequences(self):
        # At the root, stopping gives 2 and continuing gives either 1 or 4.
        # Both are training optimal. A training-inferior third move would give 10.
        game = SimpleNamespace(keys=["root", "child"], mask=np.array([[1, 1, 1], [1, 1, 0]], bool),
                               parent=np.array([-1, 1]), levels=[np.array([0]), np.array([1])])
        train = np.array([3., 0., 2., 3., 3., 100., 0.])
        target = np.array([2., 0., 10., 1., 4., 100., 0.])
        policies = optimal_policies(game, train, target)
        np.testing.assert_array_equal(policies.argmax(axis=2), [[0, 0], [1, 0], [1, 1]])

    def test_realization_mixture_and_seat_values(self):
        game = leduc()
        tables = [game.uniform, np.eye(3)[game.mask.argmax(axis=1)]]
        reaches, coeff = game.coefficients(tables)
        p, q = np.array([.23, .77]), np.array([.5, .5])
        row = solve(game, reaches, coeff, p, q)
        expected = game.best_response(tables, p)
        np.testing.assert_allclose([row["train_seat0"], row["train_seat1"]], expected, atol=1e-10)
        self.assertAlmostEqual(row["train_payoff"], expected.mean())
        self.assertAlmostEqual(row["target_win"]+row["target_draw"]+row["target_loss"], 1)
        first = optimal_policies(game, coeff @ p, coeff @ q)[0]
        individual = game.outcomes(game.realization(first), reaches).mean(axis=1)
        np.testing.assert_allclose(q @ individual, [row[f"target_{x}"] for x in ("win", "draw", "loss", "payoff")])
        with patch("evaluation.exp2_exact_br.spiel_values", return_value=expected+1):
            with self.assertRaisesRegex(ValueError, "OpenSpiel"):
                solve(game, reaches, coeff, p, q)

    def test_gap_and_zero_weight_selection(self):
        p = [1., 0.] + [0.]*38
        saved = dict(pool=0, K=2, method="test", selection_seed=None, status="ok", matrix_hash="m",
                     selected_ids=[0, 1], support_size=1, weights=p)
        identity = (0, "test", 2, None)
        np.testing.assert_array_equal(distribution(saved, identity, "m"), p)
        for change in (dict(weights=[0.]*40), dict(support_size=2), dict(selection_seed=1),
                       dict(selected_ids=[1, 2]), dict(matrix_hash="other")):
            with self.assertRaises(ValueError):
                distribution(dict(saved, **change), identity, "m")
        errors = probe_errors(np.eye(3), np.array([1., 0., 0.]), np.full(3, 1/3))
        self.assertAlmostEqual(errors["mean_gap_error"], 2/3)
        self.assertAlmostEqual(errors["max_gap_error"], 1.)

    def test_cli_read_only_and_selection_pairing(self):
        with TemporaryDirectory() as tmp:
            base, output = Path(tmp)/"base", Path(tmp)/"report"
            folder = base/"pool-0"
            folder.mkdir(parents=True)
            cfg = dict(read(Path(__file__).parents[1]/"configs/exp2.json"), pools=1, seeds=[11, 29], k_values=[3])
            save_json(base/"metadata.json", metadata(cfg))
            game = leduc()
            archive(folder/"pool.npz", keys=game.keys, tables=np.stack([game.uniform]*40))
            pool_hash = digest(folder/"pool.npz")
            save_json(folder/"pool.json", dict(pool=0, pool_hash=pool_hash))
            save_json(base/"pools.json", [dict(pool=pool_hash, metadata=digest(folder/"pool.json"))])
            archive(folder/"matrix.npz", A=np.zeros((40, 40)))
            matrix_hash = digest(folder/"matrix.npz")
            best = game.best_response([game.uniform], np.ones(1))
            save_json(folder/"matrix.json", dict(pool_hash=pool_hash, matrix_hash=matrix_hash,
                                                 optimum=float(best.mean()), best_by_role=best.tolist()))
            rows = []
            for method in (*REDUCED, "All"):
                k = 40 if method == "All" else 3
                for seed in cfg["seeds"]:
                    rnd = seed if method == "Random" else None
                    file = folder/f"selection-{method}-k{k}-s{rnd}.json"
                    save_json(file, dict(pool=0, method=method, K=k, status="ok", selection_seed=rnd,
                                         selected_ids=list(range(k)), weights=[1/k]*k+[0.]*(40-k),
                                         support_size=k, matrix_hash=matrix_hash))
                    run = folder/"runs"/f"{method}-k{k}-s{seed}"
                    run.mkdir(parents=True)
                    row = dict(pool=0, method=method, K=k, seed=seed, gp_seed=seed, support_size=k,
                               status="ok", generation=cfg["generations"], selection_hash=digest(file),
                               pool_hash=pool_hash, fingerprint=digest(base/"metadata.json"), train_fitness=0.,
                               target_payoff_soft=0., target_payoff_hard=0., target_regret_soft=float(best.mean()),
                               target_regret_hard=float(best.mean()))
                    save_json(run/"result.json", row)
                    save_json(run/"champions.json", [])
                    rows.append(row)
            save_csv(base/"runs.csv", rows)

            def snapshot():
                return {p: digest(p) for p in base.rglob("*") if p.is_file()}

            before = snapshot()
            with (patch("experiments.exp2.train", side_effect=AssertionError),
                  patch("experiments.exp2.reduce_opponents", side_effect=AssertionError),
                  patch("evaluation.exp2_exact_br.plots")):
                main(["exp2-exact-br", "--base", str(base), "--output", str(output)])
            self.assertEqual(snapshot(), before)
            with (output/"exact_br_runs.csv").open() as stream:
                exact = list(csv.DictReader(stream))
            self.assertEqual(len(exact), 6)
            self.assertTrue(all(float(r["target_regret"]) < 1e-9 for r in exact))
            with (output/"exact_br_gp_comparison.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 10)
            with (output/"exact_br_paired.csv").open() as stream:
                pairs = {r["comparator"]: int(r["n"]) for r in csv.DictReader(stream)}
            self.assertEqual((pairs["Random"], pairs["All"]), (2, 1))
            with self.assertRaisesRegex(ValueError, "fresh"):
                evaluate(base, None, base)
            file.write_text(file.read_text()+" ")
            with self.assertRaisesRegex(ValueError, "identity"):
                evaluate(base, None, Path(tmp)/"another")
