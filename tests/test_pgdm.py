from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

from evaluation.exp1_report import aggregate, statistics
from experiments.exp1 import METHODS, generate_instance, load_or_run, trial
from selection.exp1 import PGDM, Solver, SolverFailure, pgdm_fixed_support, pgdm_greedy


CFG = json.loads((Path(__file__).resolve().parents[1] / "configs/exp1-smoke.json").read_text())


class PGDMTests(unittest.TestCase):
    def setUp(self):
        self.solver = Solver(1e-9, 30)
        self.a = np.random.default_rng(451).uniform(-1, 1, (7, 5))
        self.q = np.array([.1, .05, .25, .4, .2])

    def test_free_extrema_and_reweighting(self):
        for shift in (-3, 3):
            a = np.array([[1, 0, shift + .25], [0, 1, shift + .75]])
            p, gap = pgdm_fixed_support(a, a[:, 2], [0, 1], self.solver)
            np.testing.assert_allclose(p, [.25, .75, 0])
            self.assertAlmostEqual(gap, 0)
        a = np.array([[0, 2, 3], [0, 0, 0], [0, 0, 1]])
        p, gap = pgdm_fixed_support(a, a[:, 2], [0, 1], self.solver)
        np.testing.assert_allclose(p, [0, 1, 0])
        self.assertAlmostEqual(gap, 1)

    def test_greedy_path_and_oracle(self):
        ref = self.a @ self.q
        for k in (1, 2, 3, 4):
            with patch("selection.exp1.linprog", wraps=linprog) as calls:
                result = pgdm_greedy(self.a, self.q, k, self.solver)
            count = 5*k - k*(k-1)//2
            self.assertEqual(result.metadata["completed_candidates"], count)
            self.assertEqual(calls.call_count, count-5)
            self.assertEqual(result.metadata["pgdm_lp_calls"], calls.call_count)
            self.assertTrue(np.all(np.diff(result.history) <= 1e-9))
            p = result.probabilities
            self.assertTrue(np.all(p >= 0))
            self.assertAlmostEqual(p.sum(), 1)
            self.assertTrue(set(np.flatnonzero(p)) <= set(result.support))
            self.assertAlmostEqual(result.objective, np.ptp(self.a @ p - ref))
            prefix = []
            for chosen, value in zip(result.support, result.history, strict=True):
                scores = {j: pgdm_fixed_support(self.a, ref, prefix+[j], self.solver)[1]
                          for j in range(5) if j not in prefix}
                self.assertEqual(chosen, min(j for j in scores if scores[j] <= min(scores.values())+1e-9))
                self.assertAlmostEqual(value, scores[chosen])
                prefix.append(chosen)
            optimum = min(pgdm_fixed_support(self.a, ref, ids, self.solver)[1]
                          for ids in combinations(range(5), k))
            self.assertLessEqual(optimum, result.objective + 1e-9)
            if k == 1:
                self.assertAlmostEqual(result.objective, np.ptp(self.a-ref[:, None], axis=0).min())

    def test_invariance_ties_and_shortcut(self):
        baseline = pgdm_greedy(self.a, self.q, 3, self.solver)
        for a in (self.a[::-1], self.a + np.arange(5), self.a + np.arange(7)[:, None]):
            result = pgdm_greedy(a, self.q, 3, self.solver)
            np.testing.assert_array_equal(result.support, baseline.support)
            np.testing.assert_allclose(result.history, baseline.history, atol=1e-9)
        result = pgdm_greedy(np.ones((2, 5)), self.q, 3, self.solver)
        np.testing.assert_array_equal(result.support, [0, 1, 2])
        self.assertAlmostEqual(result.objective, 0)
        result = pgdm_greedy(np.eye(5), [1, 0, 0, 0, 0], 3, self.solver)
        np.testing.assert_array_equal(result.probabilities, [1, 0, 0, 0, 0])
        result = pgdm_greedy(self.a, self.q, 5, self.solver)
        np.testing.assert_array_equal(result.probabilities, self.q)
        self.assertEqual(result.objective, 0)
        self.assertTrue(result.metadata["pgdm_shortcut"])
        self.assertEqual(result.metadata["pgdm_lp_calls"], 0)

    def test_invalid_input_and_lp_residual(self):
        for a, q, k in (([], [], 1), ([[np.nan]], [1], 1), ([[1]], [0], 1),
                        ([[1, 0]], [-1, 2], 1), (self.a, self.q, 0), (self.a, self.q, 6)):
            with self.assertRaises(ValueError):
                pgdm_greedy(a, q, k, self.solver)
        fake = SimpleNamespace(status=0, x=np.array([.5, .5, 0, 0]), fun=0.)
        with patch("selection.exp1.linprog", return_value=fake), self.assertRaises(SolverFailure):
            pgdm_fixed_support(self.a, self.a @ self.q, [0, 1], self.solver)

    def test_interrupted_search_checkpoint(self):
        data = generate_instance("random", 4, 11, CFG)
        for status, message in ((1, "Time limit reached"), (4, "numerical failure")):
            attempts = 0

            def interrupt(*args, **kwargs):
                nonlocal attempts
                attempts += 1
                if attempts == 9:
                    return SimpleNamespace(status=status, message=message)
                return linprog(*args, **kwargs)

            identity = dict(instance_id="test", family="random", m=4, N=8, K=3,
                            method=PGDM, selection_seed=None)
            with TemporaryDirectory() as tmp, patch("selection.exp1.linprog", side_effect=interrupt):
                entry = load_or_run(Path(tmp)/"trial.json", identity, data, CFG, self.solver, 0, None)
            row = entry["row"]
            self.assertEqual(row["solver_status"], str(status))
            self.assertEqual(row["pgdm_lp_calls"], 9)
            self.assertEqual(row["completed_candidates"], 16)
            self.assertEqual(row["completed_iterations"], 2)
            self.assertTrue(row["feasible_incumbent"])
            previous = pgdm_greedy(data["A"], data["target_weights"], 2, self.solver)
            np.testing.assert_allclose(entry["distribution"]["weights"], previous.probabilities)
            summary, _ = statistics(aggregate([row]), CFG)
            means = {r["metric"]: r["mean"] for r in summary}
            self.assertEqual(means["timeout_rate"], float(status == 1))
            self.assertGreater(means["selection_seconds"], 0)
            self.assertIsNone(means["target_regret"])

    def test_exp1_certificates_and_scope(self):
        self.assertEqual(METHODS.count(PGDM), 1)
        data = generate_instance("random", 4, 11, CFG)
        metrics, detail = trial(data, PGDM, 3, None, CFG, self.solver, None)
        _, changed = trial(dict(data, C=-data["C"]), PGDM, 3, None, CFG, self.solver, None)
        self.assertEqual(detail["weights"], changed["weights"])
        self.assertIsNone(detail["assignments"])
        self.assertEqual(metrics["distance_seconds"], 0)
        p, q = np.array(detail["weights"]), data["target_weights"]
        gaps = np.array([a-b for a, b in combinations(data["A"], 2)])
        train, target = gaps @ p, gaps @ q
        bound = max(abs(train-target))
        self.assertAlmostEqual(metrics["max_gap_error"], bound)
        self.assertAlmostEqual(metrics["full_gap_error"], np.ptp(data["C"] @ (p-q)))
        certified = abs(train) > bound + 1e-9
        self.assertTrue(np.all((train*target)[certified] > 0))
        self.assertAlmostEqual(metrics["gap_certified_fraction"], certified.mean())
        self.assertLessEqual(bound, metrics["w_rank"]+1e-9)
        self.assertLessEqual(metrics["w_rank"], 2*metrics["w1"]+1e-9)
