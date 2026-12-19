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
from selection.exp1 import (PB_GREEDY, PGDM, Solver, SolverFailure, pgdm_fixed_support,
                            problem_based, problem_based_fixed_support, problem_based_greedy)


CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs/exp1-smoke.json").read_text())


class ProblemBasedGreedyTests(unittest.TestCase):
    def setUp(self):
        self.solver = Solver(1e-9, 30)
        self.a = np.random.default_rng(471).uniform(-1, 1, (6, 5))
        self.q = np.array([.1, .2, .15, .5, .05])

    def test_fixed_support(self):
        a = np.array([[1., 0, 0], [0, 1., 0]])
        p, objective = problem_based_fixed_support(a, [.1, .5], [1, 0], self.solver)
        np.testing.assert_allclose(p, [.3, .7, 0])
        self.assertAlmostEqual(objective, .2)
        # Restrict the MILP to the same columns by placing all reference mass there.
        ids = [4, 0, 2]
        q = np.array([.35, .45, .2])
        ref = self.a[:, ids] @ q
        p, value = problem_based_fixed_support(self.a, ref, ids, self.solver)
        exact = problem_based(self.a[:, ids], q, len(ids), self.solver)
        self.assertAlmostEqual(value, exact.objective)
        np.testing.assert_allclose(p[ids], q)
        self.assertTrue(np.all(p[[1, 3]] == 0))

    def test_nested_search_and_global_lower_bound(self):
        b = self.a @ self.q
        for k in range(1, 5):
            with patch("selection.exp1.linprog", wraps=linprog) as calls:
                result = problem_based_greedy(self.a, self.q, k, self.solver)
            count = 5*k - k*(k-1)//2
            self.assertEqual(result.metadata["completed_candidates"], count)
            self.assertEqual(calls.call_count, count - 5)
            self.assertEqual(result.metadata["pb_greedy_lp_calls"], calls.call_count)
            self.assertEqual(len(set(result.support)), k)
            self.assertTrue(np.all(np.diff(result.history) <= 1e-9))
            p = result.probabilities
            self.assertAlmostEqual(sum(p), 1)
            self.assertTrue(np.all(p >= 0))
            self.assertTrue(set(np.flatnonzero(p)) <= set(result.support))
            self.assertAlmostEqual(result.objective, max(abs(self.a @ p - b)))
            prefix = []
            for j in result.support:
                scores = {i: problem_based_fixed_support(self.a, b, prefix+[i], self.solver)[1]
                          for i in range(5) if i not in prefix}
                self.assertEqual(j, min(i for i in scores if scores[i] <= min(scores.values())+1e-9))
                prefix.append(j)
            optimum = min(problem_based_fixed_support(self.a, b, ids, self.solver)[1]
                          for ids in combinations(range(5), k))
            self.assertLessEqual(optimum, result.objective+1e-9)
            self.assertAlmostEqual(optimum, problem_based(self.a, self.q, k, self.solver).objective)
            if k == 1:
                self.assertAlmostEqual(result.objective, abs(self.a-b[:, None]).max(axis=0).min())

    def test_shortcut_ties_zero_and_validation(self):
        result = problem_based_greedy(self.a, self.q, 5, self.solver)
        np.testing.assert_array_equal(result.probabilities, self.q)
        self.assertEqual(result.objective, 0)
        self.assertTrue(result.metadata["pb_greedy_shortcut"])
        self.assertEqual(result.metadata["pb_greedy_lp_calls"], 0)
        result = problem_based_greedy(np.eye(4), [1, 0, 0, 0], 3, self.solver)
        np.testing.assert_array_equal(result.support, [0, 1, 2])
        np.testing.assert_array_equal(result.probabilities, [1, 0, 0, 0])
        for a, q, k in (([], [], 1), ([[np.inf]], [1], 1), ([[0]], [np.nan], 1),
                        ([[0]], [0], 1), ([[1, 2]], [2, -1], 1), (self.a, self.q, 0),
                        (self.a, self.q, 6), (self.a, self.q, True)):
            with self.assertRaises(ValueError):
                problem_based_greedy(a, q, k, self.solver)

    def test_objectives_and_information(self):
        a = np.array([[.4, 0], [.6, .2]])
        b = a @ [.5, .5]
        self.assertAlmostEqual(pgdm_fixed_support(a, b, [0], self.solver)[1], 0)
        self.assertAlmostEqual(problem_based_fixed_support(a, b, [0], self.solver)[1], .2)
        for p in np.random.default_rng(381).dirichlet(np.ones(5), 20):
            residual = self.a @ (p-self.q)
            self.assertLessEqual(np.ptp(residual), 2*max(abs(residual))+1e-12)
        data = generate_instance("random", 4, 11, CONFIG)
        self.assertEqual(METHODS.count(PB_GREEDY), 1)
        metrics, detail = trial(data, PB_GREEDY, 3, None, CONFIG, self.solver, None)
        changed = dict(data, C=-data["C"], distances=data["ranking_distances"])
        _, other = trial(changed, PB_GREEDY, 3, None, CONFIG, self.solver, None)
        self.assertEqual(detail["weights"], other["weights"])
        self.assertIsNone(detail["assignments"])
        self.assertEqual(metrics["distance_seconds"], 0)
        residual = data["A"] @ (np.array(detail["weights"])-data["target_weights"])
        self.assertAlmostEqual(metrics["pb_greedy_objective"], max(abs(residual)))
        self.assertAlmostEqual(metrics["max_gap_error"], np.ptp(residual))

    def test_timeout_counts_attempt_and_excludes_pair(self):
        data = generate_instance("random", 4, 11, CONFIG)
        identity = dict(instance_id="one", family="random", m=4, N=8, K=3,
                        method=PB_GREEDY, selection_seed=None)
        fake = SimpleNamespace(status=1, message="Time limit reached")
        with TemporaryDirectory() as tmp, patch("selection.exp1.linprog", return_value=fake):
            entry = load_or_run(Path(tmp)/"run.json", identity, data, CONFIG, self.solver, 0, None)
        row = entry["row"]
        self.assertEqual(row["solver_status"], "1")
        self.assertEqual(row["pb_greedy_lp_calls"], 1)
        self.assertGreater(row["pb_greedy_lp_seconds"], 0)
        self.assertEqual(row["pgdm_lp_calls"] + row["milp_calls"], 0)
        self.assertEqual(row["completed_candidates"], 8)
        self.assertEqual(row["completed_iterations"], 1)
        self.assertTrue(row["feasible_incumbent"])
        self.assertAlmostEqual(sum(entry["distribution"]["weights"]), 1)
        success = dict(identity, method=PGDM, solver_status="ok", selection_seconds=.5)
        summary, pairs = statistics(aggregate([row, success]), CONFIG)
        self.assertEqual(next(r["mean"] for r in summary if r["metric"] == "timeout_rate"
                              and r["method"] == PB_GREEDY), 1)
        pair = next(r for r in pairs if r["reference"] == PB_GREEDY and r["metric"] == "selection_seconds")
        self.assertEqual(pair["n_instances"], 0)
        self.assertEqual(pair["missing_instances"], 1)

    def test_inconsistent_objective_rejected(self):
        fake = SimpleNamespace(status=0, x=np.array([.5, .5, 0]), fun=0.)
        with patch("selection.exp1.linprog", return_value=fake), self.assertRaises(SolverFailure):
            problem_based_fixed_support(self.a, self.a @ self.q, [0, 1], self.solver)
