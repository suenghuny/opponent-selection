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
from experiments.exp1 import PROBLEM_BASED, generate_instance, load_or_run, trial
from selection.exp1 import Solver, SolverFailure, problem_based


CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs/exp1-smoke.json").read_text())
TOL = CONFIG["solver_feasibility_tolerance"]


def enumerate_optimum(b, target, k):
    best = np.inf
    for size in range(1, k + 1):
        for ids in combinations(range(len(target)), size):
            columns = b[:, ids]
            rhs = b @ target
            inequalities = np.column_stack((np.vstack((columns, -columns)), -np.ones(2*len(b))))
            result = linprog(np.r_[np.zeros(size), 1], A_ub=inequalities, b_ub=np.r_[rhs, -rhs],
                             A_eq=[np.r_[np.ones(size), 0]], b_eq=[1], method="highs")
            if not result.success:
                raise AssertionError(result.message)
            best = min(best, result.fun)
    return best


class ProblemBasedTests(unittest.TestCase):
    def setUp(self):
        self.solver = Solver(TOL, CONFIG["solver_time_limit_seconds"])

    def test_support_enumeration_and_monotonicity(self):
        target = np.array([.1, .25, 0, .5, .15])
        rng = np.random.default_rng(19)
        for b in (rng.uniform(-1, 1, (3, 5)), rng.uniform(-1, 1, (5, 5))):
            previous = np.inf
            for k in range(1, 6):
                result = problem_based(b, target, k, self.solver)
                p = result.probabilities
                self.assertEqual(result.status, 0)
                self.assertGreaterEqual(result.seconds, 0)
                np.testing.assert_array_equal(result.support, np.flatnonzero(p > TOL))
                self.assertLessEqual(len(result.support), k)
                self.assertTrue(np.all(p >= 0))
                self.assertAlmostEqual(p.sum(), 1)
                self.assertTrue(np.all(np.abs(b @ (p - target)) <= result.objective + TOL))
                self.assertAlmostEqual(result.objective, enumerate_optimum(b, target, k), delta=TOL)
                self.assertLessEqual(result.objective, previous + TOL)
                previous = result.objective
                if k == 1:
                    single = np.max(np.abs(b - (b @ target)[:, None]), axis=0)
                    self.assertAlmostEqual(result.objective, single.min(), delta=TOL)
            self.assertLessEqual(previous, TOL)

    def test_information_access_and_full_simplex(self):
        data = generate_instance("random", 4, 11, CONFIG)
        for method, key in PROBLEM_BASED.items():
            metrics, detail = trial(data, method, 3, None, CONFIG, self.solver, None)
            p = np.asarray(detail["weights"])
            delta = p - data["target_weights"]
            pure = data["C"] @ delta
            policies = np.vstack((np.eye(4), data["P"].T))
            self.assertAlmostEqual(metrics["full_payoff_error"], max(abs(policies @ pure)))
            self.assertAlmostEqual(metrics["problem_objective"], max(abs(data[key] @ delta)))
            other = "C" if key == "A" else "A"
            altered = dict(data, **{other: -data[other]})
            _, changed = trial(altered, method, 3, None, CONFIG, self.solver, None)
            np.testing.assert_allclose(changed["weights"], p)

    def test_inputs_and_residuals(self):
        for b, q, k in (([], [1], 1), ([[np.nan]], [1], 1), ([[0]], [0, 1], 1),
                        ([[0, 1]], [2, -1], 1), ([[0]], [np.inf], 1), ([[0]], [.5], 1),
                        ([[0]], [1], 0), ([[0]], [1], 2), ([[0]], [1], True), ([[0]], [1], 1.5)):
            with self.assertRaises(ValueError):
                problem_based(b, q, k, self.solver)
        for x, gap in (([1, 0, 0], 0), ([1, 1, .1], 0), ([1, 1, 0], .01)):
            fake = SimpleNamespace(status=0, x=np.array(x), fun=x[-1], mip_gap=gap)
            with patch("selection.exp1.milp", return_value=fake), self.assertRaises(SolverFailure):
                problem_based([[0]], [1], 1, self.solver)

    def test_failures_are_missing(self):
        data = generate_instance("random", 4, 11, CONFIG)
        for status, incumbent in ((1, np.ones(17)), (2, None), (4, None)):
            fake = SimpleNamespace(status=status, message="failed", x=incumbent, mip_gap=.2)
            identity = dict(instance_id="test", family="random", m=4, N=8, K=3,
                            method="Problem-based-probe", selection_seed=None)
            with TemporaryDirectory() as directory, patch("selection.exp1.milp", return_value=fake):
                entry = load_or_run(Path(directory)/"run.json", identity, data, CONFIG, self.solver, 0, None)
            row = entry["row"]
            self.assertEqual(row["solver_status"], str(status))
            self.assertIsNone(entry["distribution"]["weights"])
            self.assertNotIn("problem_objective", row)
            summary, _ = statistics(aggregate([row]), CONFIG)
            means = {item["metric"]: item["mean"] for item in summary}
            self.assertEqual(means["solver_success_rate"], 0)
            self.assertIsNone(means["probe_payoff_error"])
