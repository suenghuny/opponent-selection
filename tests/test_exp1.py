import itertools
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize import linprog

from evaluation.exp1_report import aggregate, statistics
from experiments.exp1 import METHODS, evaluate, generate_instance, load_or_run, trial, validate_instance, validate_probabilities
from selection.exp1 import Solver, SolverFailure, assign, diverse, exact_distribution, wasserstein
from selection.static import kcenter


CONFIG = json.loads((Path(__file__).resolve().parents[1] / "configs" / "exp1-smoke.json").read_text())
TOL = CONFIG["payoff_tolerance"]
SOLVER = Solver(CONFIG["solver_feasibility_tolerance"], CONFIG["solver_time_limit_seconds"])


def brute_best_action(c, target, k):
    feasible = []
    for action in range(len(c)):
        for support in itertools.combinations(range(c.shape[1]), k):
            sub = c[:, support]
            answer = linprog(np.zeros(k), A_ub=sub - sub[action], b_ub=np.zeros(len(c)),
                             A_eq=np.ones((1, k)), b_eq=[1], bounds=(0, 1),
                             options={"primal_feasibility_tolerance": TOL}, method="highs")
            if answer.status == 0:
                feasible.append(action)
                break
            if answer.status != 2:
                raise AssertionError(answer.message)
    return max(feasible, key=lambda action: (target[action], -action))


class ExperimentTests(unittest.TestCase):
    def test_generated_game_families(self):
        for family in ("random", "low-rank", "cyclic"):
            data = generate_instance(family, 4, 11, CONFIG)
            np.testing.assert_array_equal(data["B"], -data["B"].T)
            np.testing.assert_allclose(data["A"], -data["A"].T, atol=TOL)
            np.testing.assert_allclose(data["P"].sum(axis=0), 1)
            self.assertTrue(np.all(data["P"] >= 0))
            self.assertTrue(np.all(np.abs(data["B"]) <= 1))
            np.testing.assert_allclose(data["A"], data["P"].T @ data["B"] @ data["P"], atol=TOL)
            np.testing.assert_allclose(data["distances"], data["distances"].T)
            for pivot in range(8):
                self.assertTrue(np.all(data["distances"] <=
                                       data["distances"][:, [pivot]] +
                                       data["distances"][[pivot], :] + TOL))

    def test_smoke_exact_optimizers_and_bounds(self):
        for seed in CONFIG["instance_seeds"]:
            data = generate_instance("random", 4, seed, CONFIG)
            n = CONFIG["population_size"]
            d, c, target = data["distances"], data["C"], data["target_weights"]
            all_metrics, all_detail = trial(data, "All", None, None, CONFIG, SOLVER, None)
            self.assertLessEqual(all_metrics["target_regret"], TOL)
            for k in CONFIG["k_values"]:
                subsets = list(itertools.combinations(range(n), k))
                best_radius = min(d[:, subset].min(axis=1).max() for subset in subsets)
                selected = kcenter(d, k, SOLVER)
                self.assertEqual(d[:, selected].min(axis=1).max(), best_radius)
                max_diversity = max(sum(d[i, j] for i, j in itertools.combinations(subset, 2))
                                    for subset in subsets)
                chosen = diverse(d, k)
                self.assertEqual(len(set(chosen)), k)
                self.assertLessEqual(sum(d[i, j] for i, j in itertools.combinations(chosen, 2)),
                                     max_diversity + TOL)
                exact, q, diagnostics = exact_distribution(c, c @ target, k, SOLVER, TOL)
                self.assertEqual(exact, brute_best_action(c, c @ target, k))
                self.assertLessEqual(np.count_nonzero(q), k)
                self.assertLessEqual(float((c @ q).max() - (c @ q)[exact]), TOL)
                self.assertEqual(diagnostics[-1]["action"], exact)
                self.assertEqual(diagnostics[-1]["status"], 0)
                self.assertTrue(all(item["status"] == 2 for item in diagnostics[:-1]))
                priority = np.argsort(-(c @ target), kind="stable")
                self.assertEqual([item["action"] for item in diagnostics], priority[:len(diagnostics)].tolist())
                exact_regret = float((c @ target).max() - (c @ target)[exact])
                shared, uniform_weights = None, None
                for method in METHODS[:-1]:
                    metrics, detail = trial(data, method, k, seed, CONFIG, SOLVER, shared)
                    q = np.asarray(detail["weights"])
                    self.assertAlmostEqual(metrics["probe_payoff_error"], max(abs(data["A"] @ (q - target))))
                    self.assertAlmostEqual(metrics["full_payoff_error"], max(abs(c @ (q - target))))
                    self.assertAlmostEqual(q.sum(), 1.0)
                    self.assertTrue((q >= 0).all())
                    self.assertGreaterEqual(metrics["target_regret"], -TOL)
                    self.assertLessEqual(exact_regret, metrics["target_regret"] + TOL)
                    self.assertFalse(metrics["gap_bound_violation"])
                    self.assertFalse(metrics["simplex_bound_violation"])
                    if method in ("Uniform", "K-medoids-uniform"):
                        shared = dict(row=dict(metrics, solver_status="ok"), distribution=detail)
                        uniform_weights = q
                    if method in ("Proposed", "K-medoids-cluster-mass"):
                        centers = np.asarray(detail["selected_ids"])
                        assignments = np.asarray(detail["assignments"])
                        np.testing.assert_array_equal(assignments[centers], centers)
                        np.testing.assert_allclose(d[np.arange(n), assignments], d[:, centers].min(axis=1))
                        self.assertAlmostEqual(metrics["w1"], wasserstein(d, q, target, SOLVER))
                        self.assertFalse(metrics["radius_bound_violation"])
                        if k in (1, n):
                            np.testing.assert_array_equal(q, uniform_weights)
                    if method in ("Uniform", "Proposed") and k == n:
                        np.testing.assert_array_equal(q, all_detail["weights"])

    def test_ties_and_optimistic_benchmark(self):
        c = np.array([[0, 0.5], [0, 1], [0, -1]])
        q = np.array([1., 0.])
        target = np.full(2, 0.5)
        from experiments.exp1 import distances

        a = np.zeros((2, 2))
        data = dict(A=a, C=c, distances=distances(a), action_distances=distances(c), target_weights=target)
        metrics, detail = evaluate(data, q, np.array([0]), "Uniform", SOLVER, TOL)
        self.assertEqual(detail["tie_set"], [0, 1, 2])
        self.assertEqual(detail["ordinary_action"], 0)
        self.assertEqual(metrics["worst_br_target_payoff"], -0.5)
        self.assertEqual(metrics["target_ties"], 1)
        self.assertIsNone(metrics["kendall_tau_b"])
        self.assertIsNone(metrics["rank_agreement"])
        self.assertEqual(exact_distribution(c[:, :1], np.array([0.25, 0.5, -0.5]), 1, SOLVER, TOL)[0], 1)
        centers = kcenter(np.zeros((4, 4)), 2, SOLVER)
        self.assertEqual(len(set(centers)), 2)
        expected = [i if i in centers else min(centers) for i in range(4)]
        np.testing.assert_array_equal(assign(np.zeros((4, 4)), centers), expected)

    def test_timeout_records_failure_and_resumes_without_inventing_metrics(self):
        data = generate_instance("random", 4, 11, CONFIG)
        timeout = SimpleNamespace(status=1, message="Time limit reached", x=None, mip_gap=float("inf"))
        with TemporaryDirectory() as directory, patch("selection.exp1.milp", return_value=timeout) as milp:
            identity = dict(instance_id="test", method="Exact", K=3, selection_seed=None)
            path = Path(directory) / "checkpoint.json"
            entry = load_or_run(path, identity, data, CONFIG, SOLVER, 0.0, None)
            self.assertEqual(entry["row"]["solver_status"], "1")
            self.assertNotIn("target_regret", entry["row"])
            target = np.einsum("ij,j->i", data["C"], data["target_weights"])
            self.assertEqual(entry["distribution"]["feasibility_solves"]["failed_action"], target.argmax())
            self.assertEqual(entry["row"]["milp_calls"], 1)
            before = milp.call_count
            self.assertEqual(load_or_run(path, identity, data, CONFIG, SOLVER, 0.0, None), entry)
            self.assertEqual(milp.call_count, before)

    def test_milp_unknown_and_invalid_probabilities(self):
        data = generate_instance("random", 4, 11, CONFIG)
        with patch("selection.exp1.milp", return_value=SimpleNamespace(status=4, message="unknown")):
            with self.assertRaises(SolverFailure):
                kcenter(data["distances"], 3, SOLVER)
        for invalid in ([np.nan, 1], [np.inf, 0], [-0.1, 1.1], [0.4, 0.4]):
            with self.assertRaises(ValueError):
                validate_probabilities(np.array(invalid), TOL)
        data["A"][0, 1] = np.inf
        with self.assertRaises(ValueError):
            validate_instance(data, CONFIG)

    def test_statistics_average_replicates_before_pairing(self):
        def row(instance, method, regret):
            return dict(instance_id=instance, family="random", m="4", N="8", K="3",
                        method=method, solver_status="ok", target_regret=str(regret))

        groups = aggregate([row("a", "Random", 0), row("a", "Random", 2), row("b", "Random", 3),
                            row("a", "Proposed", 0), row("b", "Proposed", 1)])
        summary, paired = statistics(groups, CONFIG)
        result = next(item for item in summary if item["method"] == "Random"
                      and item["metric"] == "target_regret")
        self.assertEqual(result["mean"], 2)
        self.assertEqual(result["n_instances"], 2)
        difference = next(item for item in paired if item["method"] == "Random"
                          and item["metric"] == "target_regret")
        self.assertEqual(difference["mean"], 1.5)
