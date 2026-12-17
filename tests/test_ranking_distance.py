from itertools import combinations
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.exp1 import evaluate, with_distances
from selection.exp1 import Solver, SolverFailure, wasserstein
from selection.static import distances, payoff_distance, ranking_distance, select_static


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.solver = Solver(1e-9, 30)
        self.rng = np.random.default_rng(291)

    def test_examples_and_validation(self):
        shift = [[.8, .3], [.6, .1], [.4, -.1]]
        game = [[0, .4, -.2], [-.4, 0, .6], [.2, -.6, 0]]
        for a, pay, rank in ((shift, .5, 0), (game, .8, 1.2)):
            self.assertAlmostEqual(payoff_distance(a)[0, 1], pay)
            self.assertAlmostEqual(ranking_distance(a)[0, 1], rank)
        for function in (payoff_distance, ranking_distance):
            for invalid in ([], [[]], [1], [[np.inf]], [[np.nan]], [[[0]]]):
                with self.assertRaises(ValueError):
                    function(invalid)
        with self.assertRaises(ValueError):
            select_static(game, 1, metric="unknown")

    def test_pseudometric(self):
        for m, n in ((1, 4), (5, 3), (3, 7), (4, 1)):
            a = self.rng.normal(size=(m, n))
            rank = ranking_distance(a)
            expected = np.zeros((n, n))
            for left, right in combinations(a, 2):
                expected = np.maximum(expected, abs(np.subtract.outer(left-right, left-right)))
            np.testing.assert_allclose(rank, expected, atol=1e-12)
            np.testing.assert_allclose(rank, ranking_distance(a + self.rng.normal(size=n)), atol=1e-12)
            np.testing.assert_array_equal(rank, ranking_distance(self.rng.permutation(a)))
            np.testing.assert_array_equal(rank, rank.T)
            self.assertTrue(np.all(rank >= 0))
            self.assertFalse(rank.diagonal().any())
            self.assertTrue(np.all(rank <= 2 * payoff_distance(a) + 1e-12))
            for i in range(n):
                self.assertTrue(np.all(rank <= rank[:, [i]] + rank[[i], :] + 1e-12))

    def test_support_and_transport(self):
        a = np.array([[1, 2, 1, 0, 1], [0, 1, 0, 1, 3], [1, 2, 1, 4, 0]])
        q = np.array([.05, .5, .3, .15, 0])
        for metric in ("payoff", "ranking"):
            d = distances(a, metric)
            for k in range(1, 6):
                subsets = [d[:, ids].min(axis=1) for ids in combinations(range(5), k)]
                for method in ("k-center", "k-medoids"):
                    result = select_static(a, k, q, method=method, metric=metric, weighting="cluster-mass")
                    ids = result.selected_ids
                    self.assertEqual(len(set(ids)), k)
                    self.assertAlmostEqual(sum(result.weights), 1)
                    expected = [i if i in ids else min(ids, key=lambda j: (d[i, j], j)) for i in range(5)]
                    np.testing.assert_array_equal(result.assignments, expected)
                    p = np.zeros(5)
                    p[ids] = result.weights
                    np.testing.assert_allclose(p, np.bincount(expected, weights=q, minlength=5))
                    self.assertAlmostEqual(wasserstein(d, p, q, self.solver), result.weighted_mean_distance)
                    if k == 5:
                        np.testing.assert_array_equal(p, q)
                    if method == "k-center":
                        self.assertAlmostEqual(result.radius, min(x.max() for x in subsets))
                    else:
                        self.assertAlmostEqual(result.weighted_mean_distance, min(q @ x for x in subsets))

    def test_pair_certificates(self):
        for alpha in (0., .02, .4, 1.):
            a = self.rng.uniform(-1, 1, (7, 5))
            q, other = self.rng.dirichlet(np.ones(5), size=2)
            p = (1-alpha)*q + alpha*other
            data = with_distances(dict(A=a, C=a[:3], target_weights=q))
            row, _ = evaluate(data, p, np.arange(5), "Exact", self.solver, 1e-9)
            pairs = np.array([left-right for left, right in combinations(a, 2)])
            train, target = pairs @ p, pairs @ q
            error = max(abs(train - target))
            self.assertAlmostEqual(row["max_gap_error"], error)
            self.assertLessEqual(error, row["w_rank"] + 1e-9)
            self.assertLessEqual(row["w_rank"], 2*row["w1"] + 1e-9)
            self.assertFalse(row["crm_violation"] or row["ranking_bound_violation"])
            for prefix, bound in (("", 2*row["w1"]), ("ranking_", row["w_rank"])):
                crm = abs(train) - bound
                lower = abs(target) - 2*bound
                self.assertTrue(np.all(crm + 1e-9 >= lower))
                self.assertAlmostEqual(row["mean_"+prefix+"crm"], crm.mean())
                self.assertAlmostEqual(row["mean_"+prefix+"crm_lower_bound"], lower.mean())
                certified = crm > 1e-9
                self.assertAlmostEqual(row[prefix+"certified_fraction"], certified.mean())
                self.assertTrue(np.all((train*target)[certified] > 0))

    def test_timeout_incumbent_is_diagnostic_only(self):
        result = SimpleNamespace(status=1, message="timeout", x=np.array([1., 0.]), mip_gap=.3)
        with patch("selection.exp1.milp", return_value=result), self.assertRaises(SolverFailure):
            self.solver.mip("test", np.ones(2), np.ones(2), np.zeros(2), np.ones(2),
                            SimpleNamespace(A=np.ones((1, 2)), lb=np.ones(1), ub=np.ones(1)))
        self.assertTrue(self.solver.mip_records[-1]["feasible_incumbent"])
        self.assertEqual(self.solver.mip_records[-1]["mip_gap"], .3)
