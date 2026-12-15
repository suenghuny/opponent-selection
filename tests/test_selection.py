from itertools import combinations
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from selection.exp1 import SolverFailure
from selection.static import distances, select_static


class StaticTests(unittest.TestCase):
    def test_exhaustive_and_certificates(self):
        a = np.random.default_rng(13).uniform(-1, 1, (7, 5))
        d = distances(a)
        np.testing.assert_allclose(d, np.abs(a[:, :, None] - a[:, None, :]).max(axis=0))
        np.testing.assert_array_equal(d, d.T)
        self.assertFalse(d.diagonal().any())
        for i in range(5):
            self.assertTrue(np.all(d <= d[:, [i]] + d[[i], :] + 1e-12))
        for q in (np.full(5, .2), np.array([.6, .2, 0, .05, .15])):
            for k in range(1, 6):
                costs = [d[:, f].min(axis=1) for f in combinations(range(5), k)]
                for method in ("k-center", "k-medoids"):
                    with self.subTest(q=q, k=k, method=method):
                        u = select_static(a, k, q, method=method)
                        w = select_static(a, k, q, method=method, weighting="cluster-mass")
                        ids = w.selected_ids
                        self.assertEqual(len(set(ids)), k)
                        np.testing.assert_array_equal(ids, u.selected_ids)
                        np.testing.assert_array_equal(w.assignments, u.assignments)
                        np.testing.assert_allclose(u.weights, np.full(k, 1/k))
                        np.testing.assert_allclose(w.weights, [q[w.assignments == i].sum() for i in ids])
                        self.assertAlmostEqual(w.weights.sum(), 1)
                        nearest = d[:, ids].min(axis=1)
                        np.testing.assert_allclose(d[np.arange(5), w.assignments], nearest)
                        self.assertAlmostEqual(w.radius, nearest.max())
                        self.assertAlmostEqual(w.weighted_mean_distance, q @ nearest)
                        if method == "k-center":
                            self.assertAlmostEqual(w.radius, min(x.max() for x in costs))
                        else:
                            self.assertAlmostEqual(w.weighted_mean_distance, min(q @ x for x in costs))
                        train = np.subtract.outer(a[:, ids] @ w.weights, a[:, ids] @ w.weights)
                        target = np.subtract.outer(a @ q, a @ q)
                        error = np.abs(train - target).max()
                        self.assertLessEqual(error, 2*w.weighted_mean_distance + 1e-12)
                        self.assertLessEqual(error, 2*w.radius + 1e-12)
                        certified = np.abs(train) > 2*w.radius + 1e-12
                        self.assertTrue(np.all(train[certified]*target[certified] > 0))

    def test_baselines_and_duplicates(self):
        a = [[1, -1, -1, 0], [0, -1, -1, 1]]
        strong = select_static(a, 2, method="strong", weighting="cluster-mass")
        np.testing.assert_array_equal(strong.selected_ids, [1, 2])
        np.testing.assert_array_equal(strong.assignments, [1, 1, 2, 1])
        np.testing.assert_allclose(strong.weights, [.75, .25])
        for method in ("random", "strong", "diverse", "k-center", "k-medoids"):
            first = select_static(a, 3, method=method, seed=8)
            second = select_static(a, 3, method=method, seed=8, weighting="cluster-mass")
            self.assertEqual(len(set(first.selected_ids)), 3)
            np.testing.assert_array_equal(first.selected_ids, second.selected_ids)
            np.testing.assert_array_equal(second.assignments[first.selected_ids], first.selected_ids)
        np.testing.assert_array_equal(select_static(a, 4, method="all").assignments, np.arange(4))

    def test_invalid(self):
        for a in ([], [[]], [1], [[np.nan]], [[np.inf]]):
            with self.assertRaises(ValueError):
                select_static(a, 1)
        for k in (0, 3, True, 1.5):
            with self.assertRaises(ValueError):
                select_static([[1, 2]], k)
        for kwargs in (dict(method="unknown"), dict(weighting="unknown"), dict(q=[1]),
                       dict(q=[-1, 2]), dict(q=[np.nan, 0]), dict(q=[.3, .4])):
            with self.assertRaises(ValueError):
                select_static([[1, 2]], 1, **kwargs)

    def test_solver_failure(self):
        for method in ("k-center", "k-medoids"):
            for status, gap in ((1, None), (0, .1), (2, None)):
                result = SimpleNamespace(status=status, mip_gap=gap, x=[], message="failed")
                with patch("selection.exp1.milp", return_value=result), self.assertRaises(SolverFailure):
                    select_static([[1, 2]], 1, method=method)
