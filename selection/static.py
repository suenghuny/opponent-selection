"""Static opponent selection with zero-based column IDs."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import LinearConstraint
from scipy.sparse import eye, hstack, kron, vstack
from scipy.spatial.distance import cdist

from selection.exp1 import Solver, SolverFailure, assign, diverse


@dataclass(frozen=True)
class Selection:
    selected_ids: np.ndarray
    assignments: np.ndarray
    weights: np.ndarray
    radius: float
    weighted_mean_distance: float


def _payoff(payoff):
    a = np.asarray(payoff, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("expected a nonempty finite payoff matrix")
    return a


def payoff_distance(payoff):
    matrix = _payoff(payoff)
    return cdist(matrix.T, matrix.T, metric="chebyshev")


def ranking_distance(payoff):
    """Range of column differences, using O(N²) workspace for M probe rows."""
    a = _payoff(payoff)
    high = np.subtract.outer(a[0], a[0])
    for row in a[1:]:
        np.maximum(high, np.subtract.outer(row, row), out=high)
    # min_i delta_i(j,k) = -max_i delta_i(k,j)
    return high + high.T


def distances(matrix, metric="payoff"):
    if metric == "payoff":
        return payoff_distance(matrix)
    if metric == "ranking":
        return ranking_distance(matrix)
    raise ValueError("metric must be payoff or ranking")


def kcenter(distance, k, solver):
    """Binary search over coverage thresholds. Only proven infeasibility raises low."""
    n = len(distance)
    radii = np.unique(distance)
    low, high = 0, len(radii) - 1
    best = None
    while low <= high:
        mid = (low + high) // 2
        constraints = LinearConstraint(np.vstack((np.ones(n), distance <= radii[mid])),
                                       np.r_[k, np.ones(n)], np.r_[k, np.full(n, np.inf)])
        result = solver.mip("K-center", np.zeros(n), np.ones(n), np.zeros(n),
                            np.ones(n), constraints)
        if result.status == 2:
            low = mid + 1
        else:
            best = np.flatnonzero(result.x > 0.5)
            high = mid - 1
    if best is None:
        raise SolverFailure("K-center", "infeasible", "no feasible radius")
    return best


def kmedoids(distance, k, q, solver):
    """Variables are center indicators z followed by row-major assignments x."""
    n = len(q)
    # Each row sums to one and x[i,j] <= z[j].
    cardinality = np.r_[np.ones(n), np.zeros(n*n)]
    rows = hstack((np.zeros((n, n)), kron(eye(n), np.ones((1, n)))))
    links = hstack((-kron(np.ones((n, 1)), eye(n)), eye(n*n)))
    equality = np.r_[k, np.ones(n)]
    constraints = LinearConstraint(vstack((cardinality[None, :], rows, links), format="csr"),
                                   np.r_[equality, np.full(n*n, -np.inf)],
                                   np.r_[equality, np.zeros(n*n)])
    costs = np.r_[np.zeros(n), (q[:, None] * distance).ravel()]
    if costs.max():
        costs /= costs.max()
    result = solver.mip("K-medoids", costs, np.ones_like(costs), np.zeros_like(costs),
                        np.ones_like(costs), constraints)
    if result.status:
        raise SolverFailure("K-medoids", result.status, result.message)
    return np.flatnonzero(result.x[:n] > 0.5)


def select_static(A, k, q=None, *, method="k-center", weighting="uniform", seed=None, metric="payoff"):
    """Return weights aligned with selected_ids and assignments in original IDs.

    Optimal center sets may vary across solver versions. For a fixed set, ties
    go to the smallest ID except that selected centers always represent themselves.
    """
    a = _payoff(A)
    n = a.shape[1]
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= n:
        raise ValueError("k must be an integer between 1 and the number of columns")
    q = np.full(n, 1 / n) if q is None else np.asarray(q, dtype=float)
    if (q.shape != (n,) or not np.isfinite(q).all() or np.any(q < 0)
            or not np.isclose(q.sum(), 1, atol=1e-12, rtol=0)):
        raise ValueError("q must be a probability vector over columns")
    if weighting not in ("uniform", "cluster-mass"):
        raise ValueError("unknown weighting")
    distance = distances(a, metric)
    solver = Solver(feasibility=1e-9, time_limit=np.inf)
    if method == "random":
        centers = np.sort(np.random.default_rng(seed).choice(n, k, replace=False))
    elif method == "strong":
        centers = np.sort(np.argsort(a.mean(axis=0), kind="stable")[:k])
    elif method == "k-center":
        centers = kcenter(distance, k, solver)
    elif method == "k-medoids":
        centers = kmedoids(distance, k, q, solver)
    elif method == "diverse":
        centers = diverse(distance, k)
    elif method == "all" and k == n:
        centers = np.arange(n)
    else:
        raise ValueError("unknown method or all requested with k != N")
    assignments = assign(distance, centers)
    nearest = distance[np.arange(n), assignments]
    weights = (np.full(k, 1 / k) if weighting == "uniform" else
               np.bincount(assignments, weights=q, minlength=n)[centers])
    return Selection(centers, assignments, weights, float(nearest.max()), float(q @ nearest))
