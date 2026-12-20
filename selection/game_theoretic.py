"""Security strategies for finite, possibly rectangular, zero-sum probe games."""
from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog

from selection.exp1 import GreedyResult, SolverFailure


def matrix(g):
    g = np.ascontiguousarray(g, dtype=float)
    if g.ndim != 2 or not g.size or not np.isfinite(g).all():
        raise ValueError("Expected nonempty finite M by N game")
    return g


def budget(k, n):
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= n:
        raise ValueError("K must be an integer in [1,N]")


def identity(g, solver):
    key = (g.shape, solver.feasibility, solver.time_limit, "highs")
    return sha256(repr(key).encode()+g.tobytes()).hexdigest()


def _minimax(g, solver, kind):
    """Solve min max(Gw) with an unrestricted epigraph variable."""
    m, n = g.shape
    tol = solver.feasibility
    cost = np.r_[np.zeros(n), 1.]
    options = dict(threads=1, time_limit=solver.time_limit, primal_feasibility_tolerance=tol,
                   dual_feasibility_tolerance=tol)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=OptimizeWarning)
        res = solver.measure(kind, linprog, cost, A_ub=np.c_[g, -np.ones(m)], b_ub=np.zeros(m),
                             A_eq=[np.r_[np.ones(n), 0.]], b_eq=[1.],
                             bounds=[(0, None)]*n+[(None, None)], method="highs", options=options)
    if res.status != 0:
        raise SolverFailure(kind, int(res.status), res.message)
    z = res.x
    if (np.shape(z) != (n+1,) or not np.isfinite(z).all() or res.fun is None or not np.isfinite(res.fun)
            or z[:-1].min() < -tol or abs(z[:-1].sum()-1) > tol):
        raise SolverFailure(kind, "residual", "invalid primal solution")
    weights = np.maximum(z[:-1], 0.)
    weights /= weights.sum()
    value = float(np.einsum("ij,j->i", g, weights).max())
    residual = max(abs(value-res.fun), abs(value-z[-1]), abs(res.fun-z[-1]),
                   abs(weights.sum()-1), abs(z[:-1].sum()-1), -z[:-1].min(),
                   np.einsum("ij,j->i", g, z[:-1]).max()-z[-1])
    if not np.isfinite(value) or residual > tol:
        raise SolverFailure(kind, "residual", "inconsistent minimax objective")
    return weights, value, dict(objective=float(res.fun), residual=float(residual), status=0)


@dataclass(frozen=True)
class Nash:
    x: np.ndarray
    q: np.ndarray
    lower: float
    upper: float
    key: str
    diagnostics: dict


def nash(game, solver, cache=None):
    g = matrix(game)
    key = identity(g, solver)
    if cache is not None and key in cache:
        return cache[key]
    start = perf_counter()
    x, negative, row = _minimax(-g.T, solver, "nash_row")
    row["objective"] *= -1
    q, upper, col = _minimax(g, solver, "nash_column")
    gap = upper+negative
    if abs(gap) > solver.feasibility:
        raise SolverFailure("Nash", "duality", f"Invalid duality gap {gap}")
    x.flags.writeable = q.flags.writeable = False
    result = Nash(x, q, -negative, upper, key, dict(row=row, column=col, gap=gap,
                                                   seconds=perf_counter()-start))
    if cache is not None:
        cache[key] = result
    return result


def nash_top_k(weights, k, tol=1e-9):
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or not w.size or not np.isfinite(w).all() or w.min() < 0 or abs(w.sum()-1) > tol:
        raise ValueError("Invalid Nash simplex")
    budget(k, len(w))
    ids = np.argsort(-w, kind="stable")[:k]
    mass = float(w[ids].sum())
    if not mass > 0:
        raise ValueError("Zero retained mass")
    q = np.zeros_like(w)
    q[ids] = w[ids]/mass if k < len(w) else w[ids]
    return ids, q, mass


def pe_fixed_support(game, support, solver):
    g, ids = matrix(game), np.asarray(support)
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu" or ids.min() < 0
            or ids.max() >= g.shape[1] or len(set(ids)) != len(ids)):
        raise ValueError("Bad PE support")
    q = np.zeros(g.shape[1])
    if len(ids) == 1:
        q[ids] = 1.
        return q, float(g[:, ids[0]].max())
    w, value, _ = _minimax(g[:, ids], solver, "pe_lp")
    q[ids] = w
    if abs(np.einsum("ij,j->i", g, q).max()-value) > solver.feasibility:
        raise SolverFailure("PE-Greedy", "residual", "Support reconstruction failed")
    return q, value


def pe_greedy(game, k, solver, equilibrium=None):
    g = matrix(game)
    n = g.shape[1]
    budget(k, n)
    ne = equilibrium or nash(g, solver)
    if ne.key != identity(g, solver):
        raise ValueError("Mismatched Nash game or solver")
    start = perf_counter()
    initial, seconds = solver.timings.get("pe_lp", (0, 0.))
    ids, history, steps = [], [], []
    completed = 0
    tol = solver.feasibility

    def info():
        count, elapsed = solver.timings.get("pe_lp", (0, 0.))
        return dict(completed_iterations=len(ids), completed_candidates=completed, steps=steps,
                    lp_calls=count-initial, lp_seconds=elapsed-seconds, selection_seconds=perf_counter()-start,
                    feasible_incumbent=bool(ids), nash_key=ne.key)

    for _ in range(k):
        choices = []
        for j in range(n):
            if j in ids:
                continue
            try:
                w, v = pe_fixed_support(g, ids+[j], solver)
                gap = (v-ne.lower)/2
                if (gap < -tol or (history and gap > history[-1]+tol)
                        or (len(ids)+1 == n and abs(gap) > tol)):
                    raise SolverFailure("PE-Greedy", "residual", "Inconsistent PE value")
            except SolverFailure as error:
                error.diagnostics = dict(info(), failed_candidate=j, selected_ids=ids,
                                         weights=steps[-1]["weights"] if steps else None,
                                         objective_history=history, lp_status=error.status)
                raise
            choices.append((j, w, v, gap))
            completed += 1
        best = min(c[2] for c in choices)
        j, q, v, gap = next(c for c in choices if c[2] <= best+tol)
        ids.append(j)
        history.append(gap)
        steps.append(dict(selected_ids=ids.copy(), weights=q.tolist(), security=v, pe=gap))
    return GreedyResult(np.array(ids), q, gap, history, dict(info(), lp_status=0))
