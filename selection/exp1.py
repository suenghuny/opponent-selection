"""Exact finite selection, transport, and action feasibility for Experiment 1."""

from dataclasses import dataclass, field
from time import perf_counter
import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, OptimizeWarning, linprog, milp
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack


class SolverFailure(RuntimeError):
    def __init__(self, operation, status, message, diagnostics=None):
        super().__init__(f"{operation}: {message}")
        self.status = status
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class Solver:
    feasibility: float
    time_limit: float
    timings: dict = field(default_factory=dict, compare=False)

    mip_records: list = field(default_factory=list, compare=False)

    def measure(self, kind, function, *args, **kwargs):
        calls, seconds = self.timings.get(kind, (0, 0.0))
        started = perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            self.timings[kind] = (calls + 1, seconds + perf_counter() - started)

    def mip(self, operation, objective, integer, lower, upper, constraints, *, allow_roundoff=False):
        options = dict(time_limit=self.time_limit, mip_rel_gap=0.0, mip_abs_gap=0.0,
                       mip_feasibility_tolerance=self.feasibility, threads=1)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Unrecognized options detected.*",
                                    category=RuntimeWarning)
            result = self.measure("milp", milp, objective, integrality=integer, bounds=Bounds(lower, upper),
                          constraints=constraints, options=options)
        gap = getattr(result, "mip_gap", None)
        x = getattr(result, "x", None)
        feasible = False
        if x is not None and np.shape(x) == objective.shape and np.isfinite(x).all():
            lhs = (np.einsum("ij,j->i", constraints.A, x) if isinstance(constraints.A, np.ndarray)
                   else constraints.A @ x)
            residual = max(np.max(lower - x), np.max(x - upper),
                           np.max(constraints.lb - lhs), np.max(lhs - constraints.ub),
                           np.max(np.abs(x[integer != 0] - np.rint(x[integer != 0])), initial=0))
            feasible = bool(np.isfinite(lhs).all() and residual <= self.feasibility)
        record = dict(operation=operation, status=int(result.status), feasible_incumbent=feasible,
                      mip_gap=float(gap) if gap is not None and np.isfinite(gap) else None,
                      incumbent_objective=float(objective @ x) if feasible else None)
        self.mip_records.append(record)
        if result.status not in (0, 2) or (result.status == 0 and x is None):
            raise SolverFailure(operation, int(result.status), result.message, record)
        if result.status == 0:
            if not feasible:
                raise SolverFailure(operation, "residual", "invalid MILP solution", record)
            if gap is not None and gap != 0:
                if not (allow_roundoff and 0 < gap <= 8 * np.finfo(float).eps
                        and abs(result.fun - getattr(result, "mip_dual_bound", np.inf)) <= self.feasibility):
                    raise SolverFailure(operation, "nonzero_gap", f"MIP gap {gap:g}", record)
        return result


def diverse(distance, k):
    """Seed with the farthest pair and greedily maximize added pairwise distance."""
    n = len(distance)
    if k in (1, n):
        return np.arange(k)
    left, right = np.triu_indices(n, 1)
    farthest = np.argmax(distance[left, right])
    selected = [left[farthest], right[farthest]]
    gain = distance[:, selected].sum(axis=1)
    gain[selected] = -np.inf
    while len(selected) < k:
        center = int(np.argmax(gain))
        selected.append(center)
        gain += distance[:, center]
        gain[center] = -np.inf
    return np.sort(selected)


def assign(distance, centers):
    nearest = centers[np.argmin(distance[:, centers], axis=1)]
    nearest[centers] = centers
    return nearest


def exact_distribution(c, target, k, solver, tol):
    m, n = c.shape
    zeros = csr_matrix((m, n))
    identity = csr_matrix(np.eye(n))
    integrality = np.r_[np.zeros(n), np.ones(n)]
    objective = np.zeros(2 * n)
    diagnostics = []
    for action in map(int, np.argsort(-target, kind="stable")):
        matrix = vstack((hstack((c[action] - c, zeros)),
                         hstack((identity, -identity)),
                         csr_matrix(np.r_[np.ones(n), np.zeros(n)][None, :]),
                         csr_matrix(np.r_[np.zeros(n), np.ones(n)][None, :])), format="csr")
        constraints = LinearConstraint(matrix, np.r_[np.zeros(m), np.full(n, -np.inf), 1, -np.inf],
                                       np.r_[np.full(m, np.inf), np.zeros(n), 1, k])
        try:
            result = solver.mip(f"Exact action {action}", objective, integrality, objective,
                                np.ones(2 * n), constraints)
            diagnostics.append(dict(action=action, status=int(result.status), message=result.message,
                                    mip_gap=getattr(result, "mip_gap", None)))
            if result.status == 2:
                continue
            q = np.where(result.x[n:] > 0.5, np.maximum(result.x[:n], 0), 0)
            mass = q.sum()
            if not np.isfinite(mass) or mass <= 0 or abs(mass - 1) > solver.feasibility:
                raise SolverFailure("Exact", "residual", "invalid probability mass")
            q /= mass
            scores = np.einsum("ij,j->i", c, q)
            residual = float(scores.max() - scores[action])
            diagnostics[-1].update(best_response_residual=residual, probability_residual=float(
                abs(result.x[:n].sum() - 1)), support_size=int(np.count_nonzero(q)))
            if (not np.isfinite(q).all() or np.count_nonzero(q) > k or residual > tol):
                raise SolverFailure("Exact", "residual", f"best response residual {residual:g}")
            return action, q, diagnostics
        except SolverFailure as error:
            raise SolverFailure("Exact", error.status, str(error),
                                {"actions": diagnostics, "failed_action": action,
                                 "solver": error.diagnostics}) from error
    raise SolverFailure("Exact", "infeasible", "every action was ruled out", diagnostics)


def wasserstein(distance, q, target, solver):
    support = np.flatnonzero(q > 0)
    cost = distance[:, support]
    n, k = cost.shape
    if np.array_equal(q, target):
        return 0.0
    if k == 1:
        return float(np.dot(target, cost[:, 0]))
    source = np.repeat(np.arange(n), k)
    destination = n + np.tile(np.arange(k), n)
    columns = np.arange(n * k)
    constraints = coo_matrix((np.ones(2 * n * k), (np.r_[source, destination],
                             np.tile(columns, 2))), shape=(n + k, n * k)).tocsr()
    rhs = np.r_[target, q[support]]
    options = dict(time_limit=solver.time_limit, primal_feasibility_tolerance=solver.feasibility,
                   dual_feasibility_tolerance=solver.feasibility, threads=1)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=OptimizeWarning)
        result = solver.measure("transport_lp", linprog, cost.ravel(), A_eq=constraints, b_eq=rhs, method="highs", options=options)
    if result.status != 0:
        raise SolverFailure("Wasserstein", int(result.status), result.message)
    if (not np.isfinite(result.x).all() or not np.isfinite(result.fun)
            or np.max(np.abs(constraints @ result.x - rhs)) > solver.feasibility
            or result.x.min() < -solver.feasibility):
        raise SolverFailure("Wasserstein", "residual", "infeasible transport plan")
    return float(max(0, result.fun))


@dataclass(frozen=True)
class ProblemBasedResult:
    support: np.ndarray
    probabilities: np.ndarray
    objective: float
    status: int
    mip_gap: float | None
    seconds: float


def problem_based(matrix, target, k, solver):
    """Minimize infinity-norm payoff error. Only weights above feasibility count."""
    started = perf_counter()
    b = np.asarray(matrix, dtype=float)
    target = np.asarray(target, dtype=float)
    if b.ndim != 2 or not b.size or not np.isfinite(b).all():
        raise ValueError("Expected a nonempty finite payoff matrix")
    m, n = b.shape
    tol = solver.feasibility
    if (target.shape != (n,) or not np.isfinite(target).all() or np.any(target < 0)
            or abs(target.sum() - 1) > tol):
        raise ValueError("Expected a probability vector over opponents")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= n:
        raise ValueError("Expected integer K in [1, N]")

    # Columns are probabilities p, binary indicators z, and epigraph variable t.
    rhs = b @ target
    rows = np.block([
        [b, np.zeros((m, n)), -np.ones((m, 1))],
        [-b, np.zeros((m, n)), -np.ones((m, 1))],
        [np.eye(n), -np.eye(n), np.zeros((n, 1))],
        [np.ones((1, n)), np.zeros((1, n + 1))],
        [np.zeros((1, n)), np.ones((1, n)), np.zeros((1, 1))],
    ])
    constraints = LinearConstraint(rows, np.r_[np.full(2*m+n, -np.inf), 1, -np.inf],
                                   np.r_[rhs, -rhs, np.zeros(n), 1, k])
    cost = np.r_[np.zeros(2*n), 1.]
    result = solver.mip("Problem-based", cost, np.r_[np.zeros(n), np.ones(n), 0],
                        np.zeros_like(cost), np.r_[np.ones(2*n), np.inf], constraints, allow_roundoff=True)
    gap = getattr(result, "mip_gap", None)
    if result.status != 0:
        raise SolverFailure("Problem-based", result.status, result.message)
    p = np.where(result.x[:n] > tol, result.x[:n], 0.)
    support = np.flatnonzero(p)
    if (not 1 <= support.size <= k or abs(p.sum() - 1) > tol
            or np.any(result.x[n:2*n][support] < 0.5)):
        raise SolverFailure("Problem-based", "residual", "invalid support or probability mass")
    p /= p.sum()
    error = float(np.max(np.abs(b @ (p - target))))
    if (not np.isfinite(error) or not np.isfinite(result.fun)
            or abs(error - result.fun) > tol or abs(error - result.x[-1]) > tol):
        raise SolverFailure("Problem-based", "residual", "cleaned payoff error disagrees with optimum")
    return ProblemBasedResult(support, p, error, int(result.status),
                              float(gap) if gap is not None else None, perf_counter() - started)


PGDM = "PGDM-Greedy"
PB_GREEDY = "Problem-based-Greedy"
GREEDY_PREFIX = {PGDM: "pgdm", PB_GREEDY: "pb_greedy"}
GREEDY_OBJECTIVE = {PGDM: "max_gap_error", PB_GREEDY: "pb_greedy_objective"}


def _payoff_vector(a, weights):
    # Accelerate GEMV can set false floating-point flags even for 40x40 ones.
    # Keep the contraction off BLAS, including when checking a solver incumbent.
    values = np.einsum("ij,j->i", a, weights, optimize=False)
    if not np.isfinite(values).all():
        raise SolverFailure("payoff", "residual", "nonfinite expected payoffs")
    return values


def pgdm_fixed_support(a, b_ref, support, solver):
    return _fixed_support(a, b_ref, support, solver, PGDM)


def problem_based_fixed_support(a, b_ref, support, solver):
    return _fixed_support(a, b_ref, support, solver, PB_GREEDY)


def _fixed_support(a, b_ref, support, solver, method):
    """Optimize weights on ordered opponent IDs using precomputed b_ref = A @ q."""
    a = np.asarray(a, dtype=float)
    b_ref = np.asarray(b_ref, dtype=float)
    if (a.ndim != 2 or not a.size or b_ref.shape != (len(a),)
            or not np.isfinite(a).all() or not np.isfinite(b_ref).all()):
        raise ValueError("Expected finite payoff matrix and one reference payoff per row")
    ids = np.asarray(support)
    m, n = a.shape
    if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu"
            or np.any(ids < 0) or np.any(ids >= n) or len(set(ids)) != ids.size):
        raise ValueError("Expected distinct opponent IDs in range")
    p = np.zeros(n)
    gap = method == PGDM

    def discrepancy(residual):
        return float(np.ptp(residual) if gap else np.max(np.abs(residual)))

    if ids.size == 1:
        p[ids] = 1
        return p, discrepancy(a[:, ids[0]] - b_ref)

    t = ids.size
    columns = a[:, ids]
    if gap:
        # Upper and lower residual extrema can both be negative or both positive.
        inequalities = np.block([[columns, -np.ones((m, 1)), np.zeros((m, 1))],
                                 [-columns, np.zeros((m, 1)), np.ones((m, 1))]])
        cost = np.r_[np.zeros(t), 1, -1]
        bounds = [(0, None)] * t + [(None, None)] * 2
    else:
        # A single nonnegative epigraph variable bounds both signs of every residual.
        inequalities = np.column_stack((np.vstack((columns, -columns)), -np.ones(2*m)))
        cost = np.r_[np.zeros(t), 1.]
        bounds = [(0, None)] * (t + 1)
    tol = solver.feasibility
    options = dict(time_limit=solver.time_limit, threads=1,
                   primal_feasibility_tolerance=tol, dual_feasibility_tolerance=tol)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Unrecognized options detected.*", category=OptimizeWarning)
        result = solver.measure(GREEDY_PREFIX[method] + "_lp", linprog, cost,
                                A_ub=inequalities, b_ub=np.r_[b_ref, -b_ref],
                                A_eq=[np.r_[np.ones(t), np.zeros(len(cost) - t)]], b_eq=[1],
                                bounds=bounds,
                                method="highs", options=options)
    if result.status != 0:
        raise SolverFailure(method, int(result.status), result.message)
    x = result.x
    if (x is None or np.shape(x) != cost.shape or not np.isfinite(x).all()
            or x[:t].min() < -tol or abs(x[:t].sum() - 1) > tol):
        raise SolverFailure(method, "residual", "invalid LP weights")
    p[ids] = np.maximum(x[:t], 0)
    p /= p.sum()
    residual = _payoff_vector(a, p) - b_ref
    objective = discrepancy(residual)
    if (not np.isfinite(objective) or not np.isfinite(result.fun)
            or abs(objective - result.fun) > tol or abs(cost @ x - objective) > tol
            or (gap and (residual.max() > x[-2] + tol or residual.min() < x[-1] - tol))
            or (not gap and x[-1] < -tol)):
        raise SolverFailure(method, "residual", "inconsistent LP extrema or objective")
    return p, objective


@dataclass(frozen=True)
class GreedyResult:
    support: np.ndarray
    probabilities: np.ndarray
    objective: float
    history: list
    metadata: dict


PGDMResult = GreedyResult  # Preserve the original public type name.


def pgdm_greedy(matrix, target, k, solver):
    return _greedy(matrix, target, k, solver, PGDM, pgdm_fixed_support)


def problem_based_greedy(matrix, target, k, solver):
    return _greedy(matrix, target, k, solver, PB_GREEDY, problem_based_fixed_support)


def _greedy(matrix, target, k, solver, method, fixed_support):
    """Choose support greedily. On failure expose the last complete iterate in diagnostics."""
    started = perf_counter()
    a, q = np.asarray(matrix, dtype=float), np.asarray(target, dtype=float)
    if a.ndim != 2 or not a.size or not np.isfinite(a).all():
        raise ValueError("Expected a nonempty finite payoff matrix")
    n = a.shape[1]
    tol = solver.feasibility
    if q.shape != (n,) or not np.isfinite(q).all() or q.min() < 0 or abs(q.sum() - 1) > tol:
        raise ValueError("Expected a probability vector over opponents")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or not 1 <= k <= n:
        raise ValueError("Expected integer K in [1, N]")
    support, history = [], []
    completed = 0
    prefix = GREEDY_PREFIX[method]
    kind = prefix + "_lp"
    initial_calls, initial_time = solver.timings.get(kind, (0, 0.))

    def metadata(status):
        calls, seconds = solver.timings.get(kind, (0, 0.))
        return {"completed_iterations": len(history), "completed_candidates": completed,
                kind + "_calls": calls - initial_calls, kind + "_seconds": seconds - initial_time,
                kind + "_status": status, prefix + "_shortcut": bool(k == n),
                "selection_seconds": perf_counter() - started}

    if k == n:
        return GreedyResult(np.arange(n), q.copy(), 0., [], metadata("shortcut"))
    b_ref = _payoff_vector(a, q)
    for _ in range(k):
        candidates = []
        for j in range(n):
            if j in support:
                continue
            try:
                weights, value = fixed_support(a, b_ref, support + [j], solver)
                if history and value > history[-1] + tol:
                    raise SolverFailure(method, "residual", "fixed-support optimum increased")
            except SolverFailure as error:
                # No LP can fail before all singletons have been evaluated.
                diagnostics = dict(metadata(error.status), failed_candidate=j, failure_stage="selection",
                                   selected_ids=support, weights=p.tolist(), objective_history=history,
                                   feasible_incumbent=True)
                diagnostics[GREEDY_OBJECTIVE[method]] = history[-1]
                error.diagnostics = diagnostics
                raise
            candidates.append((j, weights, value))
            completed += 1
        minimum = min(item[2] for item in candidates)
        chosen, p, objective = next(item for item in candidates if item[2] <= minimum + tol)
        support.append(chosen)
        history.append(objective)
    return GreedyResult(np.asarray(support), p, objective, history, metadata(0 if k > 1 else "singleton"))
