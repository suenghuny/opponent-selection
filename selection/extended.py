"""Fixed-population v2 selectors. All features come from training only."""
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist

from selection.exp1 import PGDM, SolverFailure, pgdm_fixed_support

ED, DIV, UNIFORM, RANDOM_LP = EXTENDED = (
    "Energy-Distance-Greedy", "BR-Diversity-Greedy", "PGDM-Uniform", "Random-PGDM")
PARENTS = {UNIFORM: PGDM, RANDOM_LP: "Random"}


def mv(matrix, vector):
    # Avoid spurious Accelerate matmul flags on macOS.
    return np.einsum("ij,j->i", matrix, vector)


def geometry(g, anchor=0):
    d = cdist(g.T, g.T)
    if not (np.isfinite(d).all() and np.array_equal(d, d.T) and not d.diagonal().any()):
        raise SolverFailure(ED, "invalid_distance", "Invalid Euclidean distances")
    c = d[:, anchor, None] + d[anchor] - d
    if np.linalg.eigvalsh(c)[0] < -1e-10 * max(1., np.linalg.norm(c)):
        raise SolverFailure(ED, "indefinite", "Anchor matrix is not PSD")
    return d, c


def energy(d, p, q):
    value = float(-.5 * np.dot(p-q, mv(d,p-q)))
    if not np.isfinite(value) or value < -1e-9 * max(1., d.max()):
        raise SolverFailure(ED, "invalid_energy", str(value))
    return value


def simplex(d, c, p, ids, solver):
    start = perf_counter()
    h = c[np.ix_(ids, ids)]
    b = mv(c[ids],p)
    n = len(ids)
    x = np.full(n, 1/n)
    def fun(z):
        return np.dot(z, .5*mv(h,z)-b)

    def grad(z):
        return mv(h,z)-b

    if n > 1:
        res = solver.measure("ed_qp", minimize, fun, x, jac=grad, method="SLSQP",
                             bounds=[(0, None)]*n, constraints=dict(type="eq",
                             fun=lambda z: z.sum()-1, jac=lambda z: np.ones(n)),
                             options=dict(ftol=1e-13, maxiter=500))
        if not res.success:
            raise SolverFailure(ED, str(res.status), res.message, dict(ids=ids))
        x = res.x
    if not np.isfinite(x).all():
        raise SolverFailure(ED, "validation", "Nonfinite QP weights", dict(ids=ids))
    q = np.zeros_like(p, dtype=float)
    q[ids] = x
    value = energy(d, p, q)
    scale = max(1., c.max())
    residual = float(np.dot(x, grad(x)) - grad(x).min())
    diag = dict(seconds=perf_counter()-start, kkt=residual, primal=float(abs(x.sum()-1)),
                status="singleton" if n == 1 else "optimal", ids=ids)
    if (not np.isfinite(residual) or x.min() < 0 or diag["primal"] > solver.feasibility or abs(residual) > 1e-6*scale
            or abs(value-(fun(x) + .5*np.dot(p,mv(c,p)))) > 1e-9*scale
            or diag["seconds"] > solver.time_limit):
        raise SolverFailure(ED, "validation", "QP validation failed", diag)
    return q, value, diag


def greedy_energy(g, p, k, solver):
    if not 1 <= k <= len(p) or g.shape[1] != len(p) or np.any(p < 0) or not abs(p.sum()-1) <= solver.feasibility:
        raise ValueError("Invalid ED budget or reference")
    d, c = geometry(g)
    if k == len(p):
        return list(range(k)), p.copy(), dict(objective=0., history=[], qp_calls=0, shortcut=True)
    ids, history = [], []
    calls = 0
    while len(ids) < k:
        candidates = []
        for j in range(len(p)):
            if j not in ids:
                candidates.append(simplex(d, c, p, ids+[j], solver))
                calls += bool(ids)
        best = min(v for _, v, _ in candidates)
        q, value, diag = next(r for r in candidates if r[1] <= best+solver.feasibility)
        if history and value > history[-1]["objective"] + 2*solver.feasibility:
            raise SolverFailure(ED, "nonmonotone", "Energy increased", diag)
        ids = diag["ids"]
        history.append(dict(objective=value, weights=q.tolist(), selected_ids=ids,
                            candidates=[r for _, _, r in candidates]))
    return ids, q, dict(objective=value, history=history, qp_calls=calls)


def diversity(h, k, tol=1e-9):
    if not 1 <= k <= len(h):
        raise ValueError("Invalid diversity budget")
    if h.ndim != 2 or h.shape[0] != h.shape[1] or not np.isfinite(h).all():
        raise SolverFailure(DIV, "invalid_features", "Expected finite square training profiles")
    gram = np.einsum("ij,kj->ik", h, h)
    ids, history = [], []
    while len(ids) < k:
        scores = {}
        for j in range(len(h)):
            if j in ids:
                continue
            s = ids+[j]
            eig = np.linalg.eigvalsh(gram[np.ix_(s, s)])
            if eig[0] > np.finfo(float).eps * len(s) * eig[-1]:
                scores[j] = float(np.log(eig).sum())
        if scores:
            best = max(scores.values())
            chosen = next(j for j,v in scores.items() if best-v <= tol)
        else:
            chosen = next(j for j in range(len(h)) if j not in ids)
        ids.append(chosen)
        history.append(dict(chosen=chosen, logdet=scores.get(chosen)))
    return ids, np.isin(np.arange(len(h)), ids)/k, dict(
        history=history, gram_rank=int(np.linalg.matrix_rank(gram)),
        feature_rank=int(np.linalg.matrix_rank(h)),
        zero_steps=[i+1 for i,r in enumerate(history) if r["logdet"] is None])


def ablate(method, parent, g, p, solver):
    ids = parent["selected_ids"].copy()
    q = np.isin(np.arange(len(p)), ids)/len(ids)
    if method == RANDOM_LP:
        uniform = q
        q, objective = pgdm_fixed_support(g, mv(g,p), ids, solver)
        if not np.array_equal(uniform, parent["weights"]) or objective > np.ptp(mv(g,p-uniform))+1e-8:
            raise SolverFailure(method, "validation", "Random support mismatch or worse LP")
    return ids, q, dict(parent_hash=parent["selection_id"], objective=float(np.ptp(mv(g,p-q))))


def diagnostics(g, d, p, q, tol=1e-9):
    e = mv(g,p-q)
    i,j = np.triu_indices(len(g), 1)
    a,b = mv(g,p), mv(g,q)
    x,y = a[i]-a[j], b[i]-b[j]
    use = abs(x)>tol
    ties = use & (abs(y)<=tol)
    n = int(use.sum())
    rev = int(((x*y<0) & use & ~ties).sum())
    return dict(B_G=float(np.ptp(e)), B_PB=float(abs(e).max()), ED=energy(d,p,q),
                eligible=n, tie_tolerance=tol, induced_ties=int(ties.sum()), reversals=rev,
                reversal_rate=rev/n if n else None,
                retained_rate=(n-rev-int(ties.sum()))/n if n else None)
