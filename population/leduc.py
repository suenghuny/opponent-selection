"""Independent seeded external-sampling runs and exact fixed-pool diagnostics."""
from time import perf_counter

import numpy as np
import pyspiel

from games.leduc import leduc
from selection.static import payoff_distance


def specifications(pool, cfg):
    for i, kind in enumerate(("uniform", "aggressive", "passive", "conservative", "strength")):
        yield dict(pool=pool, id=i, kind=kind, iterations=0, seed=None, epsilon=0.)
    for i in range(5, 40):
        group = (i-5)//10
        yield dict(pool=pool, id=i, kind=("early", "intermediate", "late", "perturbed")[group],
                   iterations=cfg["iterations"][group], seed=cfg["pool_seed"] + 40*pool + i,
                   epsilon=cfg["epsilon"][i-35] if i >= 35 else 0.)


def generate(spec):
    game = leduc()
    started = perf_counter()
    table = game.uniform.copy()
    if spec["iterations"]:
        solver = pyspiel.ExternalSamplingMCCFRSolver(game.game, spec["seed"])
        for _ in range(spec["iterations"]):
            solver.run_iteration()
        avg = solver.average_policy()
        for i, state in enumerate(game.states):
            probs = avg.action_probabilities(state)
            if probs:
                table[i] = [probs.get(a, 0.) for a in range(3)]
        eps = spec["epsilon"]
        table = (1-eps)*table + eps*game.uniform
    elif spec["id"]:
        private, _, visible, pair = game.x[:4]
        choice = [None, 2, 1, 0, np.where((pair > 0) | ((visible == 0) & (private == 1)),
                                          2, np.where(private == 0, 0, 1))][spec["id"]]
        legal = game.mask[np.arange(len(table)), choice]
        table = np.eye(3)[np.where(legal, choice, 1)]
    game.validate(table)
    return table, dict(spec, seconds=perf_counter()-started)


def matrix(tables):
    game = leduc()
    started = perf_counter()
    reaches, coeff = game.coefficients(tables)
    a = np.einsum("ik,kj->ij", reaches, coeff)
    elapsed = perf_counter()-started
    if not np.isfinite(a).all() or np.max(abs(a+a.T)) > 1e-9 or np.max(abs(a.diagonal())) > 1e-9:
        raise ValueError("Invalid role-averaged payoff matrix")
    # Reference integration in both seating orders, including a nontrivial learned policy.
    started = perf_counter()
    refs = [(0, 1), (2, 4), (5, len(tables)-1)]
    for i, j in refs:
        policies = [game.policy(tables[x]) for x in (i, j)]
        def value(order):
            return pyspiel.expected_returns(game.game.new_initial_state(), order, -1, True)[0]
        if abs((value(policies)-value(policies[::-1]))/2-a[i, j]) > 1e-9:
            raise ValueError("OpenSpiel reference mismatch")
    reference_seconds = perf_counter()-started
    started = perf_counter()
    q = np.full(len(a), 1/len(a))
    best = game.best_response(tables, q)
    br_seconds = perf_counter()-started
    d = payoff_distance(a)
    pairs = list(zip(*np.triu_indices(len(a), 1)))
    duplicates = [[int(i), int(j)] for i, j in pairs if np.allclose(tables[i], tables[j], atol=1e-10, rtol=0)]
    singular = np.linalg.svd(a, compute_uv=False)
    positive = singular[singular > 0]
    fractions = positive/positive.sum()
    info = dict(matrix_seconds=elapsed, matrix_payoff_evals=int(a.size),
                reference_seconds=reference_seconds, reference_payoff_evals=len(refs),
                best_response_seconds=br_seconds, best_by_role=best.tolist(), optimum=float(best.mean()),
                duplicates=duplicates, strength=a.mean(axis=1).tolist(),
                distance_quantiles=np.quantile(d[np.triu_indices(len(a), 1)], [0, .5, 1]).tolist(),
                effective_rank=float(np.exp(-fractions @ np.log(fractions))) if positive.size else 0.)
    return a, d, info
