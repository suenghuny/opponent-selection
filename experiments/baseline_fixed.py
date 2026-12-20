"""Native best responses and the opt-in fixed selector registry."""
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluation.exp2_exact_br import optimal_policies, spiel_values
from experiments import exp1, exp2
from experiments.exp1_artifacts import seed_list
from experiments.exp2 import read, digest
from experiments.payoff_freeze import array_hash, check
from games.leduc import leduc
from population.leduc_ood import require
from selection.exp1 import Solver, SolverFailure
from selection.game_theoretic import nash, nash_top_k, pe_greedy

NEW = ("Nash", "Nash-TOP-K", "PE-Greedy")
FULL = ("All", "Nash")
BUDGETED = (*exp2.REDUCED, *NEW[1:])


def plan(cfg, instance):
    d = cfg["params"]
    for method in FULL:
        yield method, None, None
    for k in d["k_values"]:
        for method in BUDGETED:
            seeds = [None]
            if method == "Random":
                if cfg["game"] == "matrix":
                    seeds = seed_list(d, instance["family"], instance["m"], instance["instance_seed"], k)
                else:
                    seeds = d["seeds"]
            for seed in seeds:
                yield method, k, seed


def response(game, opponents, q, b=None, tol=1e-9, column=False, coefficients=None):
    if game == "matrix":
        payoff = -b.T if column else b
        c = np.einsum("ij,kj->ik", payoff, opponents)
        values = np.einsum("ij,j->i", c, q)
        action = int(np.flatnonzero(values.max()-values <= tol)[0])
        return np.eye(len(values))[action], dict(action=action, train_payoff=float(values[action]))
    # Seat averaging is antisymmetric, so swapping the players already negates payoff.
    adapter = leduc()
    reaches, coeff = coefficients if coefficients is not None else adapter.coefficients(opponents)
    train = np.einsum("ij,j->i", coeff, q)
    mixture = np.einsum("ij,i->j", reaches, q)
    table = optimal_policies(adapter, train, train)[0]
    reach = adapter.realization(table)
    seats = adapter.outcomes(reach, mixture[None, :])[0, :, 3]
    verified = spiel_values(adapter, mixture)
    check(seats, verified)
    check(seats.mean(), np.einsum("i,i->", reach, train))
    return table, dict(train_payoff=float(seats.mean()), seats=seats.tolist(), verified=verified.tolist())


def legacy(cfg, instance, data, key, solver):
    method, k, seed = key
    d = cfg["params"]
    if cfg["game"] == "matrix":
        stats, result = exp1.trial(data, method, k, seed, d, solver, None)
        return dict(result, selection_seconds=stats["selection_seconds"], metrics=stats)
    row = exp2.reduce_opponents(data["A"], method, k or len(data["pool"]), instance["pool"], seed, d)
    if row["status"] != "ok":
        raise SolverFailure(method, row["status"], row["failure"], row)
    return row


def archived(cfg, instance):
    if "archive" not in cfg:
        return {}
    root = Path(cfg["archive"])
    name = instance["name"]
    matrix = cfg["game"] == "matrix"
    folder = root/"frozen"
    if matrix:
        rows = read(folder/f"{name}.json")["records"]
        path = folder/f"{name}.npz"
        sources = read(folder/"metadata.json")["sources"]
    else:
        rows = read(folder/name/"records.json")
        path = folder/name/"policies.npz"
    old = {}
    with np.load(path) as data:
        for row, table in zip(rows, data["policies"], strict=True):
            if row["optimizer"] != "exact_br":
                continue
            require(array_hash(table) == row["policy_hash"], "Archived policy digest mismatch")
            method, k, seed = row["method"], row["K"], row["selection_seed"]
            if matrix:
                suffix = "All" if method == "All" else f"k{k}-{method}"
                if seed is not None:
                    suffix += f"-{seed}"
                paths = [Path(s["path"])/f"raw/checkpoints/{name}-{suffix}.json" for s in sources]
                file = next(p for p in paths if p.exists() and digest(p) == row["selection_hash"])
                entry = read(file)
                selection = dict(entry["distribution"], selection_seconds=entry["row"]["selection_seconds"])
                if table.ndim == 0:
                    table = np.eye(instance["m"])[int(table)]
            else:
                file = root/"selections"/name/row["selection_file"]
                require(digest(file) == row["selection_hash"], "Changed archived selection")
                selection = read(file)["selection"]
            require(all(selection[x] == row[x] for x in ("weights", "selected_ids")), "Changed probabilities")
            old[method, None if method == "All" else k, seed] = (dict(selection, **row), table)
    require(set(old) == {key for key in plan(cfg, instance) if key[0] not in NEW}, "Unmatched archive design")
    return old


def selections(cfg, instance, data):
    d = cfg["params"]
    g, p = data["A"], data["target_weights"]
    solver = Solver(d.get("solver_feasibility_tolerance", 1e-9), d["solver_time_limit_seconds"])
    old = archived(cfg, instance)
    ne = failure = None
    for key in plan(cfg, instance):
        method, k, seed = key
        start = perf_counter()
        row = dict(method=method, K=k, pool_size=len(p), reference=p.tolist(), selection_seed=seed,
                   status="ok", reused=key in old, selection_seconds=0.)
        policy = None
        try:
            if key in old:
                result, policy = old[key]
            elif method not in NEW:
                result = legacy(cfg, instance, data, key, solver)
            else:
                if failure:
                    raise SolverFailure(method, "dependency_failed", str(failure))
                if ne is None:
                    try:
                        ne = nash(g, solver)
                    except SolverFailure as error:
                        failure = error
                        raise
                row.update(nash_key=ne.key, lower=ne.lower, upper=ne.upper)
                if method == "Nash":
                    ids, q = np.arange(len(p)), ne.q
                    row.update(x=ne.x.tolist(), diagnostics=ne.diagnostics, objective=ne.upper,
                               shared_nash_seconds=ne.diagnostics["seconds"])
                elif method == "Nash-TOP-K":
                    ids, q, mass = nash_top_k(ne.q, k, solver.feasibility)
                    row.update(retained_mass=mass)
                else:
                    res = pe_greedy(g, k, solver, ne)
                    ids, q = res.support, res.probabilities
                    row.update(objective=res.objective, history=res.history, diagnostics=res.metadata)
                result = dict(weights=q.tolist(), selected_ids=ids.tolist(), selection_seconds=perf_counter()-start)
            q = np.asarray(result["weights"])
            ids = result["selected_ids"]
            exp1.validate_probabilities(q, solver.feasibility)
            require(q.shape == p.shape and len(set(ids)) == len(ids) == (k or len(p))
                    and set(ids) <= set(range(len(p))) and set(np.flatnonzero(q)) <= set(ids), "Invalid support")
            if method == "All":
                check(q, p)
            row.update(selected_ids=ids, weights=q.tolist(), support=int(np.count_nonzero(q)),
                       selected_count=len(ids), solver_status="verified",
                       selection_seconds=result["selection_seconds"], legacy=result if method not in NEW else None)
        except SolverFailure as error:
            row.update(status="failed", solver_status=error.status, failure=str(error),
                       diagnostics=error.diagnostics, selection_seconds=perf_counter()-start,
                       feasible_incumbent=bool((error.diagnostics or {}).get("feasible_incumbent")))
        yield row, policy


def fixed(cfg, instance, data):
    matrix = cfg["game"] == "matrix"
    coefficients = None if matrix else leduc().coefficients(data["pool"])
    for row, old in selections(cfg, instance, data):
        if row["status"] != "ok":
            yield row, None
            continue
        start = perf_counter()
        q = np.array(row["weights"])
        if old is not None:
            policy = old
            if matrix:
                check(policy, np.eye(instance["m"])[row["legacy"]["ordinary_action"]])
                value = np.einsum("a,aj,j->", policy, data["C"], q)
            else:
                mix = np.einsum("ij,i->j", coefficients[0], q)
                seats = leduc().outcomes(leduc().realization(policy), mix[None,:])[0,:,3]
                row.update(seats=seats.tolist(), verification="sealed Exact BR archive")
                value = seats.mean()
            check(value, row["legacy"]["train_payoff"])
            row.update(train_payoff=float(value), verification="sealed Exact BR archive",
                       original_selection_hash=row["legacy"]["selection_hash"])
        else:
            policy, details = response(cfg["game"], data["pool"], q, data.get("B"),
                                       cfg["params"].get("payoff_tolerance", 1e-9), coefficients=coefficients)
            row.update(details)
        elapsed = perf_counter()-start
        row.update(optimizer="exact_br", training_seconds=elapsed if old is None else 0.,
                   reuse_verification_seconds=elapsed if old is not None else 0.)
        yield row, policy
