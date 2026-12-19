"""Synthetic matrix-game generation, evaluation, and resumable command."""

import csv
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np

from selection.exp1 import (GREEDY_OBJECTIVE, PB_GREEDY, PGDM, Solver, SolverFailure, assign,
                            diverse, exact_distribution, pgdm_greedy, problem_based,
                            problem_based_greedy, wasserstein)
from selection.static import distances, kcenter, kmedoids, ranking_distance


GREEDY = {PGDM: pgdm_greedy, PB_GREEDY: problem_based_greedy}
PROBLEM_BASED = {"Problem-based-probe": "A", "Problem-based-full": "C"}
RANK_CENTER = "K-center-ranking-cluster-mass"
RANK_MEDOIDS = "K-medoids-ranking-cluster-mass"
RANKING = {RANK_CENTER: "Proposed", RANK_MEDOIDS: "K-medoids-cluster-mass"}
METHODS = ("Random", "Strong", "Diverse", "Uniform", "Proposed",
           "K-medoids-uniform", "K-medoids-cluster-mass", *RANKING, *PROBLEM_BASED, *GREEDY, "Exact", "All")
UNIFORM = ("Uniform", "K-medoids-uniform")
CLUSTER = {"Proposed": "Uniform", "K-medoids-cluster-mass": "K-medoids-uniform"}
LEGACY_SOURCES = {
    ("cc02d5cd36817e2294e6daf17e33a766e159d90eb2a9eb250c761bcf1694d88c",
     "f438f059be3dc86381f631f93e38f945ef935e8316f0533d4ec8658da0e66e72"),
    ("7ae2da4f59d7b8911d676d3eb0e6a4287a7045ff4fd98fc80c6207d3a80dc773",
     "d29645270929386d96938a294245a0d98ef4c19771a75dbd8ecefafa3855b74c"),
    ("63542aba69dedb64eec1ab9289649978324012d1a0dbcef71be1e7fab98e251f",
     "b82f8acc8eb2b107941b387de37b1fc56022d63e7f918260b0ba20ba6fc41ec6"),
}
FAMILIES = ("random", "low-rank", "cyclic")
def save_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def save_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    pending = path.with_suffix(".tmp")
    with pending.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(path)


def validate(cfg):
    def distinct(key, predicate):
        values = cfg[key]
        if not values or not all(map(predicate, values)) or len(set(values)) != len(values):
            raise ValueError(f"Invalid {key}")

    def positive_int(value):
        return type(value) is int and value > 0

    def seed(value):
        return type(value) is int and 0 <= value < 2**32

    n = cfg["population_size"]
    if not positive_int(n) or n < 2:
        raise ValueError("population_size must be at least two")
    distinct("families", lambda name: name in FAMILIES)
    distinct("action_counts", lambda m: positive_int(m) and m >= 2)
    distinct("instance_seeds", seed)
    distinct("k_values", lambda k: positive_int(k) and k <= n)
    counts, concentrations = cfg["policy_counts"], cfg["concentrations"]
    if (len(counts) != len(concentrations) or not all(map(positive_int, counts))
            or sum(counts) != n or any(not np.isfinite(x) or x <= 0 for x in concentrations)):
        raise ValueError("Policy allocations must match the population and have positive concentrations")
    for key in ("random_replicates", "bootstrap_resamples"):
        if not positive_int(cfg[key]):
            raise ValueError(f"{key} must be a positive integer")
    for key in ("selection_seed", "bootstrap_seed"):
        if not seed(cfg[key]):
            raise ValueError(f"Invalid {key}")
    for key in ("payoff_tolerance", "solver_feasibility_tolerance", "solver_time_limit_seconds"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not 1e-10 <= cfg["solver_feasibility_tolerance"] <= cfg["payoff_tolerance"]:
        raise ValueError("Solver tolerance must be at least 1e-10 and at most payoff tolerance")
    if not all(positive_int(cfg["scatter"][key]) for key in ("action_count", "k")):
        raise ValueError("Scatter action_count and k must be positive integers")


def validate_probabilities(weights, tol, axis=None):
    if (not np.isfinite(weights).all() or np.any(weights < 0)
            or not np.allclose(weights.sum(axis=axis), 1, rtol=0, atol=tol)):
        raise ValueError("Expected finite, nonnegative probabilities summing to one")


def validate_instance(data, cfg):
    tol = cfg["payoff_tolerance"]
    for key in ("B", "P", "A", "C", "distances", "ranking_distances", "action_distances", "target_weights"):
        if not np.isfinite(data[key]).all():
            raise ValueError(f"Nonfinite Experiment 1 data in {key}")
    validate_probabilities(data["P"], tol, axis=0)
    validate_probabilities(data["target_weights"], tol)
    for key in ("B", "A"):
        matrix = data[key]
        if not np.allclose(matrix, -matrix.T, rtol=0, atol=tol) or np.max(np.abs(matrix)) > 1 + tol:
            raise ValueError(f"Invalid bounded antisymmetric matrix {key}")


def generate_instance(family, m, seed, cfg):
    game_seed, policy_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(game_seed)
    left, right = np.triu_indices(m, 1)
    b = np.zeros((m, m))
    if family == "random":
        b[left, right] = rng.uniform(-1, 1, len(left))
    elif family == "low-rank":
        u, v = rng.standard_normal((2, m, 2))
        cross = np.einsum("ik,jk->ij", u, v)
        b = cross - cross.T
        scale = np.max(np.abs(b))
        if scale:
            b /= scale
    else:
        b[left, right] = np.sin(2 * np.pi * (right - left) / m)
    b[left, right] = np.clip(b[left, right], -1, 1)
    b[right, left] = -b[left, right]
    rng = np.random.default_rng(policy_seed)
    p = np.concatenate([rng.dirichlet(np.full(m, alpha), size=count)
                        for alpha, count in zip(cfg["concentrations"], cfg["policy_counts"])], axis=0).T
    c = np.einsum("ij,jk->ik", b, p)
    a = np.einsum("ji,jk->ik", p, c)
    return with_distances(dict(B=b, P=p, A=a, C=c,
                target_weights=np.full(p.shape[1], 1 / p.shape[1])))


def with_distances(data):
    for key, matrix, metric in (("distances", "A", "payoff"), ("ranking_distances", "A", "ranking"),
                                ("action_distances", "C", "payoff")):
        started = perf_counter()
        data[key] = distances(data[matrix], metric)
        data[key + "_seconds"] = perf_counter() - started
    return data


def distance_cost(data):
    return sum(float(data.get(key + "_seconds", 0)) for key in
               ("distances", "ranking_distances", "action_distances"))


def evaluate(data, q, centers, method, solver, tol):
    validate_probabilities(q, tol)
    started = perf_counter()
    c, a, target = data["C"], data["A"], data["target_weights"]
    training_actions, target_actions = np.einsum("ij,j->i", c, q), np.einsum("ij,j->i", c, target)
    ties = np.flatnonzero(training_actions.max() - training_actions <= tol)
    action = int(ties[0])
    ordinary = float(target_actions[action])
    optimum = float(target_actions.max())
    lower_time = perf_counter() - started

    distance = data["distances"]
    nearest = distance[:, centers].min(axis=1)
    radius = float(nearest.max())
    w1 = (float(np.dot(target, nearest)) if method in CLUSTER
          else wasserstein(distance, q, target, solver))
    rank = data.get("ranking_distances")
    if rank is None:
        rank = ranking_distance(a)
    rank_nearest = rank[:, centers].min(axis=1)
    w_rank = (float(target @ rank_nearest) if method in RANKING
              else wasserstein(rank, q, target, solver))
    action_w1 = wasserstein(data["action_distances"], q, target, solver)
    training, target_scores = np.einsum("ij,j->i", a, q), np.einsum("ij,j->i", a, target)
    if not all(np.isfinite(scores).all() for scores in
               (training_actions, target_actions, training, target_scores)):
        raise ValueError("Nonfinite Experiment 1 payoff")
    left, right = np.triu_indices(len(a), 1)
    train_gaps, target_gaps = training[left] - training[right], target_scores[left] - target_scores[right]
    errors = np.abs(train_gaps - target_gaps)
    train_tied, target_tied = np.abs(train_gaps) <= tol, np.abs(target_gaps) <= tol
    strict = ~train_tied & ~target_tied
    agrees = np.sign(train_gaps) == np.sign(target_gaps)
    concordant = int(np.count_nonzero(strict & agrees))
    discordant = int(np.count_nonzero(strict & ~agrees))
    train_untied, target_untied = int(np.count_nonzero(~train_tied)), int(np.count_nonzero(~target_tied))
    denominator = np.sqrt(float(train_untied * target_untied))
    maximum, regret = float(np.ptp(a @ q - a @ target)), optimum - ordinary
    gap_crm = np.abs(train_gaps) - maximum
    crm = np.abs(train_gaps) - 2 * w1
    rank_crm = np.abs(train_gaps) - w_rank
    lower = np.abs(target_gaps) - 4 * w1
    rank_lower = np.abs(target_gaps) - 2 * w_rank
    metrics = dict(probe_payoff_error=float(np.max(np.abs(a @ (q - target)))),
                   full_payoff_error=float(np.max(np.abs(c @ (q - target)))),
                   weighted_mean_distance=float(target @ nearest),
                   strict_reversal_rate=discordant / int(strict.sum()) if strict.any() else None,
                   representative_count=len(centers), radius_rank=float(rank_nearest.max()),
                   w_rank=w_rank, ranking_mean_distance=float(target @ rank_nearest),
                   mean_crm=float(crm.mean()), mean_ranking_crm=float(rank_crm.mean()),
                   mean_crm_lower_bound=float(lower.mean()),
                   mean_ranking_crm_lower_bound=float(rank_lower.mean()),
                   ranking_certified_fraction=float(np.mean(rank_crm > tol)),
                   ranking_bound_violation=maximum > w_rank + tol or w_rank > 2 * w1 + tol,
                   crm_violation=bool(np.any(rank_crm + tol < crm) or np.any(crm + tol < lower)
                                      or np.any(rank_crm + tol < rank_lower)),
                   radius=radius, w1=w1, w1_action=action_w1, support_size=int(np.count_nonzero(q)),
                   rank_agreement=concordant / target_untied if target_untied else None,
                   kendall_tau_b=(concordant - discordant) / denominator if denominator else None,
                   target_ties=int(target_tied.sum()), training_ties=int(train_tied.sum()),
                   pair_count=len(errors), certified_fraction=float(np.mean(crm > tol)),
                   radius_certified_fraction=(float(np.mean(np.abs(train_gaps) > 2 * radius + tol))
                                              if method in CLUSTER else None),
                   full_gap_error=float(np.ptp(c @ (q - target))),
                   mean_gap_crm=float(gap_crm.mean()),
                   gap_certified_fraction=float(np.mean(gap_crm > tol)),
                   max_gap_error=maximum, mean_gap_error=float(errors.mean()), gap_bound=2 * w1,
                   radius_bound=2 * radius if method in CLUSTER else None,
                   gap_bound_violation=maximum > 2 * w1 + tol,
                   radius_bound_violation=maximum > 2 * radius + tol if method in CLUSTER else None,
                   simplex_regret_bound=2 * action_w1,
                   simplex_bound_violation=regret > 2 * action_w1 + tol,
                   target_optimum=optimum, ordinary_target_payoff=ordinary, ordinary_regret=regret,
                   worst_br_target_payoff=float(target_actions[ties].min()),
                   lower_level_seconds=lower_time)
    detail = dict(ordinary_action=action, tie_set=ties.tolist(),
                  training_scores=training.tolist(), target_scores=target_scores.tolist())
    return metrics, detail


def trial(data, method, k, seed, cfg, solver, shared):
    tol = cfg["payoff_tolerance"]
    n = len(data["target_weights"])
    k = n if method == "All" else k
    started = perf_counter()
    q = np.zeros(n)
    optimistic, diagnostics, assignments = None, None, None
    distance, c, target = data["distances"], data["C"], data["target_weights"]
    distance_seconds = 0.
    if method in RANKING:
        distance = data["ranking_distances"]
        distance_seconds = float(data["ranking_distances_seconds"])
    elif method in (*UNIFORM, *CLUSTER, "Diverse", "Strong", "Random", "All"):
        distance_seconds = float(data.get("distances_seconds", 0))
    if method in GREEDY:
        solution = GREEDY[method](data["A"], target, k, solver)
        centers, q = solution.support, solution.probabilities
    elif method in PROBLEM_BASED:
        solution = problem_based(data[PROBLEM_BASED[method]], target, k, solver)
        centers, q = solution.support, solution.probabilities
    elif method == "Exact":
        optimistic, q, diagnostics = exact_distribution(c, np.einsum("ij,j->i", c, target), k, solver, tol)
        centers = np.flatnonzero(q)
    elif method == "All":
        centers = np.arange(n)
    elif method == "Random":
        centers = np.sort(np.random.default_rng(seed).choice(n, k, replace=False))
    elif method == "Strong":
        centers = np.sort(np.argsort(data["A"].mean(axis=0), kind="stable")[:k])
    elif method == "Diverse":
        centers = diverse(distance, k)
    elif method in CLUSTER and shared is not None:
        if shared["row"]["solver_status"] != "ok":
            raise SolverFailure(method, "dependency_failed", "shared center solve failed")
        centers = np.asarray(shared["distribution"]["selected_ids"], dtype=int)
        assignments = np.asarray(shared["distribution"]["assignments"], dtype=int)
    elif method in ("Uniform", "Proposed", RANK_CENTER):
        centers = kcenter(distance, k, solver)
    elif method in ("K-medoids-uniform", "K-medoids-cluster-mass", RANK_MEDOIDS):
        centers = kmedoids(distance, k, target, solver)
    else:
        raise ValueError(f"Unknown method: {method}")
    if method not in ("Exact", *GREEDY) and method not in PROBLEM_BASED:
        if assignments is None:
            assignments = assign(distance, centers)
        if method in UNIFORM:
            center_seconds = perf_counter() - started
        if method in CLUSTER or method in RANKING:
            q = np.bincount(assignments, weights=target, minlength=n)
        else:
            q[centers] = 1 / k
    selection_time = perf_counter() - started + distance_seconds
    if method in CLUSTER and shared is not None:
        selection_time += shared["row"]["center_seconds"]
    evaluation_start = perf_counter()
    try:
        metrics, detail = evaluate(data, q, centers, method, solver, tol)
    except SolverFailure as error:
        if method in GREEDY:
            error.diagnostics = dict(solution.metadata, selected_ids=centers.tolist(), weights=q.tolist(),
                                     objective_history=solution.history,
                                     feasible_incumbent=True, failure_stage="evaluation")
            error.diagnostics[GREEDY_OBJECTIVE[method]] = solution.objective
        raise
    if method in GREEDY:
        metrics.update(solution.metadata, feasible_incumbent=True)
        metrics[GREEDY_OBJECTIVE[method]] = solution.objective
        detail["objective_history"] = solution.history
    elif method in PROBLEM_BASED:
        metrics.update(problem_objective=solution.objective, mip_gap=solution.mip_gap,
                       milp_status=solution.status, optimization_seconds=solution.seconds)
    payoff = float((np.einsum("ij,j->i", c, target))[optimistic]) if optimistic is not None else metrics["ordinary_target_payoff"]
    regret = metrics["target_optimum"] - payoff
    metrics.update(selection_seconds=selection_time, distance_seconds=distance_seconds,
                   evaluation_seconds=(perf_counter() - evaluation_start - metrics["lower_level_seconds"]
                                       + distance_cost(data) - distance_seconds),
                   selection_metric="ranking" if method in RANKING else
                                    "payoff" if method in (*UNIFORM, *CLUSTER, "Diverse") else None,
                   center_seconds=center_seconds if method in UNIFORM else None,
                   target_payoff=payoff, target_regret=regret, optimum_attained=regret <= tol)
    detail.update(selected_ids=centers.tolist(), weights=q.tolist(), optimistic_action=optimistic,
                  assignments=assignments.tolist() if assignments is not None else None,
                  feasibility_solves=diagnostics)
    return metrics, detail


def load_or_run(path, identity, data, cfg, solver, matrix_seconds, shared, reuse=None):
    candidate = reuse / path.name if reuse is not None else None
    for source in (path, candidate):
        if source is None or not source.exists():
            continue
        entry = json.loads(source.read_text())
        if any(entry["row"][key] != value for key, value in identity.items()):
            raise ValueError(f"Run identity mismatch: {source}")
        if source == candidate:
            if ("full_gap_error" not in entry["row"] or "w_rank" not in entry["row"] or "probe_payoff_error" not in entry["row"] or "full_payoff_error" not in entry["row"]
                    or identity["method"] == "Diverse" or entry["row"]["solver_status"] != "ok"
                    or (identity["method"] in CLUSTER and shared is not None and
                        (shared["row"]["solver_status"] != "ok" or shared["row"].get("timing_source") != "reused"))):
                continue
            weights = np.asarray(entry["distribution"]["weights"])
            validate_probabilities(weights, cfg["payoff_tolerance"])
            if weights.shape != data["target_weights"].shape:
                raise ValueError(f"Invalid checkpoint distribution shape: {source}")
            entry["row"]["timing_source"] = "reused"
            save_json(path, entry)
        return entry
    row = dict(identity, matrix_seconds=matrix_seconds, timing_source="current")
    solver.timings.clear()
    solver.mip_records.clear()
    if row["method"] in ("Diverse", *UNIFORM, *RANKING, *PROBLEM_BASED, *GREEDY, "Exact"):
        print(f"  K={row['K']} {row['method']} — solving", flush=True)
    started = perf_counter()
    try:
        metrics, detail = trial(data, row["method"], row["K"], row["selection_seed"], cfg, solver, shared)
        row.update(metrics, solver_status="ok")
        row["total_seconds"] = matrix_seconds + row["selection_seconds"] + row["lower_level_seconds"]
    except SolverFailure as error:
        print(f"  K={row['K']} {row['method']} — {error}", flush=True)
        detail = dict(failure=str(error), feasibility_solves=error.diagnostics)
        if row["method"] in GREEDY and error.diagnostics:
            partial = error.diagnostics.copy()
            detail = dict(failure=str(error), assignments=None)
            for key in ("weights", "selected_ids", "objective_history"):
                detail[key] = partial.pop(key)
            row.update(partial, representative_count=len(detail["selected_ids"]),
                       support_size=int(np.count_nonzero(detail["weights"])))
        if row["method"] in PROBLEM_BASED:
            detail.update(selected_ids=None, weights=None)
            row["mip_gap"] = (error.diagnostics or {}).get("mip_gap")
        row.update(solver_status=str(error.status), failure=str(error),
                   failed_wall_seconds=perf_counter() - started)
    if row["method"] == PB_GREEDY:
        row["optimization_seconds"] = row["selection_seconds"]
    records = (shared["distribution"]["milp_records"] if row["method"] in CLUSTER and shared is not None
               else list(solver.mip_records))
    detail["milp_records"] = records
    if records:
        # A successful threshold search may end with an infeasible smaller radius.
        selected = records[-1]
        if row["solver_status"] == "ok":
            selected = next(r for r in reversed(records) if r["status"] == 0)
        row.update(mip_gap=selected["mip_gap"], milp_status=selected["status"],
                   feasible_incumbent=selected["feasible_incumbent"])
    for kind in ("milp", "transport_lp", "pgdm_lp", "pb_greedy_lp"):
        row[f"{kind}_calls"], row[f"{kind}_seconds"] = solver.timings.get(kind, (0, 0.0))
    row["solver_seconds"] = sum(seconds for _, seconds in solver.timings.values())
    entry = dict(row=row, distribution=dict(identity, **detail))
    save_json(path, entry)
    return entry


def metadata(cfg):
    encoded = json.dumps(cfg, sort_keys=True, allow_nan=False).encode()
    repository = Path(__file__).resolve().parents[1]
    try:
        git = subprocess.run(["git", "-C", str(repository), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True)
        commit = git.stdout.strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = None
    run_sources = ("experiments/exp1.py", "selection/exp1.py", "selection/static.py")
    source_hashes = {name: sha256((repository / name).read_bytes()).hexdigest()
                     for name in run_sources}
    try:
        from scipy.optimize._highspy._core import HIGHS_VERSION_MAJOR, HIGHS_VERSION_MINOR, HIGHS_VERSION_PATCH

        highs = f"{HIGHS_VERSION_MAJOR}.{HIGHS_VERSION_MINOR}.{HIGHS_VERSION_PATCH}"
    except ImportError:
        highs = "bundled with recorded SciPy build"
    return dict(config=cfg, methods=cfg.get("methods", list(METHODS)), config_hash=sha256(encoded).hexdigest(),
                git_commit=commit, source_hashes=source_hashes,
                python=platform.python_version(), platform=platform.platform(),
                hardware=dict(machine=platform.machine(), processor=platform.processor(),
                              logical_cpu_count=os.cpu_count()),
                dependencies={name: version(name) for name in ("numpy", "scipy", "matplotlib")},
                diverse_algorithm="greedy_farthest_pair",
                highs_version=highs, blas_threads=1, solver_threads=1,
                ordinary_tie_rule="smallest action within payoff tolerance of the maximum")


def build_instance_file(path, family, m, seed, cfg, reuse=None):
    if path.exists():
        with np.load(path) as saved:
            data = dict(saved)
        seconds = float(data.pop("matrix_seconds"))
        validate_instance(data, cfg)
        return data, seconds
    started = perf_counter()
    if reuse is not None and reuse.exists():
        with np.load(reuse) as saved:
            data = {key: saved[key] for key in saved.files if key not in ("matrix_seconds", "instance_seed")}
        with_distances(data)
    else:
        data = generate_instance(family, m, seed, cfg)
    validate_instance(data, cfg)
    elapsed = perf_counter() - started - distance_cost(data)
    pending = path.with_suffix(".tmp.npz")
    np.savez_compressed(pending, **data, matrix_seconds=elapsed, instance_seed=seed)
    pending.replace(path)
    return data, elapsed


def run_instance(job):
    cfg, output, reuse, config_hash, family_index, m, seed = job
    family = cfg["families"][family_index]
    name = f"{family}-m{m}-n{cfg['population_size']}-seed{seed}"
    raw = output / "raw"
    matrix_name = f"{name}.npz"
    source = reuse / "raw" if reuse else None
    data, seconds = build_instance_file(raw / "instances" / matrix_name, family, m, seed, cfg,
                                        source / "instances" / matrix_name if source else None)
    checkpoint_dir = raw / "checkpoints"
    imported = source / "checkpoints" if source else None
    solver = Solver(cfg["solver_feasibility_tolerance"], cfg["solver_time_limit_seconds"])
    base = dict(instance_id=name, family=family, m=m, N=cfg["population_size"],
                instance_seed=seed, config_hash=config_hash)
    print(name, flush=True)
    entries = []
    if "All" in cfg["methods"]:
        entries.append(load_or_run(checkpoint_dir / f"{name}-All.json",
                                   dict(base, method="All", K=None, selection_seed=None),
                                   data, cfg, solver, seconds, None, imported))
    for k in cfg["k_values"]:
        centers_by_method = {}
        for method in cfg["methods"]:
            if method == "All":
                continue
            shared = centers_by_method.get(CLUSTER.get(method))
            seeds = [None]
            if method == "Random":
                sequence = np.random.SeedSequence([cfg["selection_seed"], family_index, m, seed, k])
                seeds = [int(child.generate_state(1, dtype=np.uint64)[0])
                         for child in sequence.spawn(cfg["random_replicates"])]
            for selection_seed in seeds:
                suffix = "" if selection_seed is None else f"-{selection_seed}"
                entry = load_or_run(checkpoint_dir / f"{name}-k{k}-{method}{suffix}.json",
                                    dict(base, method=method, K=k, selection_seed=selection_seed),
                                    data, cfg, solver, seconds, shared, imported)
                entries.append(entry)
                if method in UNIFORM:
                    centers_by_method[method] = entry
    return entries


def run(cfg, output, *, workers=1, reuse=None, methods=None):
    requested = METHODS if methods is None else methods
    if not requested or any(name not in METHODS for name in requested):
        raise ValueError("Expected one or more registered Exp1 methods")
    # Stable ordering makes equivalent requests resumable and keeps sharing deterministic.
    cfg = dict(cfg, methods=[name for name in METHODS if name in requested])
    validate(cfg)
    if workers < 1:
        raise ValueError("--workers must be positive")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "raw"
    description = metadata(cfg)
    with (output / ".exp1-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output / "metadata.json"
        previous = json.loads(path.read_text()) if path.exists() else None
        if reuse is None and previous and previous.get("reuse_from"):
            reuse = Path(previous["reuse_from"])
        if reuse is not None:
            reuse = reuse.resolve()
            if reuse == output:
                raise ValueError("--reuse-from must be a different result directory")
            original = json.loads((reuse / "metadata.json").read_text())
            if original["config_hash"] != description["config_hash"]:
                raise ValueError("Reuse requires the same experiment configuration")
            if original["dependencies"]["numpy"] != description["dependencies"]["numpy"]:
                raise ValueError("Reuse requires the same NumPy version for instance generation")
            original_hashes = original["source_hashes"]
            if (original_hashes != description["source_hashes"]
                    and tuple(original_hashes.get(key) for key in ("experiments/exp1.py", "selection/exp1.py")) not in LEGACY_SOURCES):
                raise ValueError("Unrecognized source revision for checkpoint import")
            description["reuse_from"] = str(reuse)
            description["reused_source_hashes"] = original["source_hashes"]
        if previous is not None and previous != description:
            raise ValueError("Output belongs to a different configuration, code revision, or environment")
        save_json(path, description)
        (raw / "instances").mkdir(parents=True, exist_ok=True)
        (raw / "checkpoints").mkdir(exist_ok=True)
        jobs = [(cfg, output, reuse, description["config_hash"], index, m, seed)
                for index in range(len(cfg["families"])) for m in cfg["action_counts"]
                for seed in cfg["instance_seeds"]]
        if workers == 1:
            entries = [entry for job in jobs for entry in run_instance(job)]
        else:
            # The pool context terminates workers on interruption. Atomic files preserve finished trials.
            with multiprocessing.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
                entries = [entry for group in pool.imap(run_instance, jobs) for entry in group]
        exact = {(entry["row"]["instance_id"], entry["row"]["K"]): entry["row"]["target_regret"]
                 for entry in entries if entry["row"]["method"] == "Exact" and entry["row"]["solver_status"] == "ok"}
        for entry in entries:
            row = entry["row"]
            reference = exact.get((row["instance_id"], row["K"]))
            if reference is not None and row["solver_status"] == "ok":
                row["excess_regret_vs_exact"] = row["target_regret"] - reference
        save_csv(raw / "runs.csv", [entry["row"] for entry in entries])
        pending = raw / "distributions.tmp"
        with pending.open("w") as stream:
            for entry in entries:
                stream.write(json.dumps(entry["distribution"], allow_nan=False) + "\n")
        pending.replace(raw / "distributions.jsonl")
