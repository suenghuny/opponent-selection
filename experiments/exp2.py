"""Leduc pool creation, exact matrix generation and matched GP runs."""
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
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

from experiments.exp1 import save_csv, save_json
from games.leduc import leduc
from gp.evolution import evolve
from population.leduc import generate, matrix, specifications
from selection.exp1 import (PB_GREEDY, PGDM, Solver, SolverFailure, assign,
                            pgdm_greedy, problem_based_greedy)
from selection.static import kmedoids, payoff_distance

MEDOIDS = "K-medoids-cluster-mass"
REDUCED = ("Random", MEDOIDS, PB_GREEDY, PGDM)
MATRIX_METHODS = (MEDOIDS, PB_GREEDY, PGDM)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def archive(path, **arrays):
    pending = path.with_suffix(".tmp.npz")
    np.savez_compressed(pending, **arrays)
    pending.replace(path)


def validate(cfg):
    if (cfg["pools"] < 1 or cfg["population"] < cfg["tournament"] or cfg["tournament"] < 2
            or not 1 <= cfg["elites"] < cfg["population"] or cfg["max_depth"] < 4
            or not 0 <= cfg["crossover"] <= 1 or cfg["generations"] < 0
            or cfg["diagnostic_interval"] < 1 or len(cfg["iterations"]) != 4
            or min(cfg["iterations"]) < 1 or len(cfg["epsilon"]) != 5
            or not all(0 <= e <= 1 for e in cfg["epsilon"]) or cfg["solver_time_limit_seconds"] <= 0):
        raise ValueError("Invalid pool or GP parameters")
    for key in ("seeds", "k_values"):
        values = cfg[key]
        if not values or len(values) != len(set(values)) or not all(type(x) is int and x >= 0 for x in values):
            raise ValueError(f"Invalid {key}")
    if not all(1 <= k <= 40 for k in cfg["k_values"]):
        raise ValueError("Expected K between 1 and 40")


def metadata(cfg):
    repo = Path(__file__).resolve().parents[1]
    files = ["main.py", "experiments/exp2.py", "experiments/exp1.py", "games/spiel.py",
             "games/leduc.py", "population/leduc.py", "selection/exp1.py", "selection/static.py",
             "gp/trees.py", "gp/policy.py", "gp/evolution.py"]
    revision = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    return dict(config=cfg, config_hash=sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
                source_hashes={f: digest(repo/f) for f in files}, revision=revision,
                python=platform.python_version(), platform=platform.platform(), cpu_count=os.cpu_count(),
                versions={k: version(k) for k in ("numpy", "scipy", "open-spiel", "matplotlib")})


def parallel(function, jobs, workers):
    if workers == 1 or len(jobs) < 2:
        return list(map(function, jobs))
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(function, jobs))


def load_pool(folder):
    path = folder/"pool.npz"
    info = read(folder/"pool.json")
    if digest(path) != info["pool_hash"]:
        raise ValueError("Pool hash mismatch")
    with np.load(path) as saved:
        if saved["keys"].tolist() != leduc().keys or saved["tables"].shape != (40, len(leduc().keys), 3):
            raise ValueError("Pool information sets mismatch")
        tables = saved["tables"]
    for table in tables:
        leduc().validate(table)
    return tables, info


def create_pool(folder, pool, cfg, workers):
    if (folder/"pool.json").exists():
        load_pool(folder)
        return
    path = folder/"pool.npz"
    if path.exists() or any(folder.glob("matrix.*")) or (folder/"runs").exists():
        raise ValueError("Incomplete pool metadata. Inspect artifacts before regenerating.")
    started = perf_counter()
    items = parallel(generate, list(specifications(pool, cfg)), workers)
    archive(path, keys=leduc().keys, tables=np.stack([x[0] for x in items]))
    save_json(folder/"pool.json", dict(pool=pool, entries=[x[1] for x in items],
                                      pool_hash=digest(path), pool_seconds=perf_counter()-started))


def load_matrix(folder, pool_hash):
    info = read(folder/"matrix.json")
    path = folder/"matrix.npz"
    if info["pool_hash"] != pool_hash or digest(path) != info["matrix_hash"]:
        raise ValueError("Matrix or pool hash mismatch")
    with np.load(path) as saved:
        return saved["A"], info


def create_matrix(folder):
    tables, pool = load_pool(folder)
    if (folder/"matrix.json").exists():
        load_matrix(folder, pool["pool_hash"])
        return
    a, distances, info = matrix(tables)
    path = folder/"matrix.npz"
    archive(path, A=a, distances=distances)
    info.update(pool_hash=pool["pool_hash"], matrix_hash=digest(path))
    save_json(folder/"matrix.json", info)
    print(folder.name, "duplicates", info["duplicates"], "rank", info["effective_rank"],
          "profile distances", info["distance_quantiles"], "strength range",
          min(info["strength"]), max(info["strength"]), "matrix seconds", info["matrix_seconds"])


def reduce_opponents(a, method, k, pool, seed, cfg):
    started = perf_counter()
    solver = Solver(1e-9, cfg["solver_time_limit_seconds"])
    n = len(a)
    q = np.full(n, 1/n)
    result = dict(method=method, K=k, pool=pool, selection_seed=seed)
    try:
        if method == "All":
            ids, p, value = np.arange(n), q, None
        elif method == "Random":
            stream = [cfg["selection_seed"], pool, seed]
            ids = np.random.default_rng(stream).permutation(n)[:k]
            p = np.zeros(n)
            p[ids] = 1/k
            value = None
        elif method == MEDOIDS:
            d = payoff_distance(a)
            # Some Accelerate builds signal spurious matmul flags. Verify the
            # resulting finite objective independently without BLAS below.
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                ids = kmedoids(d, k, q, solver)
            nearest = assign(d, ids)
            p = np.bincount(nearest, weights=q, minlength=n)
            value = float(d[np.arange(n), nearest].mean())
            result["assignments"] = nearest.tolist()
        else:
            selector = {PGDM: pgdm_greedy, PB_GREEDY: problem_based_greedy}[method]
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                solution = selector(a, q, k, solver)
            ids, p, value = solution.support, solution.probabilities, solution.objective
            residual = np.einsum("ij,j->i", a, p-q)
            check = np.ptp(residual) if method == PGDM else np.max(np.abs(residual))
            if not np.isfinite(value) or abs(value-check) > 1e-9:
                raise SolverFailure(method, "residual", "Objective failed independent validation")
            result.update(solution.metadata, objective_history=solution.history)
        if (len(set(ids)) != k or not np.isfinite(p).all() or min(p) < 0 or abs(p.sum()-1) > 1e-9
                or not set(np.flatnonzero(p)) <= set(ids)):
            raise ValueError("Invalid selection")
        result.update(status="ok", selected_ids=ids.tolist(), weights=p.tolist(),
                      support_size=int(np.count_nonzero(p)), objective=value)
    except SolverFailure as error:
        result.update(status=str(error.status), failure=str(error), diagnostics=error.diagnostics)
    result.update(selection_seconds=perf_counter()-started, calls_seconds=solver.timings,
                  mip_records=solver.mip_records)
    return result


def tuples(value):
    return tuple(map(tuples, value)) if isinstance(value, list) else value


def restore(state):
    state["population"] = list(tuples(state["population"]))
    state["champion"] = tuples(state["champion"])
    state["cache"] = {tuples(ind): value for ind, value in state["cache"]}
    return state


@lru_cache(maxsize=1)
def fixed_coefficients(folder, pool_hash):
    tables, info = load_pool(folder)
    if info["pool_hash"] != pool_hash:
        raise ValueError("Pool changed during execution")
    return leduc().coefficients(tables)[1]


def train(job):
    folder, selection, identity, cfg, optimum = job
    run = folder/"runs"/f"{identity['method']}-k{identity['K']}-s{identity['seed']}"
    run.mkdir(parents=True, exist_ok=True)
    final = run/"result.json"
    progress = run/"progress.json"
    if final.exists():
        entry = read(final)
        if any(entry.get(key) != value for key, value in identity.items()):
            raise ValueError("Run identity mismatch")
        return entry
    state = None
    if progress.exists():
        saved = read(progress)
        if saved["identity"] != identity:
            raise ValueError("Checkpoint identity mismatch")
        state = restore(saved["state"])

    def checkpoint(current):
        gen = len(current["history"])-1
        if gen % cfg["diagnostic_interval"] and gen != cfg["generations"]:
            return
        serial = dict(current, cache=list(current["cache"].items()))
        save_json(progress, dict(identity=identity, state=serial))

    row = dict(identity, selection_seconds=selection["selection_seconds"],
               amortized_selection_seconds=selection["selection_seconds"] / selection["uses"])
    if selection["status"] != "ok":
        row.update(status="selection_failed", failure=selection["failure"])
    else:
        try:
            started = perf_counter()
            coeff = fixed_coefficients(folder, identity["pool_hash"])
            row["evaluator_setup_seconds"] = perf_counter()-started
            result, state = evolve(leduc(), coeff, np.array(selection["weights"]), identity["gp_seed"],
                                   cfg, optimum, state, checkpoint)
            for item in state["history"]:
                item.update(identity, total_payoff_evals=identity["matrix_payoff_evals"]+item["training_payoff_evals"])
            save_json(run/"champions.json", state["champions"])
            save_json(run/"generations.json", state["history"])
            save_csv(run/"generations.csv", state["history"])
            row.update(result, status="ok", support_size=selection["support_size"],
                       total_payoff_evals=identity["matrix_payoff_evals"]+result["training_payoff_evals"])
        except (ValueError, ArithmeticError, RuntimeError) as error:
            row.update(status="training_failed", failure=str(error))
    save_json(final, row)
    return row


def prepare(folder, pool, cfg, fingerprint):
    _, pool_info = load_pool(folder)
    a, info = load_matrix(folder, pool_info["pool_hash"])
    jobs = []
    for method, k in [("All", 40)] + [(m, k) for k in cfg["k_values"] for m in REDUCED]:
        for seed in cfg["seeds"]:
            rnd = seed if method == "Random" else None
            path = folder/f"selection-{method}-k{k}-s{rnd}.json"
            if not path.exists():
                result = reduce_opponents(a, method, k, pool, rnd, cfg)
                result.update(matrix_hash=info["matrix_hash"], uses=1 if rnd is not None else len(cfg["seeds"]))
                save_json(path, result)
            selection = read(path)
            if selection["matrix_hash"] != info["matrix_hash"]:
                raise ValueError("Stale selection")
            needs = method in MATRIX_METHODS
            identity = dict(pool=pool, method=method, K=k, seed=seed, gp_seed=pool*2**32+seed,
                            fingerprint=fingerprint, pool_hash=pool_info["pool_hash"], selection_hash=digest(path),
                            matrix_seconds=info["matrix_seconds"] if needs else 0.,
                            matrix_payoff_evals=info["matrix_payoff_evals"] if needs else 0)
            jobs.append((folder, selection, identity, cfg, info["optimum"]))
    return jobs


def execute(command, cfg, output, workers):
    validate(cfg)
    if workers < 1:
        raise ValueError("Expected positive worker count")
    output.mkdir(parents=True, exist_ok=True)
    with (output/".exp2-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = output/"metadata.json"
        description = metadata(cfg)
        if path.exists():
            if read(path) != description:
                raise ValueError("Configuration, code or environment mismatch")
        elif command == "exp2-pool" and not any(output.glob("pool-*")):
            save_json(path, description)
        else:
            raise ValueError("Create pools first in a fresh directory")
        folders = [output/f"pool-{i}" for i in range(cfg["pools"])]
        manifest = output/"pools.json"
        if manifest.exists():
            for folder, expected in zip(folders, read(manifest), strict=True):
                if digest(folder/"pool.npz") != expected["pool"] or digest(folder/"pool.json") != expected["metadata"]:
                    raise ValueError("Pool manifest mismatch")
        elif command != "exp2-pool":
            raise ValueError("Complete exp2-pool first")
        if command == "exp2-pool":
            for i, folder in enumerate(folders):
                folder.mkdir(exist_ok=True)
                create_pool(folder, i, cfg, workers)
            save_json(manifest, [dict(pool=digest(f/"pool.npz"), metadata=digest(f/"pool.json"))
                                 for f in folders])
        elif command == "exp2-matrix":
            parallel(create_matrix, folders, workers)
        else:
            jobs = [job for i, folder in enumerate(folders) for job in prepare(folder, i, cfg, digest(path))]
            rows = parallel(train, jobs, workers)
            save_csv(output/"runs.csv", rows)
            print("Completed", sum(r["status"] == "ok" for r in rows), "of", len(rows))
