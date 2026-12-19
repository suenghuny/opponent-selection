"""Win-indicator BR for Exp1 checkpoints. All selection scores remain payoff-based."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from experiments.exp1 import generate_instance, save_csv, save_json, validate_probabilities
from experiments.exp2 import MEDOIDS, digest, parallel, read
from selection.exp1 import Solver, SolverFailure, assign
from selection.static import kmedoids


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def win_response(b, policies, p, q, tol=1e-9):
    """Use the probability of a positive realized payoff, with zero receiving no credit."""
    wins = np.einsum("ij,jk->ik", (b > 0).astype(float), policies)
    train, target = (np.einsum("ij,j->i", wins, weights) for weights in (p, q))
    ties = np.flatnonzero(train.max()-train <= tol)
    action = int(ties[0])
    opponent = np.einsum("ij,j->i", policies, q)
    outcomes = np.array([opponent[mask].sum() for mask in
                         (b[action] > 0, b[action] == 0, b[action] < 0)])
    validate_probabilities(outcomes, tol)
    if (not np.isclose(target[action], outcomes[0], atol=tol, rtol=0)
            or not np.isclose(train[action], np.sum(policies[b[action] > 0]*p), atol=tol, rtol=0)):
        raise ValueError("Realized-pair win mismatch")
    chip_scores = np.einsum("ij,jk,k->i", b, policies, p)
    chip_action = int(np.flatnonzero(chip_scores.max()-chip_scores <= tol)[0])
    return dict(action=action, ties=len(ties), train_win=float(train[action]),
                payoff_action=chip_action, control_target_win=float(target[chip_action]),
                target_win=float(target[action]), target_draw=float(outcomes[1]),
                target_loss=float(outcomes[2]), target_optimum=float(target.max()),
                target_pessimistic=float(target[ties].min()), target_optimistic=float(target[ties].max()))


def checked_sources(roots):
    sources, configs, indexed, failures = [], [], defaultdict(dict), []
    for root in roots:
        meta = read(root/"metadata.json")
        cfg = meta["config"]
        design = {k: v for k, v in cfg.items() if k != "methods"}
        if fingerprint(cfg) != meta["config_hash"] or (configs and design != configs[0]):
            raise ValueError("Incompatible Exp1 configuration")
        configs.append(design)
        path = root/"raw/distributions.jsonl"
        sources.append(dict(path=str(root), metadata=digest(root/"metadata.json"), distributions=digest(path)))
        seen = set()
        with path.open() as stream:
            for line in stream:
                d = json.loads(line)
                name, method, k, seed = (d[key] for key in ("instance_id", "method", "K", "selection_seed"))
                suffix = "All" if method == "All" else f"k{k}-{method}"
                if seed is not None:
                    suffix += f"-{seed}"
                checkpoint = root/f"raw/checkpoints/{name}-{suffix}.json"
                if checkpoint in seen:
                    raise ValueError(f"Duplicate selection {checkpoint}")
                seen.add(checkpoint)
                saved = read(checkpoint)
                if (fingerprint(d) != fingerprint(saved["distribution"]) or d["config_hash"] != meta["config_hash"]
                        or any(saved["row"][key] != d[key] for key in
                               ("instance_id", "family", "m", "N", "instance_seed", "method", "K",
                                "selection_seed", "config_hash"))):
                    raise ValueError(f"Selection checkpoint mismatch {checkpoint}")
                if saved["row"]["solver_status"] != "ok":
                    failures.append(dict(instance_id=name, method=method, K=k, status=saved["row"]["solver_status"]))
                    continue
                key = method, k, seed
                if key in indexed[name]:
                    previous = indexed[name][key][0]
                    if not np.allclose(previous["weights"], d["weights"], rtol=0, atol=1e-9):
                        raise ValueError("Conflicting selections across sources")
                    continue
                indexed[name][key] = (d, digest(checkpoint))
        if seen != set((root/"raw/checkpoints").glob("*.json")):
            raise ValueError("Index and saved selection files disagree")
    return configs[0], sources, indexed, failures


def seed_list(cfg, family, m, seed, k):
    stream = np.random.SeedSequence([cfg["selection_seed"], cfg["families"].index(family), m, seed, k])
    return [int(child.generate_state(1, dtype=np.uint64)[0]) for child in stream.spawn(cfg["random_replicates"])]


def instance(job):
    roots, output, cfg, name, family, m, seed, saved, complete = job
    paths = [root/f"raw/instances/{name}.npz" for root in roots]
    original = generate_instance(family, m, seed, cfg)
    # Historical Exp1 did not store hashes. Verify contents independently before pinning files.
    for path in paths:
        with np.load(path) as archive:
            data = {key: archive[key] for key in ("B", "P", "A", "C", "target_weights", "distances")}
            if int(archive["instance_seed"]) != seed or any(not np.array_equal(x, original[key])
                                                            for key, x in data.items()):
                raise ValueError(f"Instance mismatch {name}")
    pool_hash = digest(paths[0])
    q = data["target_weights"]
    n = len(q)
    tol = cfg["payoff_tolerance"]
    generated, rows, failures = [], [], []
    if ("All", None, None) not in saved:
        saved["All", None, None] = (dict(weights=q.tolist(), selected_ids=list(range(n))), None)
    if complete:
        for k in cfg["k_values"]:
            for rnd in seed_list(cfg, family, m, seed, k):
                if ("Random", k, rnd) not in saved:
                    ids = np.sort(np.random.default_rng(rnd).choice(n, k, replace=False))
                    weights = np.zeros(n)
                    weights[ids] = 1/k
                    saved["Random", k, rnd] = (dict(selected_ids=ids.tolist(), weights=weights.tolist()), None)
            if (MEDOIDS, k, None) not in saved:
                solver = Solver(cfg["solver_feasibility_tolerance"], cfg["solver_time_limit_seconds"])
                try:
                    ids = kmedoids(data["distances"], k, q, solver)
                except SolverFailure as error:
                    failures.append(dict(instance_id=name, method=MEDOIDS, K=k,
                                         status=str(error.status), reason=str(error)))
                    continue
                nearest = assign(data["distances"], ids)
                weights = np.bincount(nearest, weights=q, minlength=n)
                saved[MEDOIDS, k, None] = (dict(selected_ids=ids.tolist(), weights=weights.tolist()), None)
    for (method, k, rnd), (d, checkpoint_hash) in saved.items():
        budget = n if method == "All" else k
        p = np.asarray(d["weights"], dtype=float)
        validate_probabilities(p, tol)
        if (p.shape != q.shape or np.count_nonzero(p > tol) > budget or min(p) < -tol
                or (method == "All" and not np.array_equal(p, q))
                or (method != "All" and k not in cfg["k_values"])
                or (method == "Random" and rnd not in seed_list(cfg, family, m, seed, k))):
            raise ValueError(f"Invalid selection {name} {method}")
        if checkpoint_hash:
            if (d["instance_seed"] != seed or d["family"] != family or d["m"] != m or d["N"] != n
                    or not set(np.flatnonzero(p > tol)) <= set(d["selected_ids"])):
                raise ValueError(f"Invalid frozen identity or support {name} {method}")
            for field, w in (("training_scores", p), ("target_scores", q)):
                if not np.allclose(d[field], np.einsum("ij,j->i", data["A"], w), atol=tol, rtol=0):
                    raise ValueError(f"Probe scores do not match {name} {method}")
        selection = dict(pool_hash=pool_hash, method=method, K=budget, selection_seed=rnd,
                         selected_ids=d["selected_ids"], weights=d["weights"])
        if not checkpoint_hash:
            generated.append(selection)
        response = win_response(data["B"], data["P"], p, q, tol)
        if checkpoint_hash and response["payoff_action"] != d["ordinary_action"]:
            raise ValueError(f"Historical expected-payoff response mismatch {name} {method}")
        rows.append(dict(pool=name, family=family, m=m, N=n, instance_seed=seed, method=method,
                         K=budget, selection_seed=rnd, pool_hash=pool_hash, selection_hash=fingerprint(selection),
                         checkpoint_hash=checkpoint_hash, selection_source="saved" if checkpoint_hash else "constructed",
                         selection_objective="expected_payoff", training_objective="win_probability",
                         **response))
    save_json(output/"constructed"/f"{name}.json", generated)
    return rows, failures


def run(base, output, supplement=None, complete=False, workers=1):
    roots = [base]+([supplement] if supplement else [])
    if (workers < 1 or any(output.resolve().is_relative_to(root.resolve()) for root in roots)
            or (output.exists() and any(output.iterdir()))):
        raise ValueError("Use positive workers and a fresh, separate directory")
    cfg, sources, indexed, failures = checked_sources(roots)
    jobs = []
    for family in cfg["families"]:
        for m in cfg["action_counts"]:
            for seed in cfg["instance_seeds"]:
                name = f"{family}-m{m}-n{cfg['population_size']}-seed{seed}"
                jobs.append((roots, output, cfg, name, family, m, seed, indexed.pop(name), complete))
    if indexed:
        raise ValueError("Unexpected Exp1 instances")
    (output/"constructed").mkdir(parents=True)
    rows = []
    for batch, errors in parallel(instance, jobs, workers):
        failures.extend(errors)
        rows.extend(batch)
    save_csv(output/"runs.csv", rows)
    save_json(output/"metadata.json", dict(config=cfg, sources=sources, optimizer="matrix_br",
              selection_objective="expected_payoff", training_objective="win_probability",
              complete_baselines=complete, source_hash=digest(Path(__file__)), failures=failures,
              runs_hash=digest(output/"runs.csv")))
    print(f"Saved {len(rows)} responses, {len(failures)} selection failures")
