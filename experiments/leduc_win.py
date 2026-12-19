"""Win-rate optimization on immutable payoff-based Exp2 distributions."""
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from evaluation.exp2_exact_br import distribution, inputs, optimal_policies
from experiments.exp1 import save_csv, save_json
from experiments.exp2 import digest, load_matrix, load_pool, parallel, read
from games.leduc import leduc
from games.win_tree import WinTree
from gp.evolution import evolve
from gp.policy import probabilities

OBJECTIVES = dict(selection_objective="expected_payoff", training_objective="win_probability")
TOL = 1e-9


def check(actual, expected):
    if not np.allclose(actual, expected, atol=TOL, rtol=0):
        raise ValueError(f"Win probability mismatch {actual} vs {expected}")


def outcomes(game, reaches, policy, p, q):
    by_opponent = game.outcomes(game.realization(policy), reaches)[:, :, :3]
    if not np.isfinite(by_opponent).all() or by_opponent.min() < 0 or by_opponent.max() > 1+TOL:
        raise ValueError("Invalid win/draw/loss")
    check(by_opponent.sum(axis=2), 1.)
    train, target = (np.einsum("i,ijk->jk", w, by_opponent) for w in (p, q))
    return dict(train_win=float(train[:, 0].mean()), target_win=float(target[:, 0].mean()),
                target_draw=float(target[:, 1].mean()), target_loss=float(target[:, 2].mean()),
                **{f"{label}_seat{seat}": float(values[seat, 0])
                   for label, values in (("train", train), ("target", target)) for seat in (0, 1)})


def solve(game, tree, tables, reaches, coeff, p, q):
    primary, target = (np.einsum("ij,j->i", coeff, w) for w in (p, q))
    policies = optimal_policies(game, primary, target)
    row = outcomes(game, reaches, policies[0], p, q)
    errors = []
    for seat in (0, 1):
        for label, value in (("train", tree.value(tables, p, seat)),
                             ("target", tree.value(tables, q, seat, policies[0]))):
            check(row[f"{label}_seat{seat}"], value)
            errors.append(abs(row[f"{label}_seat{seat}"]-value))
    for label, policy in zip(("default", "pessimistic", "optimistic"), policies):
        reach = game.realization(policy)
        check(float(reach @ primary), row["train_win"])
        row["target_"+label] = float(reach @ target)
    check(row.pop("target_default"), row["target_win"])
    if not row["target_pessimistic"]-TOL <= row["target_win"] <= row["target_optimistic"]+TOL:
        raise ValueError("Invalid tie bounds")
    return dict(row, tree_error=max(errors), actions=policies[0].argmax(axis=1).tolist())


def selections(base, groups):
    for (root, pool, method, k, seed), gp in groups.items():
        folder = root/f"pool-{pool}"
        file = folder/f"selection-{method}-k{k}-s{seed}.json"
        matrix_hash = read(folder/"matrix.json")["matrix_hash"]
        p = distribution(read(file), (pool, method, k, seed), matrix_hash)
        identity = dict(pool=pool, method=method, K=k, selection_seed=seed,
                        fingerprint=gp[0]["fingerprint"], pool_hash=gp[0]["pool_hash"],
                        matrix_hash=matrix_hash, selection_hash=digest(file),
                        support_size=int(np.count_nonzero(p)), **OBJECTIVES)
        if any(r["selection_hash"] != identity["selection_hash"] for r in gp):
            raise ValueError("Selection changed")
        yield identity, p, gp


def exact(base, cfg, groups, output):
    game = leduc()
    tree = WinTree(game)
    q = np.full(40, 1/40)
    rows = []
    frozen = list(selections(base, groups))
    for pool in range(cfg["pools"]):
        tables, info = load_pool(base/f"pool-{pool}")
        reaches, coeff = game.win_coefficients(tables)
        optimum = solve(game, tree, tables, reaches, coeff, q, q)
        for identity, p, _ in frozen:
            if identity["pool"] != pool:
                continue
            result = optimum.copy() if identity["method"] == "All" else solve(game, tree, tables, reaches, coeff, p, q)
            if result["target_optimistic"] > optimum["target_win"]+TOL:
                raise ValueError("Win optimum exceeded")
            save_json(output/(identity["selection_hash"]+".json"), dict(identity, **result))
            result.pop("actions")
            rows.append(dict(identity, **result, target_optimum=optimum["target_win"]))
        print(f"Validated pool {pool}, {len(rows)} responses", flush=True)
    return rows


@lru_cache(maxsize=3)
def win_data(folder, pool_hash, objective):
    tables, info = load_pool(folder)
    if objective != "win_probability" or info["pool_hash"] != pool_hash:
        raise ValueError("Objective or pool mismatch")
    return leduc().win_coefficients(tables)


def train(job):
    base, output, cfg, identity, p, optimum, initial_hash = job
    path = output/f"pool-{identity['pool']}-{identity['method']}-k{identity['K']}-s{identity['seed']}.json"
    if path.exists():
        stored = read(path)
        if stored["identity"] != identity or stored["initial_hash"] != initial_hash:
            raise ValueError("Cached run mismatch")
        return stored["row"]
    game = leduc()
    reaches, coeff = win_data(base/f"pool-{identity['pool']}", identity["pool_hash"], identity["training_objective"])
    result, state = evolve(game, coeff, p, identity["gp_seed"], cfg, optimum)
    if result["initial_hash"] != initial_hash:
        raise ValueError("Initial population mismatch")
    row = dict(identity, train_fitness=result["train_fitness"], target_optimum=optimum,
               training_seconds=result["training_seconds"], generation=result["generation"])
    for mode in ("soft", "hard"):
        policy = probabilities(state["champion"], game, mode == "hard")
        values = outcomes(game, reaches, policy, p, np.full(40, 1/40))
        check(values["target_win"], result["target_payoff_"+mode])
        if mode == "soft":
            check(values["train_win"], result["train_fitness"])
        row.update({k+"_"+mode: v for k, v in values.items()})
    save_json(path, dict(identity=identity, initial_hash=initial_hash, row=row, champion=state["champion"],
                         train_history=[x["train_fitness"] for x in state["history"]]))
    return row


def run(base, additional, output, reference=None, workers=1):
    if workers < 1:
        raise ValueError("Expected positive workers")
    roots = [base] + ([additional] if additional else [])
    if any(output.resolve().is_relative_to(x.resolve()) for x in roots+([reference] if reference else [])):
        raise ValueError("Use separate output directories")
    cfg, groups = inputs(base, additional)
    repo = Path(__file__).resolve().parents[1]
    sources = ["games/leduc.py", "games/win_tree.py", "evaluation/exp2_exact_br.py",
               "experiments/leduc_win.py", "gp/evolution.py", "gp/trees.py", "gp/policy.py"]
    meta = dict(**OBJECTIVES, config=cfg, fingerprints=[digest(x/"metadata.json") for x in roots],
                indices=[digest(x/"runs.csv") for x in roots], sources={x: digest(repo/x) for x in sources})
    if reference:
        expected = read(reference/"metadata.json")
        records = read(reference/"responses.json")
        if (expected != dict(meta, optimizer="exact_br", responses_hash=digest(reference/"responses.json"))
                or len(records) != len(groups)):
            raise ValueError("Incompatible win BR reference")
        meta.update(optimizer="gp", reference=digest(reference/"metadata.json"))
    else:
        meta.update(optimizer="exact_br")
    output.mkdir(parents=True, exist_ok=True)
    manifest = output/"metadata.json"
    if any(output.iterdir()) and (not reference or not manifest.exists() or read(manifest) != meta):
        raise ValueError("Use a fresh directory or a matching GP cache")
    if reference:
        jobs = []
        for identity, p, gp in selections(base, groups):
            br = records[identity["selection_hash"]]
            if any(br[key] != value for key, value in identity.items()) or br["tree_error"] > TOL:
                raise ValueError("Unvalidated BR")
            for r in gp:
                key = dict(identity, seed=r["seed"], gp_seed=r["gp_seed"], exact_target_win=br["target_win"])
                jobs.append((base, output, cfg, key, p, br["target_optimum"], r["initial_hash"]))
        save_json(manifest, meta)
        rows = parallel(train, jobs, workers)
    else:
        rows = exact(base, cfg, groups, output)
        save_json(output/"responses.json", {r["selection_hash"]: r for r in rows})
        meta["responses_hash"] = digest(output/"responses.json")
        save_json(manifest, meta)
    save_csv(output/"runs.csv", rows)
    print(f"Saved {len(rows)} {meta['optimizer']} runs", flush=True)
