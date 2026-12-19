"""Generate the independent Leduc panel without loading any friendly policies."""
from importlib.metadata import version
from pathlib import Path
import subprocess

import numpy as np
import pyspiel

from evaluation.exp2_exact_br import optimal_policies
from experiments.exp1 import save_json
from experiments.exp1_artifacts import fingerprint
from experiments.exp2 import archive, digest, load_pool, parallel, read
from experiments.payoff_freeze import array_hash, fresh
from games.leduc import leduc

FAMILIES = ("Vanilla CFR", "CFR+", "NFSP", "Random Behavioral", "Rule-based", "Best Response")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def training(frozen, base):
    meta = read(frozen/"metadata.json")
    stamp = meta.pop("fingerprint")
    require(fingerprint(meta) == stamp and meta["game"] == "leduc"
            and meta["training_objective"] == "expected_chips"
            and digest(base/"metadata.json") == meta["sources"][0]["metadata"], "Wrong Leduc training archive")
    tables = []
    for entry in meta["instances"]:
        name = entry["name"]
        path = frozen/f"{name}.json"
        require(digest(path) == entry["manifest"], "Changed training manifest")
        info = read(path)["training"]
        pool, source = load_pool(base/name)
        require(source["pool_hash"] == info["pool_hash"] and list(map(array_hash, pool)) == info["opponents"],
                f"Training pool mismatch {name}")
        tables.extend(pool)
    return stamp, np.stack(tables)


def random_table(game, seed, alpha):
    rng = np.random.default_rng(seed)
    table = np.zeros_like(game.uniform)
    for row, legal in zip(table, game.mask):
        row[legal] = rng.dirichlet(np.full(legal.sum(), alpha))
    return table


def rule(game, aggression, bluff, call, fold):
    private, public, visible, pair = game.x[:4]
    pressure = game.x[6]+game.x[7]+game.x[11]
    strength = np.where(pair, 1., .1+.55*private+.13*visible*(private-public))
    weights = np.stack([fold*(1-strength)*(1+pressure),
                        call*(.35+strength), aggression*(strength**2+bluff*(1-strength))/(1+pressure)], axis=1)
    weights *= game.mask
    return weights/weights.sum(axis=1, keepdims=True)


def cfr(game, family, stages):
    solver = (pyspiel.CFRSolver if family == "Vanilla CFR" else pyspiel.CFRPlusSolver)(game.game)
    results = []
    for iteration in range(1, max(stages)+1):
        solver.evaluate_and_update_policy()
        if iteration in stages:
            avg = solver.average_policy()
            rows = [avg.action_probabilities(s) for s in game.states]
            table = np.array([[row.get(a, 0.) for a in range(3)] for row in rows])
            game.validate(table)
            results.append((table, dict(family=family, iterations=iteration, shift="related algorithm")))
    return results


def generate_one(job):
    family, i, seed, settings = job
    game = leduc()
    spec = dict(family=family, seed=seed)
    if family == "NFSP":
        from population.leduc_nfsp import train
        spec["episodes"] = settings["episodes"][i % len(settings["episodes"])]
        table, spec["updates"] = train(game, settings, seed, spec["episodes"])
    elif family == "Rule-based":
        rng = np.random.default_rng(seed)
        spec["parameters"] = {k: float(rng.uniform(*v)) for k, v in settings["ranges"].items()}
        table = rule(game, **spec["parameters"])
    else:
        spec["alpha"] = settings["alphas"][i % len(settings["alphas"])]
        table = random_table(game, seed, spec["alpha"])
        if family == "Best Response":
            spec["reference_hash"] = array_hash(table)
            _, coeff = game.coefficients([table])
            response = optimal_policies(game, coeff[:, 0], coeff[:, 0])[0]
            optimum = game.best_response([table], np.ones(1)).mean()
            require(abs(np.einsum("i,i->", game.realization(response), coeff[:, 0])-optimum) < 1e-9, "Invalid BR")
            table = response
    game.validate(table)
    return table, spec


def distinct(tables, original, tol):
    game = leduc()
    for i, table in enumerate(tables):
        game.validate(table)
        for group, others in (("training", original), ("OOD", tables[:i])):
            if len(others) and np.any(np.max(abs(others-table), axis=(1, 2)) <= tol):
                raise ValueError(f"OOD opponent {i} duplicates a {group} policy. Population rejected.")


def validate_panel(tables, entries, original, cfg):
    require([r["family"] for r in entries] == [f for f in FAMILIES for _ in range(20)]
            and len(tables) == 120 and [r["id"] for r in entries] == list(range(120))
            and list(map(array_hash, tables)) == [r["policy_hash"] for r in entries], "Invalid OOD panel")
    distinct(tables, original, cfg["policy_tolerance"])


def generate(frozen, config, output, seed, workers, base, replicate=0):
    cfg = read(config)
    settings = cfg["families"]
    require(set(settings) == set(FAMILIES) and all(s["count"] == 20 for s in settings.values())
            and workers > 0 and seed >= 0, "Invalid population design")
    require(replicate >= 0 and cfg["cfr_replicate_stride"] > 0, "Invalid replicate")
    require(0 <= cfg["policy_tolerance"] <= 1e-10 and 0 < cfg["payoff_tolerance"] <= 1e-9
            and 0 <= cfg["tie_tolerance"] <= 1e-9, "Invalid numerical tolerances")
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise RuntimeError("NFSP requires a working PyTorch installation. No substitute will be used.") from exc
    stamp, original = training(frozen, base)
    with fresh(output, [frozen, base]) as folder:
        game = leduc()
        results = []
        for family in FAMILIES[:2]:
            stages = settings[family]["iterations"]
            require(len(set(stages)) == len(stages) == 20 and min(stages) >= 2, "Invalid CFR stages")
            offset = cfg["cfr_replicate_stride"]*replicate
            results.extend(cfr(game, family, [s+offset for s in stages]))
        jobs = [(family, i, int(np.random.SeedSequence([seed, j, i]).generate_state(1)[0]), settings[family])
                for j, family in enumerate(FAMILIES) if j >= 2 for i in range(20)]
        require(len({job[2] for job in jobs}) == len(jobs), "Seed collision")
        results.extend(parallel(generate_one, jobs, workers))
        tables = np.stack([t for t, _ in results])
        entries = [dict(spec, id=i, policy_hash=array_hash(t)) for i, (t, spec) in enumerate(results)]
        validate_panel(tables, entries, original, cfg)
        data = folder/"ood_population.npz"
        archive(data, keys=game.keys, tables=tables)
        manifest = dict(config=cfg, seed=seed, replicate=replicate, training_fingerprint=stamp, entries=entries,
                        population_hash=fingerprint(entries), archive=digest(data), revision=revision(),
                        code={p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("leduc_nfsp.py"))},
                        versions={p: version(p) for p in ("numpy", "torch", "open-spiel")})
        save_json(folder/"ood_population.json", dict(manifest, fingerprint=fingerprint(manifest)))
    print(f"Frozen {len(entries)} OOD opponents in {output}")


def load_panel(folder, original, stamp):
    manifest = read(folder/"ood_population.json")
    seal = manifest.pop("fingerprint")
    path = folder/"ood_population.npz"
    require(fingerprint(manifest) == seal and digest(path) == manifest["archive"]
            and manifest["population_hash"] == fingerprint(manifest["entries"])
            and manifest["training_fingerprint"] == stamp, "Population fingerprint mismatch")
    with np.load(path) as data:
        require(data["keys"].tolist() == leduc().keys, "Wrong information sets")
        tables = data["tables"]
    validate_panel(tables, manifest["entries"], original, manifest["config"])
    return manifest, tables
