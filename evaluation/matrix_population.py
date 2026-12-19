"""Read-only population evaluation for the archived 90-game Exp1 design."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
import subprocess

import numpy as np

from evaluation.payoff_holdout import read_snapshot
from experiments.exp1 import save_csv, save_json, validate_probabilities
from experiments.exp1_artifacts import checked_sources, seed_list
from experiments.exp2 import REDUCED, PGDM, digest, read
from experiments.payoff_freeze import array_hash, fresh

# Reviewed experiments/exp1.py revisions. Both draw each stratum with
# rng.dirichlet(np.full(m, alpha), size=count), with no postprocessing.
SYMMETRIC = {
    "01c02216b0210620086d9158ecb78af9bc3c82c79fe1c38fdd95cd827b941321",
    "a6789e12583eaa78c6ee81ae1b99ab6ec4f4ffa60992599b49e179178b8ebb32",
}
FAMILIES = ("random", "low-rank", "cyclic")
SIZES = (4, 10, 50)
BUDGETS = (1, 3, 5, 7, 10, 35)
OPTIMIZERS = ("exact_br", "gp_soft")
METHODS = (*REDUCED, "All")
TOL = 1e-9
DIAGNOSTICS = ("E_train", "E_population", "E_payoff", "E_population_payoff")
METRICS = ("train_payoff", "population_payoff", "oracle", "population_regret",
           "gap", "absolute_gap", *DIAGNOSTICS)
GROUP = ("optimizer", "method", "K")
LEVELS = {"summary": (), "family_summary": ("family",), "size_summary": ("m",),
          "family_size_summary": ("family", "m")}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify_generator(cfg, source):
    alpha, counts = cfg["concentrations"], cfg["policy_counts"]
    require(source["source_hashes"].get("experiments/exp1.py") in SYMMETRIC
            and len(alpha) == len(counts) and sum(counts) == cfg["population_size"]
            and all(type(x) is int and x > 0 for x in counts)
            and all(type(x) in (int, float) and np.isfinite(x) and x > 0 for x in alpha),
            "Cannot verify symmetric Dirichlet generator or strata for this archive")


def design(cfg):
    require(tuple(cfg["families"]) == FAMILIES and tuple(cfg["action_counts"]) == SIZES
            and tuple(cfg["k_values"]) == BUDGETS and cfg["population_size"] == 35
            and len(set(cfg["instance_seeds"])) == len(cfg["instance_seeds"]) == 10
            and cfg["random_replicates"] == 10, "Unexpected matrix experiment design")
    return {f"{f}-m{m}-n35-seed{s}": (f, m, s)
            for f, m, s in product(FAMILIES, SIZES, cfg["instance_seeds"])}


def expected(cfg, family, m, seed):
    keys = {("All", 35, None)}
    for method, k in product(REDUCED, BUDGETS):
        seeds = seed_list(cfg, family, m, seed, k) if method == "Random" else [None]
        keys.update((method, k, rnd) for rnd in seeds)
    return keys


def policy_vector(raw, m, optimizer):
    a = np.asarray(raw)
    if a.ndim == 0:
        require(optimizer == "exact_br" and a.dtype.kind in "iu" and 0 <= int(a) < m,
                "Invalid discrete policy")
        a = np.eye(m)[int(a)]
    require(a.shape == (m,), "Invalid action dimension")
    validate_probabilities(a, TOL)
    if optimizer == "exact_br":
        require(np.array_equal(a, np.eye(m)[a.argmax()]), "Expected one-hot BR")
    return a


def errors(b, selected, train, mu):
    def discrepancy(ref):
        delta = selected-ref
        return float(np.linalg.norm(delta)), float(np.max(abs(b @ delta)))
    et, ep = discrepancy(train)
    eu, eb = discrepancy(mu)
    return dict(E_train=et, E_population=eu, E_payoff=ep, E_population_payoff=eb)


def performance(a, b, selected, population_values, saved):
    train = float(a @ (b @ selected))
    require(abs(saved-train) <= TOL, "Training payoff mismatch")
    value, oracle = float(a @ population_values), float(population_values.max())
    require(value <= oracle+TOL, "Population payoff exceeds oracle")
    return dict(train_payoff=train, population_payoff=value, oracle=oracle,
                population_regret=max(0., oracle-value), gap=train-value, absolute_gap=abs(train-value))


def instance(snapshot, identity, cfg, roots, index):
    name, item, path = snapshot
    family, m, seed = identity
    info = item["training"]
    require((info["family"], info["m"], info["instance_seed"]) == identity, "Wrong instance")
    files = [root/f"raw/instances/{name}.npz" for root in roots]
    require(digest(files[0]) == info["pool_hash"], "Training archive changed")
    with np.load(files[0]) as data:
        b, pool, q = (data[key] for key in ("B", "P", "target_weights"))
    for file in files[1:]:
        with np.load(file) as data:
            require(all(np.array_equal(data[key], x) for key, x in
                        zip(("B", "P", "target_weights"), (b, pool, q))), "Inconsistent archives")
    with np.load(path) as data:
        require(np.array_equal(b, data["B"]), "Frozen game changed")
        policies = data["policies"]
    require(b.shape == (m, m) and np.isfinite(b).all() and pool.shape == (m, 35)
            and q.shape == (35,) and list(map(array_hash, pool.T)) == info["opponents"], "Bad training pool")
    validate_probabilities(pool, TOL, axis=0)
    validate_probabilities(q, TOL)
    train = np.einsum("ij,j->i", pool, q)
    mu = np.full(m, 1/m)
    population_values = b @ mu
    keys = expected(cfg, family, m, seed)
    pending = set(product(OPTIMIZERS, keys))
    diagnostics, runs, matches = {}, [], {}
    common = dict(instance=name, family=family, m=m, instance_seed=seed, pool_hash=info["pool_hash"])
    for i, (r, raw) in enumerate(zip(item["records"], policies, strict=True)):
        opt, method, k, rnd = (r[x] for x in ("optimizer", "method", "K", "selection_seed"))
        key = method, k, rnd
        require((opt, key) in pending, f"Duplicate or unexpected record {i}")
        pending.remove((opt, key))
        d, stamp = index[method, None if method == "All" else k, rnd]
        ids, weights = r["selected_ids"], np.array(r["weights"])
        require(stamp == r["selection_hash"] and ids == d["selected_ids"] and r["weights"] == d["weights"]
                and len(set(ids)) == len(ids) == k and set(ids) <= set(range(35))
                and weights.shape == (35,) and set(np.flatnonzero(weights)) <= set(ids)
                and (method != "All" or np.array_equal(q, weights)), "Selection changed")
        validate_probabilities(weights, TOL)
        require(array_hash(raw) == r["policy_hash"], "Policy hash mismatch")
        a = policy_vector(raw, m, opt)
        if opt == "exact_br":
            require(a.argmax() == d["ordinary_action"], "BR action changed")
        selected = np.einsum("ij,j->i", pool, weights)
        if key not in diagnostics:
            diagnostics[key] = dict(common, method=method, K=k, selection_seed=rnd, selection_hash=stamp,
                                    **errors(b, selected, train, mu))
        row = dict(diagnostics[key], optimizer=opt, policy_index=i, policy_hash=r["policy_hash"],
                   gp_seed=r.get("gp_seed"), **performance(a, b, selected, population_values, r["train_payoff"]))
        if k == 35:
            signature = (tuple(sorted(ids)), tuple(weights), tuple(a))
            values = tuple(row[x] for x in METRICS)
            require(matches.setdefault(signature, values) == values, "Inconsistent identical K=35 inputs")
        runs.append(row)
    require(not pending, f"Missing configurations {pending}")
    return runs, list(diagnostics.values()), sum(r["K"] == 35 for r in runs)-len(matches)


def aggregate(rows, fields, count):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[x] for x in fields)].append(row)
    result = []
    for key, group in groups.items():
        values = np.array([[r[x] for x in METRICS] for r in group])
        result.append({**dict(zip(fields, key)), count: len(group), **dict(zip(METRICS, values.mean(axis=0)))})
    return result


def summaries(runs):
    instances = aggregate(runs, ("instance", "family", "m", "instance_seed", *GROUP), "runs")
    return dict(instances=instances, **{name: aggregate(instances, fields+GROUP, "instances")
                                      for name, fields in LEVELS.items()})


def paired(instances):
    # Games with the same instance seed share underlying random draws.
    seeds = sorted({r["instance_seed"] for r in instances})
    names = sorted({(r["instance_seed"], r["instance"]) for r in instances})
    values = {(r["optimizer"], r["method"], r["K"], r["instance"]): r["population_payoff"]
              for r in instances}
    n = len(seeds)
    draws = np.random.default_rng(6703).integers(n, size=(20000, n))
    signs = np.array(list(product((-1., 1.), repeat=n)))
    rows = []
    for opt, k, method in product(OPTIMIZERS, BUDGETS, METHODS):
        if method == PGDM:
            continue
        diff = np.array([values[opt, PGDM, k, name]-values[opt, method, 35 if method == "All" else k, name]
                         for _, name in names])
        blocks = np.array([diff[[s == seed for s, _ in names]].mean() for seed in seeds])
        low, high = np.percentile(blocks[draws].mean(axis=1), [2.5, 97.5])
        null = (signs*blocks).mean(axis=1)
        p = np.mean(abs(null) >= abs(blocks.mean())-1e-15)
        rows.append(dict(optimizer=opt, K=k, competitor=method, instances=len(diff),
                         mean_difference=diff.mean(), sd=diff.std(ddof=1), ci_low=low, ci_high=high,
                         p_two_sided=p, wins=int(sum(diff > TOL)), ties=int(sum(abs(diff) <= TOL)),
                         losses=int(sum(diff < -TOL))))
    adjusted = 0.
    for i, row in enumerate(sorted(rows, key=lambda r: r["p_two_sided"])):
        adjusted = max(adjusted, min(1., (len(rows)-i)*row["p_two_sided"]))
        row["p_holm"] = adjusted
    return rows


def monte_carlo(snapshot, cfg, analytical):
    """Validation only. Independent stratified draws with the original mixture weights."""
    name, item, path = snapshot
    with np.load(path) as data:
        b = data["B"]
        policies = np.stack([policy_vector(a, len(b), r["optimizer"])
                             for a, r in zip(data["policies"], item["records"], strict=True)])
    m = len(b)
    rng = np.random.default_rng([805919, m, FAMILIES.index(item["training"]["family"])])
    rewards = np.einsum("ra,ab->rb", policies, b)
    exact = np.asarray(analytical)
    require(exact.shape == (len(policies),) and np.allclose(exact, rewards.mean(axis=1), atol=1e-12, rtol=0),
            f"Population result differs from direct row average for {name}")
    estimate, variance = np.zeros(len(exact)), np.zeros(len(exact))
    for alpha, count in zip(cfg["concentrations"], cfg["policy_counts"], strict=True):
        n = 4000*count
        mass = count/cfg["population_size"]
        sample = rng.dirichlet(np.full(m, alpha), size=n)
        estimate += mass*np.einsum("ra,a->r", rewards, sample.mean(axis=0))
        # Symmetric Dirichlet variance of each policy's payoff.
        variance += mass**2 * rewards.var(axis=1) / ((m*alpha+1)*n)
    delta = abs(estimate-exact)
    require(np.all(delta <= 6*np.sqrt(variance)+1e-12), f"Monte Carlo validation failed for {name}")
    return dict(instance=name, samples=4000*cfg["population_size"], policies=len(exact),
                max_absolute_error=float(delta.max()), max_standard_error=float(np.sqrt(variance).max()))


def verify_csv(folder):
    """Recompute each CSV cell from raw observations with inverse repeat weights."""
    import csv
    from collections import Counter
    from math import fsum

    def load(name):
        with (folder/f"{name}.csv").open(newline="") as stream:
            return list(csv.DictReader(stream))

    rows = load("runs")
    unit = ("instance", *GROUP)
    def key(r, fields):
        return tuple(r[x] for x in fields)

    repeats = Counter(key(r, unit) for r in rows)
    for name, fields in {"instances": ("instance",), **LEVELS}.items():
        groups = defaultdict(list)
        for row in rows:
            groups[key(row, fields+GROUP)].append(row)
        for row in load(name):
            group = groups.pop(key(row, fields+GROUP))
            n = len({r["instance"] for r in group})
            if name == "instances":
                require(int(row["runs"]) == len(group), "Run count mismatch")
            else:
                require(int(row["instances"]) == n, "Instance count mismatch")
            for metric in METRICS:
                value = fsum(float(r[metric])/repeats[key(r, unit)] for r in group)/n
                require(abs(value-float(row[metric])) < 1e-12, f"Aggregation mismatch {name} {metric}")
        require(not groups, f"Incomplete {name}")


def run(frozen, output, workers):
    from evaluation.matrix_population_plots import plot

    require(workers > 0, "Expected positive worker count")
    meta, stamp, snapshots = read_snapshot(frozen)
    require(meta["game"] == "matrix" and meta["training_objective"] == "expected_payoff",
            "Expected frozen matrix payoff policies")
    cfg = meta["config"]
    identities = design(cfg)
    require(len(snapshots) == 90 and {x[0] for x in snapshots} == set(identities), "Incorrect instance set")
    roots = [Path(x["path"]) for x in meta["sources"]]
    sources = [read(root/"metadata.json") for root in roots]
    for root, source in zip(roots, sources):
        try:
            verify_generator(cfg, source)
        except ValueError as error:
            raise ValueError(f"{root} (all 90 instances): {error}") from error

    def archives():
        original, provenance, index, _ = checked_sources(roots)
        require(provenance == meta["sources"] and original == {k: v for k, v in cfg.items() if k != "matrix_gp"},
                "Original training sources differ from snapshot")
        return index

    index = archives()

    def evaluate(snapshot):
        name = snapshot[0]
        try:
            return instance(snapshot, identities[name], cfg, roots, index[name])
        except (ValueError, KeyError, OSError) as error:
            raise ValueError(f"{name}: {error}") from error

    def hashes():
        return [digest(root/f"raw/instances/{name}.npz") for name in identities for root in roots]

    with fresh(output, [frozen, *roots]) as folder:
        before = hashes()
        runs, diagnostics, matches = [], [], 0
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for rows, selections, count in executor.map(evaluate, snapshots):
                runs.extend(rows)
                diagnostics.extend(selections)
                matches += count
        tables = summaries(runs)
        require(len(runs) == 14220 and len(diagnostics) == 7110 and len(tables["instances"]) == 4500,
                "Incomplete grid")
        tables.update(runs=runs, mean_preservation=diagnostics,
                      paired_comparisons=paired(tables["instances"]))
        for name, rows in tables.items():
            save_csv(folder/f"{name}.csv", rows)
        verify_csv(folder)
        subset = [s for s in snapshots if identities[s[0]][2] == cfg["instance_seeds"][0]
                  and FAMILIES.index(identities[s[0]][0]) == SIZES.index(identities[s[0]][1])]
        checks = [monte_carlo(s, cfg, [r["population_payoff"] for r in runs if r["instance"] == s[0]])
                  for s in subset]
        plot(folder, tables)
        require(read_snapshot(frozen)[1] == stamp and hashes() == before and archives() == index,
                "Inputs changed during evaluation")
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        files = [Path(__file__), Path(__file__).with_name("matrix_population_plots.py"), Path("main.py")]
        save_json(folder/"metadata.json", dict(
            frozen=str(frozen), training_fingerprint=stamp, freeze_code_hash=meta["code"], config=cfg,
            sources=meta["sources"], training_revisions=[s["git_commit"] for s in sources],
            generator_hashes=[s["source_hashes"]["experiments/exp1.py"] for s in sources],
            evaluation_revision=revision, evaluation_files={p.name: digest(p) for p in files},
            objective="expected_payoff", population_mean="uniform by symmetric Dirichlet expectation",
            aggregation="mean within instance then equal instance weights", workers=workers,
            comparison="PGDM minus competitor population payoff; All uses K=35", tie_tolerance=TOL,
            confidence="pointwise 95% percentile bootstrap, 20000 resamples of 10 seed blocks, seed 6703",
            test="two-sided exhaustive seed-block sign flip, Holm across all 48 comparisons",
            assumptions="Independent seed blocks; symmetric block differences under the null. Families and sizes fixed."))
        save_json(folder/"audit.json", dict(
            training_fingerprint=stamp, unchanged_inputs=True, original_selections_verified=True,
            symmetric_dirichlet_verified=True, valid_policies=len(runs), instances=len(snapshots),
            identical_k35_repeats=matches, tolerance=TOL, aggregates_verified=True,
            minimum_regret=min(r["population_regret"] for r in runs),
            maximum_oracle_excess=max(r["population_payoff"]-r["oracle"] for r in runs),
            monte_carlo=checks, validation_rule="6 analytic standard errors plus 1e-12; seed [805919,m,family index]",
            counts={name: len(rows) for name, rows in tables.items()}))
    print(f"Verified {len(runs)} frozen policies. Results saved to {output}")
