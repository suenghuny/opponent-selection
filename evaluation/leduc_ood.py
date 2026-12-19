"""Exact, two-seat Leduc evaluation of already frozen friendly strategies."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path
from shutil import copyfile

import numpy as np
import pyspiel
from scipy.spatial.distance import cdist

from evaluation.exp2_exact_br import distribution
from evaluation.payoff_holdout import read_snapshot
from experiments.exp1 import save_csv, save_json
from experiments.exp2 import PGDM, REDUCED, digest, load_matrix, read
from experiments.payoff_freeze import fresh, array_hash
from games.leduc import leduc
from population.leduc_ood import FAMILIES, training, load_panel, require, revision

OPTIMIZERS = ("exact_br", "gp_soft")
METHODS = (*REDUCED, "All")
GROUP = ("optimizer", "method", "K")
METRICS = ("ood_payoff", "id_payoff", "id_minus_ood", "minimum_family", "opponent_sd", *FAMILIES)


def close(a, b, tol, label):
    require(np.allclose(a, b, rtol=0, atol=tol), f"Mismatch in {label}")


def seat_payoffs(game, candidates, coeff):
    # Each nonempty sequence belongs to just one player. Undo the factor 1/2
    # in Leduc.coefficients to retain the two seat-specific chip expectations.
    require(np.all(game.left >= 0) and np.all(game.right >= 0), "Unexpected empty terminal sequence")
    roles = np.repeat(game.roles, 3)
    return np.stack([2*np.einsum("ij,jk->ik", candidates[:, :-1][:, roles == s], coeff[:-1][roles == s])
                     for s in (0, 1)], axis=-1)


def reference(game, a, b):
    policies = [game.policy(a), game.policy(b)]
    return np.array([pyspiel.expected_returns(game.game.new_initial_state(), pair, -1, True)[seat]
                     for seat, pair in enumerate((policies, policies[::-1]))])


def diagnostics(game, tables, original, entries, folder):
    combined = np.concatenate([tables, original])
    reaches, coeff = game.coefficients(combined)
    payoffs = np.einsum("ij,jk->ik", reaches, coeff)
    # Mean total variation per information set and max payoff difference over shared probes.
    x = combined.reshape(len(combined), -1)
    tv = cdist(x, x, "cityblock")/(2*len(game.keys))
    pd = cdist(payoffs.T, payoffs.T, "chebyshev")
    n = len(tables)
    pairs = []
    for i in range(n):
        for j in range(i+1, len(combined)):
            pairs.append(dict(ood_id=i, other_id=j if j < n else j-n,
                              other_group="ood" if j < n else "training",
                              policy_tv=tv[i,j], payoff_distance=pd[i,j]))
    save_csv(folder/"pairwise_distances.csv", pairs)
    rows = []
    for family in FAMILIES:
        ids = np.array([r["id"] for r in entries if r["family"] == family])
        block = tables[ids]
        entropy = -(block*np.log(block.clip(min=1e-300))).sum(axis=2).mean()
        # Opponent-only diagnostic: no BR is exported or used for selection.
        # Temporarily disabled due to native OpenSpiel segmentation fault.
        exploitability = float("nan")
        row = dict(family=family, distinct=len(set(map(array_hash, block))),
                   mean_entropy_nats=entropy, mean_br_chips=exploitability)
        for metric, distances in (("policy_tv", tv), ("payoff_distance", pd)):
            within = distances[np.ix_(ids, ids)][np.triu_indices(len(ids), 1)]
            row.update({f"within_{metric}": within.mean(), f"training_{metric}": distances[ids,n:].mean(),
                        f"nearest_training_{metric}": distances[ids,n:].min(axis=1).mean()})
        rows.append(row)
    return rows


def expected(cfg):
    keys = set()
    for method in METHODS:
        for k in ([40] if method == "All" else cfg["k_values"]):
            for seed in cfg["seeds"]:
                rnd = seed if method == "Random" else None
                keys.add(("exact_br", method, k, rnd, None))
                keys.add(("gp_soft", method, k, rnd, seed))
    return keys


def pool_scores(snapshot, original, roots, cfg, id_results, id_meta, panel, coeff, tol):
    name, item, path = snapshot
    game = leduc()
    info = item["training"]
    _, matrix = load_matrix(roots[0]/name, info["pool_hash"])
    require(info["matrix_hash"] == matrix["matrix_hash"], "Selection matrix changed")
    with np.load(path) as data:
        require(data["keys"].tolist() == game.keys, "Information set order changed")
        policies = data["policies"]
    candidates = np.stack([game.realization(t) for t in policies])
    _, train_coeff = game.coefficients(original)
    train_scores = np.einsum("ij,jk->ik", candidates, train_coeff)
    pending, selections = expected(cfg), {}
    for i, (r, t) in enumerate(zip(item["records"], policies, strict=True)):
        opt, method, k, seed = (r[x] for x in (*GROUP, "selection_seed"))
        key = (opt, method, k, seed, r.get("seed"))
        require(key in pending and array_hash(t) == r["policy_hash"], f"Unexpected policy {name} {key}")
        pending.remove(key)
        file = f"selection-{method}-k{k}-s{seed}.json"
        if file not in selections:
            source = next((root/name/file for root in roots if (root/name/file).exists()), None)
            require(source is not None, f"Missing {name}/{file}")
            d = read(source)
            p = distribution(d, (info["pool"], method, k, seed), info["matrix_hash"])
            selections[file] = digest(source), d["selected_ids"], p
        stamp, ids, p = selections[file]
        require(stamp == r["selection_hash"] and ids == r["selected_ids"] and np.array_equal(p, r["weights"]),
                "Selection weights or identifiers changed")
        close(np.einsum("i,i->", train_scores[i], p), r["train_payoff"], tol, "training chips")
    require(not pending, f"Missing frozen policies for {name}")
    with np.load(id_results/f"{name}.npz") as data:
        holdout = data["opponents"]
        require(len(holdout) == 40 and np.array_equal(data["weights"], np.full(40, 1/40))
                and id_meta["instance"] == name and id_meta["pool_hash"] == info["pool_hash"]
                and array_hash(holdout) == id_meta["holdout_hash"], "Changed ID pool")
    id_scores = np.einsum("ij,jk->ik", candidates, game.coefficients(holdout)[1])
    seats = seat_payoffs(game, candidates, coeff)
    close(seats.mean(axis=2), np.einsum("ij,jk->ik", candidates, coeff), tol, "seat averaging")
    for opt in OPTIMIZERS:
        i = next(i for i, r in enumerate(item["records"]) if r["optimizer"] == opt)
        for j in range(0, len(panel), 20):
            close(seats[i,j], reference(game, policies[i], panel[j]), tol, "OpenSpiel seats")
    return id_scores, seats, selections


def metrics(chips, id_value):
    means = chips.reshape(len(FAMILIES), 20).mean(axis=1)
    return dict(ood_payoff=chips.mean(), id_payoff=id_value, id_minus_ood=id_value-chips.mean(),
                opponent_sd=chips.std(), minimum_family=means.min(), **dict(zip(FAMILIES, means)))


def aggregate(rows, fields, count):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[x] for x in fields)].append(r)
    return [{**dict(zip(fields, key)), count: len(group),
             **{m: np.mean([r[m] for r in group]) for m in METRICS}} for key, group in groups.items()]


def reports(runs, budgets, tol):
    instances = aggregate(runs, ("instance", *GROUP), "runs")
    summary = aggregate(instances, GROUP, "pools")
    families = [{**{k:r[k] for k in (*GROUP, "pools")}, "family":f, "ood_payoff":r[f]}
                for r in summary for f in FAMILIES]
    comparison = [{k:r[k] for k in (*GROUP, "pools", "id_payoff", "ood_payoff", "id_minus_ood")}
                  for r in summary]
    paired = []
    pools = sorted({r["instance"] for r in instances})
    values = {(r["instance"], r["optimizer"], r["method"], r["K"]): r["ood_payoff"] for r in instances}
    for opt in OPTIMIZERS:
        for k in budgets:
            for method in METHODS:
                if method == PGDM:
                    continue
                diff = np.array([values[p,opt,PGDM,k]-values[p,opt,method,40 if method == "All" else k]
                                 for p in pools])
                paired.append(dict(optimizer=opt, K=k, competitor=method, pools=len(pools),
                                   mean_difference=diff.mean(), sd=diff.std(ddof=1),
                                   wins=int(sum(diff > tol)), ties=int(sum(abs(diff) <= tol)),
                                   losses=int(sum(diff < -tol)), **dict(zip(pools, diff))))
    return dict(instances=instances, summary=summary, family_summary=families,
                paired_comparisons=paired, id_ood_comparison=comparison)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def audit_csv(folder, counts, tol):
    runs = read_csv(folder/"runs.csv")
    require(len(runs) == counts, "Incomplete runs")
    grouped = defaultdict(lambda: defaultdict(list))
    with (folder/"opponents.csv").open(newline="") as file:
        encounters = csv.DictReader(file)
        for i, row in enumerate(runs):
            values = []
            for j in range(120):
                d = next(encounters)
                require(int(d["run"]) == i and int(d["opponent"]) == j and float(d["weight"]) == 1/120
                        and d["family"] == FAMILIES[j//20], "Incorrect OOD encounter")
                values.append((float(d["seat0"])+float(d["seat1"]))/2)
                require(abs(values[-1]-float(d["payoff"])) <= tol, "Incorrect seat mean")
            saved = np.array([float(row[m]) for m in METRICS])
            recomputed = metrics(np.array(values), float(row["id_payoff"]))
            close(saved, [recomputed[m] for m in METRICS], tol, "run metrics")
            grouped[tuple(row[x] for x in GROUP)][row["instance"]].append(saved)
        require(next(encounters, None) is None, "Extra observations")
    for row in read_csv(folder/"instances.csv"):
        members = grouped[tuple(row[x] for x in GROUP)][row["instance"]]
        close(np.mean(members, axis=0), [float(row[m]) for m in METRICS], tol, "pool means")
    for row in read_csv(folder/"summary.csv"):
        pools = grouped.pop(tuple(row[x] for x in GROUP))
        means = [np.mean(group, axis=0) for group in pools.values()]
        close(np.mean(means, axis=0), [float(row[m]) for m in METRICS], tol, "summary means")
    require(not grouped, "Incomplete summary")


def evaluate(frozen, population, id_results, output, workers, base, additional):
    from evaluation.leduc_ood_plots import plot

    meta, stamp, snapshots = read_snapshot(frozen)
    cfg = meta["config"]
    roots = [base, additional][:len(meta["sources"])]
    require(workers >= 1 and len(snapshots) == cfg["pools"] >= 2
            and [s[0] for s in snapshots] == [f"pool-{i}" for i in range(cfg["pools"])],
            "Invalid workers or training pools")
    id_meta = read(id_results/"metadata.json")
    require(id_meta["training_fingerprint"] == stamp and id_meta["game"] == "leduc"
            and id_meta["training_objective"] == id_meta["evaluation_objective"] == "expected_chips"
            and len(id_meta["pools"]) == len(snapshots), "Wrong ID results")
    id_rows = read_csv(id_results/"runs.csv")
    require(len(id_rows) == id_meta["runs"] == len(snapshots)*len(expected(cfg)), "ID coverage mismatch")
    seal, original = training(frozen, base)
    require(stamp == seal, "Inconsistent frozen artifact")
    manifest, panel = load_panel(population, original, stamp)
    settings = manifest["config"]
    tol = settings["payoff_tolerance"]
    game = leduc()

    def input_hashes():
        sources = [dict(metadata=digest(root/"metadata.json"), runs=digest(root/"runs.csv")) for root in roots]
        require(sources == meta["sources"], "Historical training results changed")
        paths = [id_results/x for x in ("metadata.json", "runs.csv", "opponents.csv")]
        paths.extend(population/("ood_population."+ext) for ext in ("json", "npz"))
        for name, item, _ in snapshots:
            paths.extend([id_results/f"{name}.npz", base/name/"pool.npz", base/name/"matrix.npz"])
            for r in item["records"]:
                file = f"selection-{r['method']}-k{r['K']}-s{r['selection_seed']}.json"
                paths.append(next(root/name/file for root in roots if (root/name/file).exists()))
        return {str(p):digest(p) for p in set(paths)}

    with fresh(output, [frozen, population, id_results, *roots]) as folder:
        before = input_hashes()
        for ext in ("json", "npz"):
            name = f"ood_population.{ext}"
            copyfile(population/name, folder/name)
        coeff = game.coefficients(panel)[1]

        def score(i):
            return pool_scores(snapshots[i], original[40*i:40*(i+1)], roots, cfg, id_results,
                               id_meta["pools"][i], panel, coeff, tol)

        runs, details = [], []
        with ThreadPoolExecutor(max_workers=min(workers, len(snapshots))) as executor:
            for i, (id_scores, seats, _) in enumerate(executor.map(score, range(len(snapshots)))):
                name, item, _ = snapshots[i]
                for j, r in enumerate(item["records"]):
                    run = len(runs)
                    prior = id_rows[run]
                    require(prior["instance"] == name and int(prior["run"]) == run and int(prior["N"]) == 40
                            and prior["holdout_hash"] == id_meta["pools"][i]["holdout_hash"]
                            and all(prior[k] == ("" if v is None else str(v)) for k, v in r.items()
                                    if k not in ("weights", "selected_ids")), "Wrong archived ID policy")
                    id_value = float(prior["test_payoff"])
                    close(id_scores[j].mean(), id_value, tol, "archived ID payoff")
                    chips = seats[j].mean(axis=1)
                    record = {k:v for k,v in r.items() if k not in ("weights", "selected_ids")}
                    runs.append(dict(record, run=run, instance=name, pool_hash=item["training"]["pool_hash"],
                                     policy_index=j, training_fingerprint=stamp, id_hash=prior["holdout_hash"],
                                     ood_hash=manifest["population_hash"], **metrics(chips, id_value)))
                    for entry, pair, value in zip(manifest["entries"], seats[j], chips, strict=True):
                        details.append(dict(run=run, opponent=entry["id"], family=entry["family"],
                                            opponent_hash=entry["policy_hash"], weight=1/120,
                                            seat0=pair[0], seat1=pair[1], payoff=value))
        tables = reports(runs, cfg["k_values"], settings["tie_tolerance"])
        tables.update(runs=runs, opponents=details,
                      opponent_diagnostics=diagnostics(game, panel, original, manifest["entries"], folder))
        for name, rows in tables.items():
            save_csv(folder/f"{name}.csv", rows)
        audit_csv(folder, len(id_rows), tol)
        plot(folder, tables, cfg["k_values"])
        require(read_snapshot(frozen)[1] == stamp and before == input_hashes(), "Input artifacts changed")
        files = [Path(__file__), Path(__file__).with_name("leduc_ood_plots.py"), Path("main.py")]
        save_json(folder/"metadata.json", dict(
            training_fingerprint=stamp, training_config=cfg, sources=meta["sources"], frozen=str(frozen),
            id_results=str(id_results), id_seed=id_meta["seed"], population=str(population),
            ood_hash=manifest["population_hash"], generation_config=settings, generation_seed=manifest["seed"],
            revision=revision(), code={p.name:digest(p) for p in files}, workers=workers,
            objective="expected_chips", weights=dict(ood=1/120, id=1/40, seats=.5),
            aggregation="mean within training pool then equal pool weights",
            inference="descriptive only; PGDM minus competitor. ID minus OOD also reflects strength differences."))
        save_json(folder/"audit.json", dict(
            training_fingerprint=stamp, ood_hash=manifest["population_hash"], inputs=before,
            unchanged_inputs=True, verified_original_selection_weights=True, distinct_ood=len(panel),
            training_overlap=0, legal_policies=True, verified_id_scores=len(runs), verified_seat_averages=len(details),
            openspiel_seat_pairs=len(snapshots)*len(OPTIMIZERS)*len(FAMILIES), equal_weights=True,
            aggregates_verified=True, counts={k:len(v) for k,v in tables.items()}))
    print(f"Verified {len(runs)} policies, {len(details)} two-seat OOD evaluations in {output}")
