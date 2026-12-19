"""Read-only evaluation of historical Leduc champions, independent of training code hashes."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from evaluation.exp2_report import interval, plt
from experiments.exp1 import save_json
from experiments.exp2 import PGDM, digest, load_pool, read, tuples
from games.leduc import leduc
from gp.policy import probabilities

MODES = ("soft", "hard")
METRICS = ("win", "draw", "loss", "payoff")
IDENTITY = ("pool", "method", "K", "seed", "gp_seed", "fingerprint", "pool_hash", "selection_hash")
TOL = 1e-9


def final_champion(directory, result, generations):
    history = read(directory/"generations.json")
    path = directory/"champions.json"
    data = path.read_bytes()
    champions = json.loads(data)
    if (not isinstance(champions, list) or len(champions) != generations+1
            or len(history) != len(champions) or result["generation"] != generations
            or any(item["generation"] != i for i, item in enumerate(history))
            or any(history[-1][key] != result[key] for key in IDENTITY)
            or abs(history[-1]["champion_target"]-result["target_payoff_soft"]) > TOL):
        raise ValueError("Champion history and final generation disagree")
    champion = tuples(champions[-1])
    if not isinstance(champion, tuple) or len(champion) != 3:
        raise ValueError("Expected three final champion trees")
    return champion, sha256(data).hexdigest()


def score_champion(game, champion, reaches, identity, stored):
    row, details = dict(identity), []
    for mode in MODES:
        table = probabilities(champion, game, hard=mode == "hard")
        values = game.outcomes(game.realization(table), reaches, TOL)
        roles = values.mean(axis=0)
        for i, metric in enumerate(METRICS):
            row[f"target_{metric}_{mode}"] = float(roles[:, i].mean())
            for role in (0, 1):
                row[f"role{role}_{metric}_{mode}"] = float(roles[role, i])
        expected = stored[f"target_payoff_{mode}"]
        row[f"stored_payoff_{mode}"] = expected
        if not np.isclose(row[f"target_payoff_{mode}"], expected, rtol=0, atol=TOL):
            raise ValueError(f"{mode} payoff mismatch: reconstructed {roles[:, 3].mean()}, stored {expected}")
        for opponent, outcomes in enumerate(values):
            for role, vector in enumerate(outcomes):
                details.append(dict(identity, opponent=opponent, mode=mode, role=role,
                                    **dict(zip(METRICS, vector.tolist()))))
    return row, details


def evaluate_run(folder, record, cfg, fingerprint, pool_hash, reaches):
    run = f"{record['method']}-k{record['K']}-s{record['seed']}"
    directory = folder/"runs"/run
    if directory.name != run:
        raise ValueError("Invalid run name")
    result = read(directory/"result.json")
    if (any(str(result[key]) != record[key] for key in IDENTITY+("status",))
            or result["fingerprint"] != fingerprint or result["pool_hash"] != pool_hash
            or result["seed"] not in cfg["seeds"] or result["gp_seed"] != result["pool"]*2**32+result["seed"]
            or (result["K"] != len(reaches) if result["method"] == "All" else result["K"] not in cfg["k_values"])):
        raise ValueError("Run identity, pool hash or fingerprint mismatch")
    if result["status"] != "ok":
        raise ValueError(f"Original run {result['status']}: {result.get('failure')}")
    rnd = result["seed"] if result["method"] == "Random" else None
    selection = folder/f"selection-{result['method']}-k{result['K']}-s{rnd}.json"
    if digest(selection) != result["selection_hash"]:
        raise ValueError("Selection hash mismatch")
    for mode in MODES:
        key = f"target_payoff_{mode}"
        if float(record[key]) != result[key]:
            raise ValueError(f"Inconsistent stored {key}")
    champion, champion_hash = final_champion(directory, result, cfg["generations"])
    identity = {key: result[key] for key in IDENTITY}
    identity.update(run_id=f"{folder.name}/runs/{run}", champion_hash=champion_hash)
    return score_champion(leduc(), champion, reaches, identity, result)


def summarize(rows, records):
    summary, paired = [], []
    scopes = sorted({int(r["pool"]) for r in records})
    conditions = sorted({(r["method"], int(r["K"])) for r in records})
    for scope in [*scopes, "aggregate"]:
        groups = defaultdict(dict)
        for row in rows:
            if scope in (row["pool"], "aggregate"):
                groups[row["method"], row["K"]][row["pool"], row["seed"]] = row
        for method, k in conditions:
            group = groups[method, k]
            for mode in MODES:
                for metric in METRICS:
                    key = f"target_{metric}_{mode}"
                    base = dict(pool=scope, method=method, K=k, mode=mode, metric=metric)
                    samples = defaultdict(list)
                    for (pool, seed), row in group.items():
                        samples[pool].append(row[key])
                    summary.append(dict(base, **interval(samples)))
                    if method == PGDM:
                        continue
                    for name, budget in conditions:
                        if name != PGDM or (method != "All" and budget != k):
                            continue
                        target = groups[PGDM, budget]
                        differences = defaultdict(list)
                        for pair in sorted(group.keys() & target.keys()):
                            differences[pair[0]].append(target[pair][key]-group[pair][key])
                        paired.append(dict(base, K=budget, comparator_K=k, contrast="PGDM-Greedy minus method",
                                           **interval(differences)))
    return summary, paired


def write_csv(path, rows, fallback):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else fallback)
        writer.writeheader()
        writer.writerows(rows)


def present(folder, summary, metadata):
    lines = ["# Leduc hand outcomes", "",
             f"Successful runs {metadata['successful']}/{metadata['attempted']}. "
             f"Outcome evaluation took {metadata['evaluation_seconds']:.2f} seconds, separate from training.",
             "Expected chips per hand remain primary. Win, draw and loss are supplementary single-hand rates. "
             "Both modes evaluate the same champion across all opponents and both seats.", "",
             "Means give equal weight to pools. The 95% intervals in the CSVs resample pools and nested seeds. "
             "Paired differences use matched seeds within pools. With few pools, comparisons are exploratory.", ""]
    aggregate = [r for r in summary if r["pool"] == "aggregate"]
    conditions = sorted({(r["method"], r["K"]) for r in aggregate}, key=lambda x: (x[0]=="All", x[1], x[0]))
    for mode in MODES:
        lines.extend([f"## {mode.title()}", "", "| Method | K | Runs | Payoff | Win | Draw | Loss |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        fig, (rates, chips) = plt.subplots(1, 2, sharey=True, figsize=(12, max(3, len(conditions)*.42+1.4)),
                                          gridspec_kw={"width_ratios": [2, 1]}, layout="constrained")
        for i, (method, k) in enumerate(conditions):
            group = {r["metric"]: r for r in aggregate if (r["method"], r["K"], r["mode"]) == (method, k, mode)}
            n = group["win"]["n"]
            if not n:
                lines.append(f"| {method} | {k} | 0 | NA | NA | NA | NA |")
                continue
            values = [group[key]["mean"] for key in METRICS]
            pct = " | ".join(f"{v:.2%}" for v in values[:3])
            lines.append(f"| {method} | {k} | {n} | {values[3]:.5f} | {pct} |")
            left = 0.
            for metric, v, color in zip(METRICS[:3], values[:3], ("#137a70", "#d6b974", "#934764")):
                rates.barh(i, 100*v, left=left, color=color, label=metric)
                if v > .045:
                    rates.text(left+50*v, i, f"{v:.1%}", ha="center", va="center",
                               color="black" if metric == "draw" else "white", fontsize=8)
                left += 100*v
            chips.barh(i, values[3], color="#385b84")
            if method == "All":
                chips.axvline(values[3], ls="--", color="#253754", lw=1)
        rates.set(yticks=range(len(conditions)), yticklabels=[f"{m}  K={k}" for m, k in conditions],
                  xlabel="Hands (%)", xlim=(0, 100))
        rates.invert_yaxis()
        chips.set_xlabel("Expected chips per hand")
        handles, labels = rates.get_legend_handles_labels()
        if handles:
            rates.legend(handles[:3], labels[:3], ncols=3, loc="lower center", bbox_to_anchor=(.5, 1))
        fig.suptitle(f"Leduc · {mode.title()} champion evaluation")
        for ext in ("png", "pdf"):
            fig.savefig(folder/f"comparison_{mode}.{ext}", dpi=170)
        plt.close(fig)
    if metadata["failures"]:
        lines.extend(["", "## Failures", ""])
        lines.extend(f"- {f}" for f in metadata["failures"])
    (folder/"report.md").write_text("\n".join(lines)+"\n")


def evaluate(output, workers=1):
    if workers < 1:
        raise ValueError("Expected positive worker count")
    started = perf_counter()
    experiment = read(output/"metadata.json")
    cfg = experiment["config"]
    fingerprint = digest(output/"metadata.json")
    if sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest() != experiment["config_hash"]:
        raise ValueError("Historical config hash mismatch")
    manifest = read(output/"pools.json")
    with (output/"runs.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    groups = defaultdict(list)
    for r in records:
        groups[int(r["pool"])].append(r)
    game = leduc()
    outcomes, details, failures, hashes = [], [], [], {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for pool, group in sorted(groups.items()):
            folder = output/f"pool-{pool}"
            try:
                if not 0 <= pool < cfg["pools"]:
                    raise ValueError("Invalid pool index")
                tables, info = load_pool(folder)
                if (info["pool"] != pool or info["pool_hash"] != manifest[pool]["pool"]
                        or digest(folder/"pool.json") != manifest[pool]["metadata"]
                        or [e["id"] for e in info["entries"]] != list(range(len(tables)))):
                    raise ValueError("Historical pool manifest mismatch")
                hashes[pool] = info["pool_hash"]
                reaches = np.stack([game.realization(t) for t in tables])
            except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
                failures.extend(dict(pool=pool, method=r["method"], K=r["K"], seed=r["seed"],
                                     reason=str(error)) for r in group)
                continue
            jobs = {}
            for record in sorted(group, key=lambda r: (r["method"], int(r["K"]), int(r["seed"]))):
                key = (record["method"], record["K"], record["seed"])
                if key in jobs:
                    raise ValueError(f"Duplicate run in pool {pool}: {key}")
                jobs[key] = executor.submit(evaluate_run, folder, record, cfg, fingerprint, hashes[pool], reaches)
            for (method, k, seed), job in jobs.items():
                try:
                    row, per_opponent = job.result()
                except Exception as error:
                    failures.append(dict(pool=pool, method=method, K=k, seed=seed,
                                         reason=f"{type(error).__name__}: {error}"))
                else:
                    outcomes.append(row)
                    details.extend(per_opponent)
    elapsed = perf_counter() - started
    summary, paired = summarize(outcomes, records)
    repo = Path(__file__).resolve().parents[1]
    revision = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    files = ("main.py", "evaluation/exp2_winrate.py", "evaluation/exp2_report.py", "experiments/exp2.py",
             "games/leduc.py", "games/spiel.py", "gp/trees.py", "gp/policy.py")
    metadata = dict(evaluation_revision=revision, evaluation_sources={f: digest(repo/f) for f in files},
                    original_revision=experiment["revision"], original_fingerprint=fingerprint,
                    original_config_hash=experiment["config_hash"], pool_hashes=hashes,
                    champion_hashes={r["run_id"]: r["champion_hash"] for r in outcomes},
                    attempted=len(records), successful=len(outcomes), failed=len(failures), failures=failures,
                    mode_evaluations=2*len(outcomes), opponent_mode_role_rows=len(details),
                    evaluation_seconds=elapsed, workers=workers, tolerance=TOL, target="uniform",
                    roles="equal", bootstrap_seed=570, bootstrap_draws=2000,
                    versions={k: version(k) for k in ("numpy", "open-spiel", "matplotlib")})
    destination = output/"winrate"
    destination.mkdir(exist_ok=True)
    with (destination/".lock").open("a") as lock, TemporaryDirectory(dir=destination) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder = Path(tmp)
        write_csv(folder/"winrates.csv", outcomes, IDENTITY)
        write_csv(folder/"winrates_by_opponent.csv", details, (*IDENTITY, "opponent", "mode", "role", *METRICS))
        write_csv(folder/"winrates_summary.csv", summary, ("pool", "method", "K", "mode", "metric"))
        write_csv(folder/"winrates_paired.csv", paired, ("pool", "method", "K", "mode", "metric"))
        present(folder, summary, metadata)
        metadata["total_seconds"] = perf_counter()-started
        save_json(folder/"metadata.json", metadata)
        for path in sorted(folder.iterdir(), key=lambda p: p.name == "metadata.json"):
            path.replace(destination/path.name)
    print(f"Evaluated {len(outcomes)}/{len(records)} runs in {elapsed:.2f}s. "
          f"Saved {len(details)} opponent-mode-role rows to {destination}.")
    return metadata
