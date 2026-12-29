"""Independent development panel and ordered, paired-role population evaluation."""
from collections import Counter
import csv
import itertools
import json
import time

import numpy as np
from matplotlib.figure import Figure

from evaluation.multi_slime import assess, digest, panel, save, table
from policies.multi_slime import load_policy


def read(path):
    return json.loads(path.read_text())


def candidates(folder, plan):
    from experiments.multi_algorithm import config, run_path
    result = []
    for design in plan["runs"]:
        method, seed = design["method"], design["seed"]
        root = run_path(folder, method, seed)
        cfg, state = read(root / "run.json"), read(root / "status.json")
        expected = config(method, seed, "population", design["budget"], cfg["source"])
        expected["plan_sha256"] = digest(folder / "plan.json")
        if cfg != expected or state["status"] != "complete" or state["unit"] != cfg["budget"]:
            raise ValueError(f"Incomplete or changed run: {root}")
        rows = [r for r in state["policies"] if r["marker"]]
        if {str(r["unit"]): r["marker"] for r in rows} != cfg["markers"] or len(rows) != 4:
            raise ValueError(f"Missing predeclared checkpoints: {root}")
        cost = {k: state[k] for k in ("steps", "games", "seconds", "cpu_seconds",
                                     "promotion_steps", "evaluation_steps", "video_steps")}
        for row in rows:
            path = root / row["path"]
            if digest(path) != row["sha256"]:
                raise ValueError(f"Changed checkpoint: {path}")
            item = dict(row, id=f"{method}-{seed}-{row['marker']}", method=method, seed=seed,
                        config=cfg, run_cost=cost, path=str(path.relative_to(folder)))
            result.append(item)
    counts = Counter(r["policy_hash"] for r in result)
    for row in result:
        row["duplicate"] = counts[row["policy_hash"]] > 1
    return result


def quality_status(item, stats, plan):
    reasons = []
    if item["duplicate"]:
        reasons.append("duplicate")
    if not item["eligible"]:
        reasons.append("no_record")
    if stats["random"]["payoff"] < plan["min_random_payoff"]:
        reasons.append("random_payoff")
    if stats["random"]["win"] < plan["min_random_win"]:
        reasons.append("random_win")
    return reasons


def export(folder, plan, upstream):
    if (folder / "population_manifest.json").exists():
        raise FileExistsError("Population already exported")
    entries = candidates(folder, plan)
    report = folder / "report"
    quality = []
    for item in entries:
        root = report / "quality" / item["id"]
        path = root / "result.json"
        if path.exists():
            cached = read(path)
            if cached["actor"] != item["policy_hash"]:
                raise ValueError("Changed panel actor")
            stats = cached["stats"]
        else:
            actor = load_policy(folder/item["path"], item["method"], item)
            start = time.monotonic()
            stats = assess(root, actor, plan["quality_pairs"], 40000000000, upstream)
            save(path, dict(actor=item["policy_hash"], stats=stats, seconds=time.monotonic()-start))
        reasons = quality_status(item, stats, plan)
        item["quality_status"] = ",".join(reasons) or "pass"
        item["quality"] = stats
        quality.extend(dict(id=item["id"], method=item["method"], seed=item["seed"],
                            marker=item["marker"], status=item["quality_status"],
                            opponent=name, **values) for name, values in stats.items())
        table(report / "quality.csv", quality)
        print(item["id"], item["quality_status"], flush=True)
    grouped = []
    for method in dict.fromkeys(item["method"] for item in entries):
        for name in entries[0]["quality"]:
            scores = [r["payoff"] for r in quality if r["method"] == method and r["opponent"] == name]
            grouped.append(dict(method=method, opponent=name, mean_payoff=float(np.mean(scores)),
                                std_across_policies=float(np.std(scores))))
    table(report / "by_method.csv", grouped)
    manifest = dict(plan_sha256=digest(folder / "plan.json"), policies=entries)
    save(report / "review.json", manifest)
    if any(r["quality_status"] != "pass" for r in entries):
        raise ValueError("Export withheld. All results retained in report/review.json")
    save(folder / "population_manifest.json", manifest)


def diversity(samples, entries, folder):
    # samples[i, j, k] is the mean of the two roles at the same seed k.
    payoff = samples.mean(axis=2)
    size, _, pairs = samples.shape
    se = samples.std(axis=2, ddof=1) / np.sqrt(pairs)
    distances = []
    for i, j in itertools.combinations(range(size), 2):
        diff = samples[i] - samples[j]
        d = np.linalg.norm(diff.mean(axis=1))
        noise = np.linalg.norm(diff.std(axis=1, ddof=1)) / np.sqrt(pairs)
        a, b = entries[i], entries[j]
        distances.append(dict(a=a["id"], b=b["id"], method_a=a["method"], method_b=b["method"],
                              within=int(a["method"] == b["method"]), l2=float(d),
                              noise_rms=float(noise), above_noise=bool(d > noise)))
    table(folder / "profile_distances.csv", distances)
    # Require both measured directions to agree about each winner.
    beats = (payoff > 0) & (payoff.T < 0)
    cycles = []
    for i, j, k in itertools.combinations(range(size), 3):
        for x, y in ((j, k), (k, j)):
            if beats[i, x] and beats[x, y] and beats[y, i]:
                cycles.append([entries[t]["id"] for t in (i, x, y)])
    fig = Figure(figsize=(10, 5), layout="constrained")
    ax, hist = fig.subplots(1, 2)
    img = ax.imshow(payoff, cmap="RdBu", vmin=-5, vmax=5)
    ax.set(xlabel="Opponent index", ylabel="Policy index", title="Native payoff")
    fig.colorbar(img, ax=ax, shrink=.75)
    result = dict(cycles=cycles, cycle_count=len(cycles), mean_cell_se=float(se.mean()),
                  max_antisymmetry_error=float(np.max(np.abs(payoff+payoff.T))))
    for within, name in ((1, "within"), (0, "between")):
        rows = [r for r in distances if r["within"] == within]
        if rows:
            d = [r["l2"] for r in rows]
            hist.hist(d, bins=15, alpha=.55, label=name)
            result[name] = dict(mean_l2=float(np.mean(d)), count=len(d),
                                above_noise=sum(r["above_noise"] for r in rows))
    hist.set(xlabel="L2 profile distance", ylabel="Pairs")
    hist.legend()
    fig.savefig(folder / "payoff_heatmap.png", dpi=150)
    save(folder / "diversity_summary.json", result)
    return payoff, se


def ordered(folder, entries, actors, pairs):
    out = folder / "payoff"
    cache = out / "cells"
    samples = np.empty((len(actors), len(actors), pairs))
    cells = []
    for i, a in enumerate(actors):
        for j, b in enumerate(actors):
            path = cache / f"{i:02d}-{j:02d}.json"
            key = [a.policy_hash, b.policy_hash, pairs]
            if path.exists():
                saved = read(path)
                if saved["key"] != key:
                    raise ValueError("Changed matrix inputs")
                rows = saved["rows"]
            else:
                rows = panel(a, b, pairs, 50000000000)
                save(path, dict(key=key, rows=rows))
            x = np.array([r["payoff"] for r in rows]).reshape(pairs, 2).mean(axis=1)
            samples[i, j] = x
            cells.append(dict(i=i, j=j, a=entries[i]["id"], b=entries[j]["id"],
                              payoff=float(x.mean()), se=float(x.std(ddof=1)/np.sqrt(pairs)),
                              games=2*pairs, steps=sum(r["length"] for r in rows)))
        print("Completed ordered row", i, flush=True)
    table(out / "cells.csv", cells)
    with (out / "episodes.csv").open("w", newline="") as stream:
        writer = None
        for cell in cells:
            i, j = cell["i"], cell["j"]
            for row in read(cache / f"{i:02d}-{j:02d}.json")["rows"]:
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=["i","j",*row])
                    writer.writeheader()
                writer.writerow(dict(i=i, j=j, **row))
    payoff, se = diversity(samples, entries, folder / "report")
    np.savez(out / "game.npz", payoff=payoff, se=se, paired=samples,
             ids=[e["id"] for e in entries])


def matrix(folder, plan):
    if (folder / "payoff/game.npz").exists():
        raise FileExistsError("Matrix already completed")
    manifest = read(folder / "population_manifest.json")
    entries = manifest["policies"]
    if manifest["plan_sha256"] != digest(folder / "plan.json") or len(entries) != 4 * len(plan["runs"]):
        raise ValueError("Manifest and plan mismatch")
    actors = []
    for item, expected in zip(entries, candidates(folder, plan)):
        if (any(item[k] != v for k, v in expected.items()) or item["quality_status"] != "pass"
                or quality_status(item, item["quality"], plan)):
            raise ValueError(f"Invalid manifest: {item['id']}")
        actors.append(load_policy(folder/item["path"], item["method"], item))
    ordered(folder, entries, actors, plan["matrix_pairs"])
