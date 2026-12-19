"""Matched, pool-aware summaries of Leduc GP experiments."""
from collections import defaultdict
import fcntl

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from experiments.exp1 import save_csv
from experiments.exp2 import (MATRIX_METHODS, PB_GREEDY, PGDM, REDUCED, digest,
                              load_matrix, load_pool, read)


METRICS = ("target_payoff_soft", "target_regret_soft", "target_payoff_hard", "target_regret_hard",
           "train_fitness", "rank_agreement", "kendall_tau_b", "tournament_agreement",
           "max_gap_error", "mean_gap_error", "training_payoff_evals", "total_payoff_evals",
           "training_seconds", "selection_seconds", "diagnostic_seconds", "final_seconds",
           "standalone_seconds", "amortized_seconds")


def interval(values):
    """Equal pool weight. Resample complete matched seeds inside sampled pools."""
    groups = list(map(np.asarray, values.values()))
    count = sum(map(len, groups))
    if not count:
        return dict(n=0, pools=0, mean=None, low=None, high=None)
    means = [v.mean() for v in groups]
    low = high = None
    if count > 1:
        rng = np.random.default_rng(570)
        draws = np.zeros(2000)
        for _ in groups:
            sampled = rng.integers(len(groups), size=2000)
            for i, values in enumerate(groups):
                mask = sampled == i
                draws[mask] += rng.choice(values, (mask.sum(), len(values))).mean(axis=1)
        low, high = np.quantile(draws / len(groups), [.025, .975])
    return dict(n=count, pools=len(groups), mean=float(np.mean(means)), low=low, high=high)


def summaries(runs, cfg):
    summary, paired = [], []
    for scope in [*range(cfg["pools"]), "aggregate"]:
        subset = [r for r in runs if scope in ("aggregate", r["pool"])]
        lookup = {(r["pool"], r["seed"], r["K"], r["method"]): r for r in subset}
        for method, k in [("All", 40)] + [(m, k) for k in cfg["k_values"] for m in REDUCED]:
            group = [r for r in subset if r["K"] == k and r["method"] == method]
            ok = [r for r in group if r["status"] == "ok"]
            for metric in METRICS:
                base = dict(pool=scope, K=k, method=method, metric=metric, attempted=len(group))
                samples = defaultdict(list)
                differences = defaultdict(list)
                for row in ok:
                    if row.get(metric) is None:
                        continue
                    samples[row["pool"]].append(row[metric])
                summary.append(dict(base, successful=len(ok), **interval(samples)))
                if method == PGDM:
                    continue
                for budget in (cfg["k_values"] if method == "All" else [k]):
                    differences.clear()
                    for row in ok:
                        match = lookup[row["pool"], row["seed"], budget, PGDM]
                        if (match["status"] == "ok" and match.get(metric) is not None
                                and row.get(metric) is not None):
                            differences[row["pool"]].append(match[metric]-row[metric])
                    paired.append(dict(base, K=budget, contrast="PGDM-Greedy minus method",
                                       **interval(differences)))
    return summary, paired


def budget_matches(curves, cfg):
    """Compare last completed generations without extrapolating outside shared cost ranges."""
    rows = []
    for (pool, seed, k, method), path in curves.items():
        if method != PGDM:
            continue
        for ref in (*REDUCED[:-1], "All"):
            other = curves.get((pool, seed, 40 if ref == "All" else k, ref))
            if not other:
                continue
            for field in ("training_payoff_evals", "total_payoff_evals"):
                base = dict(pool=pool, seed=seed, K=k, reference=ref, cost=field)
                budget = min(path[-1][field], other[-1][field])
                if budget < max(path[0][field], other[0][field]):
                    rows.append(dict(base, status="no_overlap"))
                    continue
                left, right = [next(r for r in reversed(seq) if r[field] <= budget)
                               for seq in (path, other)]
                rows.append(dict(base, status="ok", budget=budget, pgdm_generation=left["generation"],
                                 reference_generation=right["generation"],
                                 pgdm_payoff=left["champion_target"], reference_payoff=right["champion_target"],
                                 difference=left["champion_target"]-right["champion_target"]))
    return rows


def budget_summary(matches):
    groups = defaultdict(list)
    for match in matches:
        for scope in (match["pool"], "aggregate"):
            groups[scope, match["K"], match["reference"], match["cost"]].append(match)
    rows = []
    for (scope, k, method, cost), records in groups.items():
        samples = defaultdict(list)
        for r in records:
            if r["status"] == "ok":
                samples[r["pool"]].append(r["difference"])
        rows.append(dict(pool=scope, K=k, reference=method, cost=cost,
                         matched=len(records), **interval(samples)))
    return rows


def plots(output, runs, curves, cfg):
    colors = dict(zip((*REDUCED, "All"), ("#707070", "#b8771a", "#1b8578", "#3c51bb", "#a63c61")))
    for k in cfg["k_values"]:
        fig, axes = plt.subplots(3, 3, figsize=(15, 11), layout="constrained")
        for col, (field, label) in enumerate((("generation", "Generation"),
                                              ("training_payoff_evals", "Training evaluations"),
                                              ("total_payoff_evals", "Evaluations including matrix"))):
            for method, color in colors.items():
                histories = [v for (_, _, budget, name), v in curves.items()
                             if name == method and (budget == k or name == "All")]
                if not histories:
                    continue
                for key, ax in (("champion_target", axes[0, col]), ("rank_agreement", axes[1, 0]),
                                ("tournament_agreement", axes[1, 1])):
                    if col and key != "champion_target":
                        continue
                    for history in histories:
                        points = [r for r in history if r.get(key) is not None]
                        ax.step([r[field] for r in points], [r[key] for r in points],
                                where="post", color=color, alpha=max(.12, 1/len(histories)), marker=".")
            axes[0, col].set(xlabel=label, ylabel="Champion target payoff · Soft")
        axes[1, 0].set(xlabel="Generation", ylabel="Ranking agreement")
        axes[1, 1].set(xlabel="Generation", ylabel="Diagnostic tournament agreement")
        for ax, metric, label in ((axes[1, 2], "standalone_seconds", "Standalone seconds"),
                                  (axes[2, 0], "target_payoff", "Target payoff"),
                                  (axes[2, 1], "target_regret", "Target regret"),
                                  (axes[2, 2], "training_seconds", "Training seconds")):
            for i, (method, color) in enumerate(colors.items()):
                group = [r for r in runs if r["status"] == "ok" and r["method"] == method
                         and (r["K"] == k or method == "All")]
                if not group:
                    continue
                if metric.startswith("target"):
                    for delta, mode, hatch in ((-.18, "soft", ""), (.18, "hard", "//")):
                        ax.bar(i+delta, np.mean([r[metric+"_"+mode] for r in group]), .35,
                               color=color, hatch=hatch, edgecolor="white")
                else:
                    ax.bar(i, np.mean([r[metric] for r in group]), color=color)
            ax.set(xticks=range(5), xticklabels=["Random", "Medoids", "PB", "PGDM", "All"], ylabel=label)
        fig.legend([plt.Line2D([], [], color=c, lw=3) for c in colors.values()], colors.keys(),
                   loc="outside lower center", ncols=5)
        fig.suptitle(f"Leduc GP · K={k} · Individual trajectories · Solid Soft, hatched Hard")
        for ext in ("png", "pdf"):
            fig.savefig(output/f"comparison-k{k}.{ext}", dpi=170)
        plt.close(fig)


def report(output):
    with (output/".exp2-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg = read(output/"metadata.json")["config"]
        fingerprint = digest(output/"metadata.json")
        runs, curves, pools = [], {}, []
        for i in range(cfg["pools"]):
            folder = output/f"pool-{i}"
            _, pool = load_pool(folder)
            _, info = load_matrix(folder, pool["pool_hash"])
            pools.append(dict(pool=i, pool_seconds=pool["pool_seconds"], **info))
            for path in sorted(folder.glob("runs/*/result.json")):
                row = read(path)
                if row["fingerprint"] != fingerprint or row["pool_hash"] != pool["pool_hash"]:
                    raise ValueError("Run hash mismatch")
                runs.append(row)
                if row["status"] != "ok":
                    continue
                row["standalone_seconds"] = row["training_seconds"]+row["matrix_seconds"]+row["selection_seconds"]
                uses = len(cfg["seeds"])*len(MATRIX_METHODS)*len(cfg["k_values"])
                row["amortized_seconds"] = (row["training_seconds"]+row["matrix_seconds"]/uses
                                            + row["amortized_selection_seconds"])
                curves[i, row["seed"], row["K"], row["method"]] = read(path.parent/"generations.json")
        expected = cfg["pools"]*len(cfg["seeds"])*(1+len(REDUCED)*len(cfg["k_values"]))
        if len(runs) != expected:
            raise ValueError(f"Found {len(runs)} of {expected} runs. Resume exp2 first.")
        summary, paired = summaries(runs, cfg)
        matches = budget_matches(curves, cfg)
        for name, records in (("pools", pools), ("summary", summary), ("paired", paired),
                              ("equal_budget", matches), ("equal_budget_summary", budget_summary(matches)),
                              ("generations", [r for seq in curves.values() for r in seq])):
            if records:
                save_csv(output/(name+".csv"), records)
        plots(output, runs, curves, cfg)
        lines = ["# Leduc GP", "", f"Successful runs {len(curves)}/{expected}.",
                 "Soft is primary. Hard converts the same champion. Tournament comparisons use 100 diagnostic draws.",
                 "Paired differences subtract the named comparator from PGDM on matched seeds. "
                 "Intervals resample pools and nested seeds. One observation has no interval. "
                 "Secondary comparisons are exploratory and unadjusted. Few pools limit generalization.",
                 "", "## Pool diagnostics", ""]
        for pool in pools:
            lines.append(f"- Pool {pool['pool']} has {len(pool['duplicates'])} duplicate pairs, "
                         f"effective rank {pool['effective_rank']:.3f}, profile distance min/median/max "
                         f"{pool['distance_quantiles']}, strength range {min(pool['strength']):.4f} "
                         f"to {max(pool['strength']):.4f} and role-averaged best response {pool['optimum']:.5f}.")
        lines.extend(["", "## Final means", "", "| Method | K | Success | Soft | Hard | Soft regret | Hard regret |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for row in summary:
            if row["pool"] != "aggregate" or row["metric"] != METRICS[0]:
                continue
            means = [r["mean"] for r in summary if r["method"] == row["method"] and r["K"] == row["K"]
                     and r["pool"] == "aggregate" and r["metric"] in METRICS[:4]]
            values = ["NA" if means[j] is None else f"{means[j]:.5f}" for j in (0, 2, 1, 3)]
            lines.append(f"| {row['method']} | {row['K']} | {row['successful']}/{row['attempted']} | "
                         + " | ".join(values)+" |")
        lines.extend(["", "## Primary matched Soft comparison", "",
                      "PGDM-Greedy minus Problem-based-Greedy at the final generation. "
                      "Positive payoff differences favor PGDM. Negative regret differences favor PGDM.", "",
                      "| Pool | K | Metric | Pairs | Difference | 95% interval |",
                      "|---|---:|---|---:|---:|---|"])
        for row in paired:
            if row["method"] != PB_GREEDY or row["metric"] not in ("target_payoff_soft", "target_regret_soft",
                                                                  "rank_agreement", "tournament_agreement"):
                continue
            estimate = "NA" if not row["n"] else f"{row['mean']:.5f}"
            ci = "NA" if row["low"] is None else f"[{row['low']:.5f}, {row['high']:.5f}]"
            lines.append(f"| {row['pool']} | {row['K']} | {row['metric']} | {row['n']} | {estimate} | {ci} |")
        lines.extend(["", f"Of {len(matches)} matched budget comparisons, "
                      f"{sum(m['status']=='no_overlap' for m in matches)} lack overlapping budgets.",
                      "Standalone time includes required matrix construction, selection and training. "
                      "Shared setup, diagnostic and final evaluation costs are recorded separately."])
        lines.extend(f"- Failed {r['pool']} / {r['method']} / {r['K']} / {r['seed']} — {r['failure']}"
                     for r in runs if r["status"] != "ok")
        (output/"report.md").write_text("\n".join(lines)+"\n")
