"""Validate and combine original and incremental Exp2 observations without rewriting either."""
import argparse
from collections import defaultdict
import csv
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np

from evaluation.exp2_report import interval, plt
from evaluation.exp2_winrate import IDENTITY, METRICS as OUTCOMES, MODES
from experiments.exp1 import save_csv, save_json
from experiments.exp2 import MATRIX_METHODS, MEDOIDS, PB_GREEDY, PGDM, REDUCED, digest, read
from experiments.exp2_extend import checked_rows, validate_source

METHODS = (*REDUCED, "All")
STYLES = {
    "Random": ("#687584", "o", "Random"),
    MEDOIDS: ("#c66a00", "s", "Weighted K-medoids"),
    PB_GREEDY: ("#007e70", "^", "Problem-based-Greedy"),
    PGDM: ("#4252ba", "D", "PGDM-Greedy"),
    "All": ("#992858", "*", "All (K=40)"),
}
OUTCOME_METRICS = tuple(f"target_{metric}_{mode}" for mode in MODES
                        for metric in ("payoff", "win", "draw", "loss", "regret"))
METRICS = (*OUTCOME_METRICS, "rank_agreement", "kendall_tau_b", "tournament_agreement",
           "mean_gap_error", "max_gap_error", "support_size", "training_payoff_evals",
           "total_payoff_evals", "training_seconds", "selection_seconds", "matrix_seconds",
           "diagnostic_seconds", "final_seconds", "standalone_seconds", "amortized_seconds")


def key(row):
    return int(row["pool"]), row["method"], int(row["K"]), int(row["seed"])


def check_lineage(base, extension):
    first, second = [read(folder/"metadata.json") for folder in (base, extension)]
    if (second["base_fingerprint"] != digest(base/"metadata.json")
            or second["base_runs"] != digest(base/"runs.csv")
            or second["methods"] != list(REDUCED)):
        raise ValueError("Extension does not match this base experiment")
    validate_source(first, second)
    for meta in (first, second):
        expected = sha256(json.dumps(meta["config"], sort_keys=True).encode()).hexdigest()
        if expected != meta["config_hash"]:
            raise ValueError("Configuration hash mismatch")
    old, new = first["config"], second["config"]
    if (dict(new, k_values=old["k_values"]) != old or set(new["k_values"]) & {*old["k_values"], 40}):
        raise ValueError("Experiment design mismatch or overlapping budgets")
    for name, expected in second["reused_hashes"].items():
        if any(digest(folder/name) != expected for folder in (base, extension)):
            raise ValueError(f"Reused input changed: {name}")
    return dict(old, k_values=sorted(old["k_values"]+new["k_values"]))


def attach_outcomes(root, rows):
    """Only merge exactly matched final champions with validated outcomes."""
    info = read(root/"winrate/metadata.json")
    if info["original_fingerprint"] != digest(root/"metadata.json"):
        raise ValueError("Outcome fingerprint mismatch")
    with (root/"winrate/winrates.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    wins = {key(r): r for r in records}
    if len(wins) != len(records) or len(wins) != info["successful"]:
        raise ValueError("Outcome count mismatch")
    for row in rows:
        if row["status"] != "ok":
            continue
        record = wins.pop(key(row), None)
        if record is None or any(str(row[k]) != record[k] for k in IDENTITY):
            raise ValueError(f"Missing or mismatched outcome for {key(row)}")
        run_id = f"pool-{row['pool']}/runs/{row['method']}-k{row['K']}-s{row['seed']}"
        champion = digest(root/run_id/"champions.json")
        if (record["run_id"] != run_id or record["champion_hash"] != champion
                or info["champion_hashes"][run_id] != champion):
            raise ValueError(f"Champion mismatch for {run_id}")
        row.update(run_id=run_id, champion_hash=champion)
        for mode in MODES:
            values = [float(record[f"target_{metric}_{mode}"]) for metric in OUTCOMES]
            if (not np.isfinite(values).all() or min(values[:3]) < 0
                    or abs(sum(values[:3])-1.) > 1e-9
                    or abs(values[3]-row[f"target_payoff_{mode}"]) > 1e-9):
                raise ValueError(f"Invalid outcome for {run_id}")
            for metric, value in zip(OUTCOMES[:3], values[:3]):
                row[f"target_{metric}_{mode}"] = value
    if wins:
        raise ValueError("Unexpected extra outcome rows")


def collect(base, extension):
    cfg = check_lineage(base, extension)
    rows = []
    initial = {}
    uses = len(MATRIX_METHODS)*len(cfg["seeds"])*len(cfg["k_values"])
    for root, source in ((base, "original"), (extension, "additional")):
        batch = checked_rows(root, read(root/"metadata.json")["config"], source == "original")
        attach_outcomes(root, batch)
        for r in batch:
            r["source"] = source
            if r["status"] != "ok":
                continue
            if initial.setdefault(r["gp_seed"], r["initial_hash"]) != r["initial_hash"]:
                raise ValueError(f"Mismatched initial population for {key(r)}")
            r["standalone_seconds"] = r["training_seconds"]+r["selection_seconds"]+r["matrix_seconds"]
            r["amortized_seconds"] = (r["training_seconds"]+r["amortized_selection_seconds"]
                                      + r["matrix_seconds"]/uses)
        rows.extend(batch)
    return cfg, sorted(rows, key=key)


def estimates(rows, cfg):
    summary, paired = [], []
    for scope in [*range(cfg["pools"]), "aggregate"]:
        conditions = defaultdict(dict)
        for row in rows:
            if scope in (row["pool"], "aggregate"):
                conditions[row["method"], row["K"]][row["pool"], row["seed"]] = row
        for (method, k), group in sorted(conditions.items()):
            for metric in METRICS:
                base = dict(pool=scope, K=k, method=method, metric=metric, attempted=len(group))
                observations = defaultdict(list)
                for (pool, _), row in group.items():
                    if row["status"] == "ok" and row.get(metric) is not None:
                        observations[pool].append(row[metric])
                summary.append(dict(base, **interval(observations)))
                if method == PGDM:
                    continue
                for budget in cfg["k_values"] if method == "All" else [k]:
                    differences = defaultdict(list)
                    for pair, row in group.items():
                        candidate = conditions[PGDM, budget][pair]
                        if (candidate["status"] == row["status"] == "ok"
                                and all(r.get(metric) is not None for r in (candidate, row))):
                            differences[pair[0]].append(candidate[metric]-row[metric])
                    paired.append(dict(base, K=budget, comparator_K=k, contrast="PGDM-Greedy minus method",
                                       **interval(differences)))
    return summary, paired


def panel(ax, lookup, budgets, metric, title, percent=False):
    ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
    for method in METHODS:
        color, marker, label = STYLES[method]
        xs = [40] if method == "All" else budgets
        points = [lookup[method, k, metric]["mean"] for k in xs]
        if method == "All" and points[0] is not None:
            ax.axhline(points[0], color=color, lw=1.4, ls="--", alpha=.85)
        ax.plot(xs, points, color=color, marker=marker, label=label, linewidth=1.9,
                markersize=10 if method == "All" else 5, markeredgecolor="white", markeredgewidth=.6)
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    elif metric.endswith("evals"):
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_ylim(bottom=0)
    elif metric.endswith("seconds"):
        ax.set_ylim(bottom=0)
    ax.set_xticks([*budgets, 40])
    ax.set_xlim(min(budgets)-1, 41)
    ax.grid(axis="y", alpha=.25)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=5, labelsize=9)


def plots(output, summary, cfg):
    lookup = {(r["method"], r["K"], r["metric"]): r for r in summary if r["pool"] == "aggregate"}
    for mode in (*MODES, "cost"):
        if mode == "cost":
            title = "Computational cost across opponent budgets"
            specs = [("total_payoff_evals", "Payoff evaluations including matrix"),
                     ("training_payoff_evals", "Training payoff evaluations"),
                     ("support_size", "Positive-weight opponents"),
                     ("selection_seconds", "Standalone selection (s)"),
                     ("training_seconds", "GP training (s)"),
                     ("amortized_seconds", "Amortized total (s)")]
            note = "Time excludes diagnostics and final evaluation. Amortized totals share the matrix and deterministic selections."
        else:
            title = f"Leduc Poker    /    {mode.title()} champion evaluation"
            specs = [(f"target_payoff_{mode}", "Expected chips per hand"),
                     (f"target_win_{mode}", "Win rate per hand", True),
                     (f"target_regret_{mode}", "Target regret (chips)"),
                     ("rank_agreement", "Final Soft population rank agreement", True),
                     ("total_payoff_evals", "Payoff evaluations including matrix"),
                     ("standalone_seconds", "Standalone total (s)")]
            note = "Final ranking and cost describe the same Soft training run. The dashed reference is All at K = 40."
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        for ax, spec in zip(axes.flat, specs):
            panel(ax, lookup, cfg["k_values"], *spec)
        fig.subplots_adjust(left=.065, right=.98, top=.825, bottom=.135, wspace=.25, hspace=.37)
        fig.text(.055, .94, title, weight="bold", fontsize=19, color="#203350")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .895),
                   ncols=5, frameon=False)
        fig.text(.5, .074, "Opponent budget K", ha="center", fontsize=11)
        fig.text(.5, .028, note, ha="center", color="#475466", fontsize=10)
        for ext in ("png", "pdf"):
            fig.savefig(output/f"all_k_{mode}.{ext}", dpi=180)
        plt.close(fig)


def versus_all(rows, budgets):
    """Compute within-seed differences before drawing the hierarchical bootstrap."""
    controls = {(r["pool"], r["seed"]): r for r in rows if r["method"] == "All" and r["status"] == "ok"}
    series = defaultdict(list)
    for row in rows:
        if row["status"] == "ok" and row["method"] in REDUCED:
            series[row["method"], row["K"]].append(row)
    estimates = []
    for method in REDUCED:
        for k in budgets:
            for metric in ("target_payoff_soft", "target_win_soft", "target_regret_soft",
                           "target_payoff_hard", "target_win_hard", "target_regret_hard",
                           "rank_agreement", "total_payoff_evals", "standalone_seconds"):
                sample = defaultdict(list)
                for row in series[method, k]:
                    control = controls.get((row["pool"], row["seed"]))
                    if control and row.get(metric) is not None and control.get(metric) is not None:
                        sample[row["pool"]].append(row[metric] - control[metric])
                estimates.append(dict(method=method, K=k, metric=metric, contrast="method minus All",
                                      **interval(sample)))
    return estimates


def plot_differences(output, contrasts, budgets):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    labels = (("target_payoff_soft", "Expected chips per hand", 1),
              ("target_win_soft", "Win rate (percentage points)", 100),
              ("rank_agreement", "Rank agreement (percentage points)", 100),
              ("total_payoff_evals", "Payoff evaluations (thousands)", .001))
    for ax, (metric, title, factor) in zip(axes.flat, labels):
        ax.axhline(0, color=STYLES["All"][0], ls="--", lw=1.4)
        for i, method in enumerate(REDUCED):
            group = [r for r in contrasts if r["method"] == method and r["metric"] == metric and r["n"]]
            color, marker, label = STYLES[method]
            for point in group:
                if point["low"] is not None:
                    ax.vlines(budgets.index(point["K"])+(i-1.5)*.18, point["low"]*factor,
                              point["high"]*factor, color=color, alpha=.8, lw=1.7)
            ax.scatter([budgets.index(r["K"])+(i-1.5)*.18 for r in group], [r["mean"]*factor for r in group],
                       color=color, marker=marker, label=label, edgecolors="white", linewidths=.6, zorder=3, s=42)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=10)
        ax.set_xticks(range(len(budgets)), budgets)
        ax.grid(axis="y", alpha=.25)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=5)
    fig.subplots_adjust(left=.08, right=.97, top=.825, bottom=.135, wspace=.2, hspace=.37)
    fig.text(.065, .94, "Soft policies    /    Paired differences from All (K=40)", weight="bold",
             fontsize=19, color="#203350")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="center", bbox_to_anchor=(.5, .895),
               ncols=4, frameon=False)
    fig.text(.5, .074, "Opponent budget K", ha="center", fontsize=11)
    fig.text(.5, .028, "Reduced method minus All, matched by pool and seed. Lines show exploratory 95% hierarchical bootstrap intervals.",
             ha="center", color="#475466", fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(output/f"versus_all.{ext}", dpi=180)
    plt.close(fig)


def report(base, extension, output):
    if output.resolve() in (base.resolve(), extension.resolve()):
        raise ValueError("Use a separate combined output directory")
    cfg, rows = collect(base, extension)
    summary, paired = estimates(rows, cfg)
    output.mkdir(parents=True, exist_ok=True)
    with (output/".lock").open("a") as lock, TemporaryDirectory(dir=output) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        work = Path(tmp)
        for name, data in (("runs", rows), ("summary", summary), ("paired", paired)):
            save_csv(work/f"{name}.csv", data)
        plots(work, summary, cfg)
        contrasts = versus_all(rows, cfg["k_values"])
        save_csv(work/"versus_all.csv", contrasts)
        plot_differences(work, contrasts, cfg["k_values"])
        sources = {name: {file: digest(folder/file) for file in
                          ("metadata.json", "runs.csv", "winrate/metadata.json", "winrate/winrates.csv")}
                   for name, folder in (("original", base), ("additional", extension))}
        successful = sum(r["status"] == "ok" for r in rows)
        save_json(work/"metadata.json", dict(config=cfg, sources=sources, report_hash=digest(Path(__file__)),
                                             attempted=len(rows), successful=successful, bootstrap_draws=2000,
                                             bootstrap_seed=570))
        lines = ["# Exp2 across opponent budgets", "", f"Completed {successful}/{len(rows)} runs.",
                 "The original All policies supply a single K=40 reference across budgets. "
                 "The same Soft-trained champion is converted to Hard. Ranking agreement refers to "
                 "the final Soft population of each run. Costs cover training, selection and required matrix work. "
                 "Wall times were measured in separate batches and can depend on machine load.",
                 "", "Means weight pools equally. Summary and paired CSVs include pool-specific results "
                 "and 95% intervals from resampling pools and nested seeds. Paired differences are "
                 "PGDM minus the named method at matched seeds. With three pools, contrasts are exploratory.",
                 "", "![Soft results](all_k_soft.png)", "", "![Hard results](all_k_hard.png)", "",
                 "![Costs](all_k_cost.png)", "", "![Paired differences versus All](versus_all.png)", "",
                 "In versus_all.csv and the last figure, differences are reduced method minus All. "
                 "These intervals use the same seed and pool matching and are not multiplicity adjusted.",
                 "", "## Soft outcomes", "",
                 "| K | Method | Runs | Payoff | Win | Regret | Ranking | Evaluations | Seconds |",
                 "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        index = {(r["method"], r["K"], r["metric"]): r for r in summary if r["pool"] == "aggregate"}
        for k in [*cfg["k_values"], 40]:
            for method in (["All"] if k == 40 else REDUCED):
                cells = []
                for metric, fmt in (("target_payoff_soft", ".4f"), ("target_win_soft", ".2%"),
                                    ("target_regret_soft", ".4f"), ("rank_agreement", ".2%"),
                                    ("total_payoff_evals", ",.0f"), ("standalone_seconds", ".3f")):
                    item = index[method, k, metric]
                    cells.append(format(item["mean"], fmt) if item["n"] else "NA")
                lines.append(f"| {k} | {method} | {item['n']} | " + " | ".join(cells)+" |")
        (work/"report.md").write_text("\n".join(lines)+"\n")
        for path in sorted(work.iterdir(), key=lambda p: p.name == "metadata.json"):
            path.replace(output/path.name)
    print(f"Combined {successful}/{len(rows)} runs at {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--additional", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report(args.base, args.additional, args.output)
