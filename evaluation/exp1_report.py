"""Generate Experiment 1 paper outputs using only the persisted raw results."""

from collections import Counter, defaultdict
import csv
import fcntl
import json

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np

from experiments.exp1 import METHODS, RANKING, save_csv
from selection.exp1 import GREEDY_PREFIX, PB_GREEDY, PGDM


PGDM_REFERENCES = (PB_GREEDY, "K-medoids-cluster-mass", "Problem-based-probe")
CONTROLLED = {(PGDM, PB_GREEDY), ("Problem-based-probe", PB_GREEDY),
              (PGDM, "K-medoids-cluster-mass")}
GAP_METRICS = ("full_gap_error", "gap_certified_fraction", "mean_gap_crm")
PAYOFF_ERRORS = ("probe_payoff_error", "full_payoff_error")
MATCHED = ("rank_agreement", "target_regret", "w1", "w_rank", "max_gap_error",
           "certified_fraction", "ranking_certified_fraction", "selection_seconds")
PERFORMANCE = PAYOFF_ERRORS + GAP_METRICS + ("timeout_rate", "w1", "w_rank", "radius", "radius_rank", "representative_count",
               "max_gap_error", "ranking_certified_fraction", "mean_crm", "mean_ranking_crm",
               "mean_crm_lower_bound", "mean_ranking_crm_lower_bound",
               "solver_success_rate", "target_regret", "ordinary_regret", "target_payoff", "optimum_attained",
               "excess_regret_vs_exact", "rank_agreement", "kendall_tau_b", "target_ties", "training_ties", "strict_reversal_rate",
               "certified_fraction", "radius_certified_fraction", "support_size",
               "worst_br_target_payoff")
RUNTIME = ("matrix_seconds", "distance_seconds", "evaluation_seconds", "selection_seconds", "lower_level_seconds", "total_seconds")
SOLVER_RUNTIME = ("pb_greedy_lp_calls", "pb_greedy_lp_seconds", "pgdm_lp_calls", "pgdm_lp_seconds", "failed_wall_seconds", "solver_seconds", "milp_seconds", "transport_lp_seconds",
                  "milp_calls", "transport_lp_calls")
RUNTIME += SOLVER_RUNTIME
METRICS = PERFORMANCE + RUNTIME + (
    "ranking_bound_violation", "crm_violation", "weighted_mean_distance", "ranking_mean_distance", "w1_action", "mean_gap_error", "gap_bound", "radius_bound",
    "simplex_regret_bound", "gap_bound_violation",
    "radius_bound_violation", "simplex_bound_violation")
STYLES = dict(zip(METHODS, zip(
    ("#606060", "#a54b0b", "#8754a1", "#1479aa", "#1a7853", "#ce8215", "#485bc5", "#b74b32", "#41337a", "#cf4491", "#008c98", "#0058a8", "#b14500", "#a22645", "#202020"),
    ("o", "^", "v", "s", "D", "<", ">", "p", "d", "*", "h", "H", "8", "P", "X"))))


def number(value):
    if value in ("", None):
        return None
    if value in ("True", "False"):
        return float(value == "True")
    return float(value)


def aggregate(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = (row["family"], int(row["m"]), int(row["N"]),
               int(row["K"]) if row["K"] else None, row["method"])
        groups[key][row["instance_id"]].append(row)
    return groups


def instance_metric(group, metric):
    values = [timed_metric(row, metric) for row in group]
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def timed_metric(row, metric):
    if metric == "timeout_rate":
        return float(str(row["solver_status"]) == "1" and "time" in row.get("failure", "").lower())
    if metric == "solver_success_rate":
        return float(row["solver_status"] == "ok")
    if metric in RUNTIME and row.get("timing_source") == "reused":
        return None
    if row["solver_status"] != "ok" and metric not in (*SOLVER_RUNTIME, "selection_seconds"):
        return None
    return number(row.get(metric))


def interval(values, resamples, seed):
    if not values:
        return dict(mean=None, ci_low=None, ci_high=None)
    sample = np.asarray(values)
    mean = float(sample.mean())
    if len(sample) == 1:
        return dict(mean=mean, ci_low=None, ci_high=None)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(sample), size=(resamples, len(sample)))
    low, high = np.quantile(sample[draws].mean(axis=1), (0.025, 0.975))
    return dict(mean=mean, ci_low=float(low), ci_high=float(high))


def statistics(groups, cfg):
    summary, paired = [], []
    resamples, seed = cfg["bootstrap_resamples"], cfg["bootstrap_seed"]
    for (family, m, n, k, method), instances in groups.items():
        base = dict(family=family, m=m, N=n, K=k, method=method)
        failures = sum(row["solver_status"] != "ok" for group in instances.values() for row in group)
        runs = sum(map(len, instances.values()))
        for metric in METRICS:
            values = [instance_metric(group, metric) for _, group in sorted(instances.items())]
            available = [value for value in values if value is not None]
            missing_runs = sum(timed_metric(row, metric) is None
                               for group in instances.values() for row in group)
            summary.append(dict(base, metric=metric, n_instances=len(available),
                                missing_instances=len(instances) - len(available),
                                runs=runs, missing_runs=missing_runs, solver_failures=failures,
                                **interval(available, resamples, seed)))

        if k is None:
            continue
        # Keep the original Proposed comparisons and match each ranking objective.
        references = ["Proposed"]
        if method in RANKING and RANKING[method] != "Proposed":
            references.append(RANKING[method])
        if method == PGDM:
            references.extend(r for r in PGDM_REFERENCES if (family, m, n, k, r) in groups)
        if method == "Problem-based-probe" and (family, m, n, k, PB_GREEDY) in groups:
            references.append(PB_GREEDY)
        for reference in references:
            baseline = groups.get((family, m, n, k, reference), {})
            comparator = instances
            label = method
            if method == "Proposed":
                comparator = groups.get((family, m, n, None, "All"), {})
                label = "All"
            if not comparator or not baseline:
                continue
            common = sorted(comparator.keys() & baseline.keys())
            metrics = (*MATCHED, *PAYOFF_ERRORS)
            if method == PGDM or reference == PB_GREEDY:
                metrics += (*GAP_METRICS, "target_payoff", "kendall_tau_b", "strict_reversal_rate",
                            "optimum_attained", "support_size")
            for metric in metrics:
                differences = []
                for name in common:
                    # Keep attempted times in summaries, but pair successful runs only.
                    value = instance_metric([r for r in comparator[name] if r["solver_status"] == "ok"], metric)
                    control = instance_metric([r for r in baseline[name] if r["solver_status"] == "ok"], metric)
                    if value is not None and control is not None:
                        differences.append(value - control)
                paired.append(dict(base, method=label, metric=metric, reference=reference,
                                   n_instances=len(differences),
                                   missing_instances=len(comparator.keys() | baseline.keys()) - len(differences),
                                   **interval(differences, resamples, seed)))
    return summary, paired


def save_figure(fig, path):
    for extension in ("pdf", "png"):
        fig.savefig(path.with_suffix(f".{extension}"), dpi=300)
    plt.close(fig)


def apply_style(fig, axes):
    handles, labels = {}, {}
    for axis in axes.flat:
        for handle, label in zip(*axis.get_legend_handles_labels()):
            if label not in labels:
                handles[label] = handle
                labels[label] = label
    if labels:
        fig.legend(handles.values(), labels.values(), loc="outside upper center",
                   ncols=min(3, len(labels)), fontsize=8, frameon=False)


def plot_metrics(summary, facets, ks, figure_dir, name, specifications, methods=METHODS):
    fig, axes = plt.subplots(len(facets), len(specifications), squeeze=False,
                            figsize=(4.1 * len(specifications), 3.1 * len(facets) + 0.6),
                            layout="constrained")
    indexed = {(row["family"], row["m"], row["N"], row["method"], row["metric"], row["K"]): row
               for row in summary}
    for row_index, (family, m, n) in enumerate(facets):
        for col, (metric, label) in enumerate(specifications):
            axis = axes[row_index, col]
            for method in methods:
                points = [indexed.get((family, m, n, method, metric, k if method != "All" else None))
                          for k in ks]
                means = [point["mean"] if point and point["mean"] is not None else np.nan for point in points]
                if not np.isfinite(means).any():
                    continue
                color, marker = STYLES[method]
                axis.plot(ks, means, color=color, marker=marker, markersize=4,
                          linestyle="--" if method == "All" else "-", label=method)
                if name in ("optimality_gap", "runtime"):
                    lower = [point["ci_low"] if point and point["ci_low"] is not None else np.nan
                             for point in points]
                    upper = [point["ci_high"] if point and point["ci_high"] is not None else np.nan
                             for point in points]
                    axis.fill_between(ks, lower, upper, color=color, alpha=0.10)
            axis.set_title(f"{family} · m={m} · N={n}")
            axis.set_ylabel(label)
            axis.set_xlabel("Opponent budget K")
            axis.set_xticks(ks)
            axis.grid(alpha=0.2)
            if not axis.lines:
                axis.text(0.5, 0.5, "No available estimates", transform=axis.transAxes, ha="center")
    apply_style(fig, axes)
    save_figure(fig, figure_dir / name)


def scatter(rows, cfg, figure_dir):
    """Use the first seed per family and nearest configured settings when smoke omits the preset."""
    m = min(cfg["action_counts"], key=lambda value: (abs(value - cfg["scatter"]["action_count"]), value))
    k = min(cfg["k_values"], key=lambda value: (abs(value - cfg["scatter"]["k"]), value))
    present = {row["method"] for row in rows}
    methods = [method for method in METHODS if method in present]
    fig, axes = plt.subplots(len(cfg["families"]), len(methods), squeeze=False,
                            figsize=(2.55 * len(methods), 2.65 * len(cfg["families"])),
                            sharex=True, sharey=True, layout="constrained")
    first_seed = cfg["instance_seeds"][0]
    points = {}
    for row in rows:
        if (row["instance_seed"] == first_seed and row["m"] == m and row["K"] in (k, None)):
            points.setdefault((row["family"], row["method"]), row)
    scores = [score for row in points.values() for key in ("training_scores", "target_scores")
              for score in row.get(key, ())]
    extent = max(map(abs, scores), default=1.0)
    extent = 1.08 * extent if extent else 1.0
    for index, family in enumerate(cfg["families"]):
        for column, method in enumerate(methods):
            axis = axes[index, column]
            axis.plot([-extent, extent], [-extent, extent], color="0.7", lw=0.8)
            row = points.get((family, method), {})
            if "training_scores" in row:
                color, marker = STYLES[method]
                axis.scatter(row["target_scores"], row["training_scores"], c=color, marker=marker, s=18)
            else:
                axis.text(0.5, 0.08, "Unavailable", transform=axis.transAxes, ha="center")
            axis.set_title(method.replace("-ranking-", "-ranking\n"), fontsize=9)
            axis.set_xlim(-extent, extent)
            axis.set_ylim(-extent, extent)
            axis.set_aspect("equal")
            if not column:
                axis.set_ylabel(f"{family}\nTraining score")
            if index == len(cfg["families"]) - 1:
                axis.set_xlabel("Target score")
    suffix = "; first Random replicate" if "Random" in present else ""
    fig.suptitle(f"First configured seed ({first_seed}), m={m}, K={k}{suffix}")
    save_figure(fig, figure_dir / "ranking_scatter")
    return m, k, first_seed


def latex_escape(value):
    escapes = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_",
               "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
               "\\": r"\textbackslash{}"}
    return "".join(escapes.get(char, char) for char in str(value))


def table(rows, path, caption):
    save_csv(path.with_suffix(".csv"), rows)
    columns = ("family", "m", "N", "K", "method", "metric", "n_instances", "mean", "ci_low", "ci_high")

    def cell(value):
        if value is None:
            return "NA"
        return latex_escape(f"{value:.4g}" if isinstance(value, float) else value)

    header = r"Family & $m$ & $N$ & $K$ & Method & Metric & $n$ & Mean & CI low & CI high \\"
    lines = [r"% Requires \usepackage{longtable}", r"\begingroup", r"\scriptsize",
             r"\setlength{\tabcolsep}{2.5pt}",
             r"\begin{longtable}{lrrrlp{0.25\linewidth}rrrr}",
             r"\caption{" + latex_escape(caption) + r"} \\",
             r"\hline", header, r"\hline", r"\endfirsthead",
             r"\hline", header, r"\hline", r"\endhead"]
    lines.extend(" & ".join(cell(row[key].replace("_", " ") if key == "metric" else row[key])
                           for key in columns) + r" \\" for row in rows)
    lines.extend((r"\hline", r"\end{longtable}", r"\endgroup"))
    path.with_suffix(".tex").write_text("\n".join(lines) + "\n")


def findings(output, description, rows, summary, used_scatter):
    cfg = description["config"]
    present = {row["method"] for row in rows}
    completed = [row for row in rows if row["solver_status"] == "ok"]
    failures = Counter(row["solver_status"] for row in rows if row["solver_status"] != "ok")
    violations = {metric: sum(row.get(metric) == "True" for row in completed)
                  for metric in ("gap_bound_violation", "radius_bound_violation", "simplex_bound_violation",
                                 "ranking_bound_violation", "crm_violation")}
    tolerance = cfg["payoff_tolerance"]
    negative = sum(float(row["target_regret"]) < -tolerance for row in completed)
    below_optimistic = sum(row.get("excess_regret_vs_exact") not in ("", None)
                           and float(row["excess_regret_vs_exact"]) < -tolerance for row in completed)
    lines = [
        "# Experiment 1 results", "",
        f"Configuration hash `{description['config_hash']}`.",
        f"Completed {len(completed)} of {len(rows)} trials across "
        f"{len({row['instance_id'] for row in rows})} instances.", "",
        f"Solver failures by status — {dict(failures) if failures else 'none'}.",
        f"Numerical violations — finite-row transport {violations['gap_bound_violation']}, "
        f"Cluster-mass radius {violations['radius_bound_violation']}, "
        f"full-simplex transport {violations['simplex_bound_violation']}.",
        f"Same-distribution gap or transport violations {violations['ranking_bound_violation']}, "
        f"CRM violations {violations['crm_violation']}.",
        f"Target regrets below zero — {negative}.",
        "Methods included — " + ", ".join(method for method in METHODS if method in present) + ".",
        f"Payoff comparison tolerance {cfg['payoff_tolerance']:g}. "
        f"Solver feasibility tolerance {cfg['solver_feasibility_tolerance']:g}.",
        f"Target ranking ties occurred in {len({row['instance_id'] for row in completed if int(row['target_ties'])})} "
        "instances. Undefined rank metrics are recorded as missing.", "",
    ]
    if any({method, ref} <= present for method, ref in RANKING.items()):
        lines.append("statistics/distance_ablation.csv reports ranking minus payoff at matched objectives.")
    if "Problem-based-full" in present:
        lines.append("Problem-based-full uses C as a full-information reference.")
    if "Exact" in present:
        lines.extend(("", "## Exact benchmark saturation", "",
                      f"Regrets below the optimistic benchmark — {below_optimistic}.",
                      "| Family | Actions | K | Target optimum reached | Instances with benchmark | Mean optimistic regret |",
                      "|---|---:|---:|---:|---:|---:|"))
        attainment = {(row["family"], row["m"], row["K"]): row for row in summary
                      if row["method"] == "Exact" and row["metric"] == "optimum_attained"}
        for row in summary:
            if row["method"] != "Exact" or row["metric"] != "target_regret":
                continue
            hit = attainment[(row["family"], row["m"], row["K"])]
            fraction = "NA" if hit["mean"] is None else f"{hit['mean']:.1%}"
            mean = "NA" if row["mean"] is None else f"{row['mean']:.6g}"
            lines.append(f"| {row['family']} | {row['m']} | {row['K']} | {fraction} | {row['n_instances']} | {mean} |")
        differing = sum(row["method"] == "Exact" and
                        float(row["ordinary_regret"]) - float(row["target_regret"]) > cfg["payoff_tolerance"]
                        for row in completed)
        lines.append(f"Ordinary tie handling increased regret in {differing} completed Exact trials.")
    m, k, seed = used_scatter
    lines.extend(("",
                  f"The scatter uses the first configured seed {seed} at m={m}, K={k}. "
                  "If the preset is absent, it uses the nearest configured value in each dimension.",
                  "", "Intervals bootstrap whole instances within each family and action size. "
                  "Pairs with missing values are excluded from paired comparisons. "
                  "Total runtime sums matrix construction, selection and the best-response solve. "
                  "Solver timings reflect actual calls, include timed failures and exclude imported trials. "
                  "Evaluation overhead is separate.",
                  "", "Production settings require review, including benchmark saturation, game sizes and repeat counts."))
    for method, prefix in GREEDY_PREFIX.items():
        trials = [row for row in rows if row["method"] == method]
        if not trials:
            continue
        lines.extend(("", f"## {method}", "",
                      "The LP limit applies per call. Selection times include interrupted searches. "
                      "Only completed trials enter performance summaries. K=N directly returns the target. "
                      "The direct certificate uses the probe gap error for every method.", "",
                      "| K | Trials | Successful | Timeouts | Shortcuts | LP calls |",
                      "|---:|---:|---:|---:|---:|---:|"))
        for k in sorted(cfg["k_values"]):
            group = [r for r in trials if int(r["K"]) == k]
            lines.append(f"| {k} | {len(group)} | {sum(r['solver_status']=='ok' for r in group)} | "
                         f"{int(sum(timed_metric(r, 'timeout_rate') for r in group))} | "
                         f"{sum(r.get(prefix + '_shortcut')=='True' for r in group)} | "
                         f"{sum(int(r[prefix + '_lp_calls']) for r in group)} |")
    comparisons = [(method, ref) for method, ref in sorted(CONTROLLED) if {method, ref} <= present]
    if comparisons:
        lines.extend(("", "## Controlled comparisons", "",
                      "Differences use common successful instances. K=N controls are separate from compression."))
        for method, ref in comparisons:
            lines.append(f"- {method} minus {ref}")
    (output / "report.md").write_text("\n".join(lines) + "\n")


def report(output):
    if not (output / "raw" / "runs.csv").is_file():
        raise FileNotFoundError(f"No completed Experiment 1 raw results in {output}")
    with (output / ".exp1-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        description = json.loads((output / "metadata.json").read_text())
        cfg = description["config"]
        with (output / "raw" / "runs.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        with (output / "raw" / "distributions.jsonl").open() as stream:
            distributions = [json.loads(line) for line in stream]
        keys = ("instance_id", "method", "K", "selection_seed")
        if not rows or len(rows) != len(distributions) or any(
            any(row[key] != ("" if distribution[key] is None else str(distribution[key])) for key in keys)
            for row, distribution in zip(rows, distributions)
        ):
            raise ValueError("Raw run and distribution records are incomplete")
        if any(row["config_hash"] != description["config_hash"] for row in rows + distributions):
            raise ValueError("Raw data does not match metadata")
        present = {row["method"] for row in rows}
        if "methods" in cfg and present != set(cfg["methods"]):
            raise ValueError("Raw methods do not match metadata")
        summary, paired = statistics(aggregate(rows), cfg)
        for name in ("statistics", "figures", "tables"):
            (output / name).mkdir(exist_ok=True)
        save_csv(output / "statistics" / "summary.csv", summary)
        if paired:
            save_csv(output / "statistics" / "paired_comparisons.csv", paired)
        facets = [(family, m, cfg["population_size"]) for family in cfg["families"]
                  for m in cfg["action_counts"]]
        figures, ks = output / "figures", sorted(cfg["k_values"])
        for name, metrics in {
            "payoff_approximation": (("probe_payoff_error", "Probe payoff error (A)"),
                                     ("full_payoff_error", "Full-simplex payoff error (C)")),
            "representativeness": (("radius", "Coverage radius"), ("w1", "Wasserstein distance")),
            "ranking_agreement": (("rank_agreement", "Strict rank agreement"),
                                  ("certified_fraction", "Certified pair fraction"),
                                  ("radius_certified_fraction", "Radius-certified pair fraction")),
            "bound_verification": (("max_gap_error", "Maximum observed gap error"),
                                   ("gap_bound", "Finite-row transport bound"),
                                   ("radius_bound", "Cluster-mass radius bound"),
                                   ("simplex_regret_bound", "Full-simplex regret bound")),
            "optimality_gap": (("target_regret", "Target regret"),
                               ("ordinary_regret", "Regret under ordinary tie rule")),
            "runtime": (("selection_seconds", "Selection / weighting (s)"),
                        ("solver_seconds", "Solver calls (s)"),
                        ("total_seconds", "Total runtime (s)")),
        }.items():
            if not present.intersection(RANKING.values()):
                metrics = tuple(item for item in metrics if item[0] not in ("radius_certified_fraction", "radius_bound"))
            plot_metrics(summary, facets, ks, figures, name, metrics)
        pgdm_pairs = [r for r in paired if r["method"] == PGDM and r["reference"] in PGDM_REFERENCES]
        if pgdm_pairs:
            save_csv(output / "statistics" / "pgdm_comparisons.csv", pgdm_pairs)
        if any("full_gap_error" in row for row in rows):
            plot_metrics(summary, facets, ks, figures, "gap_discrepancy",
                         (("max_gap_error", "Probe gap error (A)"), ("full_gap_error", "Full gap error (C)"),
                          ("gap_certified_fraction", "Direct certified fraction"), ("target_payoff", "Target payoff")))
        controlled = [r for r in paired if (r["method"], r["reference"]) in CONTROLLED]
        if controlled:
            for label, full in (("compression", False), ("full_budget", True)):
                subset = [r for r in controlled if (r["K"] == r["N"]) == full]
                if subset:
                    save_csv(output / "statistics" / f"greedy_{label}.csv", subset)
            compressed = [k for k in ks if k < cfg["population_size"]]
            if compressed:
                plot_metrics(summary, facets, compressed, figures, "greedy_compression",
                             (("probe_payoff_error", "Probe payoff error"), ("max_gap_error", "Probe gap error"),
                              ("target_regret", "Target regret"), ("selection_seconds", "Attempted selection (s)")),
                             (PGDM, PB_GREEDY, "Problem-based-probe", "K-medoids-cluster-mass"))
        matched = [r for r in paired if r["method"] in RANKING and RANKING[r["method"]] == r["reference"]]
        if matched:
            save_csv(output / "statistics" / "distance_ablation.csv", matched)
            methods = tuple(dict.fromkeys(r[key] for r in matched for key in ("reference", "method")))
            for name, labels in (("distance_outcomes", ("Rank agreement", "Target regret", "W pay", "W rank")),
                                 ("distance_certificates", ("Maximum gap error", "Payoff certified fraction",
                                                            "Ranking certified fraction", "Standalone selection (s)"))):
                keys = MATCHED[:4] if name == "distance_outcomes" else MATCHED[4:]
                plot_metrics(summary, facets, ks, figures, name, list(zip(keys, labels)), methods)
            table([r for r in summary if r["method"] in methods and r["metric"] in MATCHED],
                  output / "tables" / "distance_ablation", "Matched cluster-mass methods by objective and metric.")
        used_scatter = scatter(distributions, cfg, figures)
        performance_caption = (
            "Instance means and paired-design bootstrap 95% intervals. "
            "Target regret is the optimum under the uniform target minus the selected best response. "
            "Ordinary ties choose the lowest action index within tolerance. "
            + ("Exact target regret uses the optimistic best response." if "Exact" in present else ""))
        runtime_caption = (
            "Seconds with bootstrap 95% intervals across instances. Total sums matrix construction, "
            "selection and the lower-level solve. Solver timings include attempted calls and exclude imports. "
            "The lower level selects the smallest maximizing action index within tolerance.")
        for file, metrics, caption in (("performance", PERFORMANCE, performance_caption),
                                       ("runtime", RUNTIME, runtime_caption)):
            table([row for row in summary if row["metric"] in metrics], output / "tables" / file, caption)
        findings(output, description, rows, summary, used_scatter)
