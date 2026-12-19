"""Matched native win-rate estimates. Equal pool weights, paired before resampling."""
from collections import defaultdict
from pathlib import Path
import csv
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.ticker import PercentFormatter

from evaluation.exp2_combined import STYLES
from evaluation.exp2_report import interval, plt
from experiments.exp1 import save_csv, save_json
from experiments.exp2 import PGDM, REDUCED, digest, read


def observations(rows, metric):
    groups = defaultdict(dict)
    for row in rows:
        k, method = int(row["K"]), row["method"]
        key = row["pool"], row.get("seed") or row["selection_seed"] or None
        group = groups[method, k]
        value = float(row[metric])
        if not 0 <= value <= 1 or key in group:
            raise ValueError("Invalid or duplicate observation")
        group[key] = value
    return groups


def matched(left, right):
    """Reuse one deterministic selection for the Random seeds in its own pool."""
    pairs = {}
    for key in sorted(left.keys() | right.keys(), key=lambda item: (item[0], item[1] or "")):
        pool, seed = key
        if seed is None and (key not in left or key not in right):
            continue
        x = left.get(key, left.get((pool, None)))
        y = right.get(key, right.get((pool, None)))
        if x is not None and y is not None:
            pairs[key] = x-y
    return pairs


def summarize(rows, metrics, control=False):
    summary, paired = [], []
    # Exp1 families and sizes share seed streams. For the overall estimate
    # resample whole instance seeds after averaging their matched designs.
    matrix = "family" in rows[0]
    by_pool = {r["pool"]: r for r in rows}
    designs = defaultdict(set)
    for pool, row in by_pool.items():
        designs["aggregate"].add(pool)
        if matrix:
            designs[f"{row['family']}-m{row['m']}"].add(pool)

    def emit(table, values, **fields):
        samples = defaultdict(list)
        for (pool, _), value in values.items():
            samples[pool].append(value)
        for pool, data in samples.items():
            table.append(dict(fields, scope="pool", pool=pool, **interval({pool: data})))
        for design, pools in designs.items():
            data = {pool: samples[pool] for pool in sorted(pools) if pool in samples}
            if not data:
                continue
            estimate = interval(data)
            if matrix and design == "aggregate":
                clusters = defaultdict(list)
                for pool, values in data.items():
                    clusters[by_pool[pool]["instance_seed"]].append(np.mean(values))
                # Keep the equal-instance estimator even with missing solver results.
                totals = np.array([(sum(v), len(v)) for v in clusters.values()])
                rng = np.random.default_rng(570)
                draws = totals[rng.integers(len(totals), size=(2000, len(totals)))].sum(axis=1)
                estimate["low"], estimate["high"] = np.quantile(draws[:, 0]/draws[:, 1], [.025, .975])
            table.append(dict(fields, scope=design, pool="", **estimate))

    for metric in metrics:
        groups = observations(rows, metric)
        for (method, k), group in sorted(groups.items()):
            emit(summary, group, method=method, K=k, metric=metric)
            if method == "All":
                continue
            for comparator, other_k in groups:
                if comparator == "All" or (method == PGDM and comparator != PGDM and other_k == k):
                    pairs = matched(group, groups[comparator, other_k])
                    emit(paired, pairs, method=method, K=k, comparator=comparator, comparator_K=other_k,
                         metric=metric)
        if control:
            previous = observations(rows, "control_"+metric)
            for (method, k), group in groups.items():
                emit(paired, matched(group, previous[method, k]), method=method, K=k,
                     comparator=method, comparator_K=k, metric="win_minus_payoff_training_"+metric)
        if metric.startswith("target_win_"):
            exact = observations(rows, "exact_target_win")
            for (method, k), group in groups.items():
                emit(paired, matched(exact[method, k], group), method=method, K=k,
                     comparator=method, comparator_K=k, metric="exact_minus_gp_"+metric.split("_")[-1])
    return summary, paired


def plot(folder, summary, metrics, optimizer):
    aggregate = [r for r in summary if r["scope"] == "aggregate"]
    available = {r["method"] for r in aggregate if r["method"] != "All"}
    methods = [m for m in REDUCED if m in available] + sorted(available.difference(REDUCED))
    batches = [methods[:4]]+[methods[i:i+5] for i in range(4, len(methods), 5)]
    panels = [(metric, subset) for metric in metrics for subset in batches]
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 4.8*len(panels)), squeeze=False)
    for ax, (metric, subset) in zip(axes.flat, panels):
        data = [r for r in aggregate if r["metric"] == metric]
        baseline = next(r for r in data if r["method"] == "All")
        for i, method in enumerate(subset):
            series = sorted((r for r in data if r["method"] == method), key=lambda r: r["K"])
            color, marker, _ = STYLES.get(method, (plt.cm.tab10(i), "os^Dv"[i], method))
            x = [r["K"] for r in series]
            ax.plot(x, [r["mean"] for r in series], marker=marker, label=method, color=color, lw=1.7)
            if all(r["low"] is not None for r in series):
                ax.fill_between(x, [r["low"] for r in series], [r["high"] for r in series],
                                color=color, alpha=.07)
        ax.axhline(baseline["mean"], ls="--", color="#982c51", label=f"All (K={baseline['K']})")
        budgets = sorted({r["K"] for r in data if r["method"] in subset})
        if optimizer != "matrix_br":
            budgets.append(baseline["K"])
            ax.scatter([baseline["K"]], [baseline["mean"]], marker="*", s=90, color="#982c51")
        ax.set_xticks(budgets)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
        ax.set_xlabel("Opponent budget K")
        ax.set_ylabel("Target win probability")
        ax.set_title(dict(matrix_br="Matrix games · Exact BR", exact_br="Leduc · Exact BR",
                          gp="Leduc · GP")[optimizer]+
                     {"target_win": "", "target_win_soft": " · Soft (primary)",
                      "target_win_hard": " · Hard", "exact_target_win": " · Exact BR reference"}[metric],
                     loc="left", weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    fig.tight_layout(h_pad=2)
    for ext in ("png", "pdf"):
        fig.savefig(folder/f"target_win.{ext}", dpi=165)
    plt.close(fig)


def attach_control(rows, control, metrics, gp):
    keys = ("pool", "method", "K", "pool_hash", "selection_hash", "fingerprint")
    keys += ("seed", "gp_seed") if gp else ("selection_seed",)

    def key(row):
        return tuple(row[k] for k in keys)

    with control.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    previous = {key(r): r for r in records}
    if len(records) != len(previous):
        raise ValueError("Duplicate payoff control")
    for r in rows:
        old = previous.pop(key(r), None)
        if old is None or ("training_objective" in old and old["training_objective"] != "expected_payoff"):
            raise ValueError("Mismatched payoff control")
        for metric in metrics:
            r["control_"+metric] = old[metric]
    if previous:
        raise ValueError("Unmatched payoff control rows")


def verify_saved(root, meta, rows):
    if meta["optimizer"] == "matrix_br":
        return
    if meta["optimizer"] == "exact_br":
        if digest(root/"responses.json") != meta["responses_hash"]:
            raise ValueError("BR reference changed")
        saved = read(root/"responses.json")
    else:
        saved = {}
        for path in root.glob("pool-*.json"):
            item = read(path)
            row = item["row"]
            if any(row[k] != v for k, v in item["identity"].items()):
                raise ValueError("GP identity mismatch")
            key = row["selection_hash"], str(row["seed"])
            if key in saved:
                raise ValueError("Duplicate GP run")
            saved[key] = row
    for row in rows:
        key = (row["selection_hash"], row["seed"]) if "seed" in row else row["selection_hash"]
        record = saved.pop(key, None)
        if record is None or any(row[k] != ("" if v is None else str(v)) for k, v in record.items()):
            raise ValueError("Changed outcome row")
    if saved:
        raise ValueError("Incomplete run index")


def check_champions(root, meta, rows, sources):
    """Recompute both seats without using the fitness or terminal coefficient arrays."""
    from experiments.exp2 import load_pool, tuples
    from evaluation.exp2_exact_br import inputs
    from experiments.leduc_win import selections
    from games.leduc import leduc
    from games.win_tree import WinTree
    from gp.policy import probabilities

    if (meta["optimizer"] != "gp" or len(sources) not in (1, 2)
            or [digest(s/"metadata.json") for s in sources] != meta["fingerprints"]
            or [digest(s/"runs.csv") for s in sources] != meta["indices"]):
        raise ValueError("Expected the original GP sources")
    cfg, groups = inputs(sources[0], sources[1] if len(sources) == 2 else None)
    game = leduc()
    tree = WinTree(game)
    tables = [load_pool(sources[0]/f"pool-{pool}")[0] for pool in range(cfg["pools"])]
    expected = {(identity["selection_hash"], record["seed"]): (p, record["initial_hash"])
                for identity, p, batch in selections(sources[0], groups) for record in batch}
    q = np.full(40, 1/40)
    errors = []
    for r in rows:
        p, initial = expected.pop((r["selection_hash"], int(r["seed"])))
        item = read(root/f"pool-{r['pool']}-{r['method']}-k{r['K']}-s{r['seed']}.json")
        if (initial != item["initial_hash"] or len(item["train_history"]) != cfg["generations"]+1
                or max(item["train_history"]) != float(r["train_fitness"])):
            raise ValueError("Unmatched GP initialization or training champion")
        for mode in ("soft", "hard"):
            policy = probabilities(tuples(item["champion"]), game, mode == "hard")
            for label, weights in (("train", p), ("target", q)):
                for seat in (0, 1):
                    value = tree.value(tables[int(r["pool"])], weights, seat, policy)
                    errors.append(abs(value-float(r[f"{label}_seat{seat}_{mode}"])))
    if expected or not np.isfinite(errors).all() or max(errors) > 1e-9:
        raise ValueError("Independent GP win validation failed")
    return dict(seat_checks=len(errors), max_error=float(max(errors)))


def report(root, control=None, verify_gp=None):
    meta = read(root/"metadata.json")
    if (meta.get("training_objective") != "win_probability" or meta.get("selection_objective") != "expected_payoff"
            or meta["optimizer"] not in ("matrix_br", "exact_br", "gp")):
        raise ValueError("Expected a native win-rate experiment")
    source = root/"runs.csv"
    if "runs_hash" in meta and digest(source) != meta["runs_hash"]:
        raise ValueError("Changed win-rate results")
    with source.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    gp = meta["optimizer"] == "gp"
    for row in rows:
        if any(row[k] != meta[k] for k in ("training_objective", "selection_objective")):
            raise ValueError("Objective mismatch")
        for suffix in ("_soft", "_hard") if gp else ("",):
            values = [float(row["target_"+outcome+suffix]) for outcome in ("win", "draw", "loss")]
            if not all(0 <= x <= 1+1e-9 for x in values) or abs(sum(values)-1) > 1e-9:
                raise ValueError("Invalid outcome probabilities")
    metrics = ["target_win_soft", "target_win_hard"] if gp else ["target_win"]
    verify_saved(root, meta, rows)
    if control:
        if meta["optimizer"] == "matrix_br":
            raise ValueError("Provide Exp2 runs for the payoff control")
        attach_control(rows, control, metrics, gp)
    verification = check_champions(root, meta, rows, verify_gp) if verify_gp else None
    has_control = bool(control) or "control_target_win" in rows[0]
    summary, paired = summarize(rows, metrics, has_control)
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)
        save_csv(folder/"summary.csv", summary)
        save_csv(folder/"paired.csv", paired)
        plot(folder, summary, metrics, meta["optimizer"])
        save_json(folder/"report.json", dict(gp_tree_validation=verification, runs_hash=digest(source), inputs=digest(root/"metadata.json"),
                  control_hash=digest(control) if control else None, payoff_control=has_control,
                  methods=sorted({r["method"] for r in rows}), runs=len(rows), metrics=metrics,
                  pools=len({r["pool"] for r in rows}), bootstrap_draws=2000, bootstrap_seed=570,
                  independent_units="matched instance seeds" if "family" in rows[0] else "opponent pools",
                  note="Intervals are exploratory with few independent pools or seeds. Differences are method minus comparator."))
        for file in folder.iterdir():
            file.replace(root/file.name)
    print(f"Reported {len(rows)} runs in {root}")
