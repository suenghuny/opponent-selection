"""Seed-level Phase 0 plots and validation plateau sensitivity."""

import json

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np

from population.pilot import output_lock, write_json


def plateau(rows, window, min_improvement, patience):
    """Flag consecutive validation checks with insufficient rolling-mean improvement."""
    values = [row["validation"]["metrics"]["mean_payoff"] for row in rows]
    best = -np.inf
    stale = 0
    for index in range(window - 1, len(values)):
        average = float(np.mean(values[index - window + 1:index + 1]))
        if average - best >= min_improvement:
            best, stale = average, 0
        else:
            stale += 1
            if stale >= patience:
                row = rows[index]
                return dict(iteration=row["iteration"], interactions=row["counters"]["interactions"])
    return None


def draw_curves(axis, runs, split, measure):
    series = []
    for seed, rows in runs.items():
        points = [(row["counters"]["interactions"],
                   (row[split]["metrics"] if split == "validation" else row[split])[measure])
                  for row in rows if split in row]
        if not points:
            continue
        interactions, values = map(np.asarray, zip(*points))
        axis.plot(interactions, values, alpha=0.45, label=seed)
        series.append((interactions, values))
    if len(series) > 1:
        left = max(x[0] for x, _ in series)
        right = min(x[-1] for x, _ in series)
        if left <= right:
            shared = np.unique(np.concatenate([x[(x >= left) & (x <= right)] for x, _ in series]))
            values = np.stack([np.interp(shared, x, y) for x, y in series])
            mean, deviation = values.mean(axis=0), values.std(axis=0, ddof=1)
            axis.plot(shared, mean, color="black", marker=".", label="Seed mean")
            axis.fill_between(shared, mean - deviation, mean + deviation, color="black", alpha=0.12)
    axis.set_xlabel("Training OpenSpiel transitions")
    axis.grid(alpha=0.2)


def create_report(root):
    if not (root / "manifest.json").is_file():
        raise FileNotFoundError(f"No pilot manifest in {root}")
    with output_lock(root):
        manifest = json.loads((root / "manifest.json").read_text())
        requested_iterations = manifest["config"]["iterations"]
        report = {}
        for game in manifest["games"]:
            for condition_dir in sorted((root / game).glob("*")):
                runs = {}
                for seed_dir in sorted(condition_dir.glob("seed-*")):
                    # A record is committed when the corresponding iteration checkpoint is saved.
                    # Reports use completed runs so any in-progress iteration can be retried.
                    rows = [json.loads(path.read_text())
                            for path in sorted(seed_dir.glob("iteration-*.json"))]
                    if rows and rows[-1]["iteration"] == requested_iterations:
                        if not (seed_dir / "complete.json").is_file():
                            continue
                        runs[seed_dir.name] = rows
                if not runs:
                    continue
                report[f"{game}/{condition_dir.name}"] = {
                    seed: [dict(rule=rule, first_plateau=plateau(
                        [row for row in rows if "validation" in row], **rule))
                           for rule in manifest["config"]["plateau"]]
                    for seed, rows in runs.items()
                }
                fig, axes = plt.subplots(4, 2, figsize=(11, 11), layout="constrained")
                fig.suptitle(f"{game} · {condition_dir.name}")
                for index, measure in enumerate(("mean_payoff", "win", "draw", "loss")):
                    for column, split in enumerate(("training", "validation")):
                        axis = axes[index, column]
                        draw_curves(axis, runs, split, measure)
                        if index == 0:
                            axis.set_title("Rollout opponent" if column == 0 else "Fixed references")
                            handles, labels = axis.get_legend_handles_labels()
                            if handles:
                                axis.legend(handles, labels, fontsize="small")
                        if column == 0:
                            axis.set_ylabel(measure.replace("_", " ").capitalize())
                fig.savefig(condition_dir / "learning_curves.png", dpi=130)
                plt.close(fig)
        if not report:
            raise ValueError("No completed pilot runs found")
        write_json(root / "plateau_sensitivity.json", report)
