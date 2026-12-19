"""Score immutable native-payoff policies on an independent, uniformly weighted pool."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluation.exp2_combined import STYLES
from evaluation.exp2_report import plt
from experiments.exp1 import save_csv, save_json
from experiments.exp1_artifacts import fingerprint
from experiments.exp2 import REDUCED, archive, digest, parallel, read
from experiments.payoff_freeze import OBJECTIVES, array_hash, check, fresh
from games.leduc import leduc
from population.leduc import generate, specifications


def matrix_pool(cfg, training, seed):
    # Preserve the game B, change only the opponent draws. Separate streams
    # for families and sizes even when the original training seed is shared.
    stream = [seed, 0x54455354, cfg["families"].index(training["family"]),
              training["m"], training["instance_seed"]]
    rng = np.random.default_rng(stream)
    return np.concatenate([rng.dirichlet(np.full(training["m"], alpha), size=count)
                           for alpha, count in zip(cfg["concentrations"], cfg["policy_counts"], strict=True)])


def leduc_specs(cfg, pool, seed):
    # Replace five fixed training anchors with independent early, intermediate
    # and late MCCFR opponents. The other 35 keep their historical strata.
    specs = list(specifications(pool, cfg))
    for i, source in enumerate((5, 15, 25, 5, 15)):
        specs[i] = dict(specs[source], id=i)
    for i, spec in enumerate(specs):
        spec["seed"] = int(np.random.SeedSequence([seed, 0x4C454455, pool, i]).generate_state(1)[0] % 2147483647)
    return specs


def read_snapshot(root):
    info = read(root/"metadata.json")
    stamp = info.pop("fingerprint")
    if fingerprint(info) != stamp or info["training_objective"] != OBJECTIVES[info["game"]]:
        raise ValueError("Invalid training fingerprint or non-native objective")
    instances = []
    for item in info["instances"]:
        name = item["name"]
        path, data = root/f"{name}.json", root/f"{name}.npz"
        if digest(path) != item["manifest"] or digest(data) != item["data"]:
            raise ValueError("Changed training policy or selection")
        instance = read(path)
        if len(instance["records"]) != item["count"]:
            raise ValueError("Invalid policy count")
        instances.append((name, instance, data))
    return info, stamp, instances


def score(game, data, opponents):
    if game == "matrix":
        policies = data["policies"]
        if policies.ndim == 1:  # Original exact-only archives store action IDs.
            rewards = data["B"][policies]
        else:
            check(policies.sum(axis=1), 1.)
            if policies.min() < 0:
                raise ValueError("Negative matrix policy probability")
            rewards = np.einsum("ra,ab->rb", policies, data["B"])
        return np.einsum("ij,kj->ik", rewards, opponents)
    evaluator = leduc()
    if data["keys"].tolist() != evaluator.keys:
        raise ValueError("Leduc information-set mismatch")
    reaches, coefficients = evaluator.coefficients(opponents)
    policies = np.stack([evaluator.realization(policy) for policy in data["policies"]])
    values = np.einsum("ij,jk->ik", policies, coefficients)
    # Independently integrate the signed terminal chips for both seat assignments.
    for candidate, row in zip(policies, values):
        check(row, evaluator.outcomes(candidate, reaches)[:, :, 3].mean(axis=1))
    return values


def summaries(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        groups[r["optimizer"], r["method"], r["K"]][r["instance"]].append(r["test_payoff"])
    summary, pool_means = [], []
    for (optimizer, method, k), group in sorted(groups.items()):
        common = dict(optimizer=optimizer, method=method, K=k)
        means = [float(np.mean(v)) for v in group.values()]
        for (instance, vals), value in zip(group.items(), means):
            pool_means.append(dict(common, instance=instance, runs=len(vals), mean_holdout_payoff=value))
        summary.append(dict(common, instances=len(means), runs=sum(map(len, group.values())),
                            mean_holdout_payoff=float(np.mean(means))))
    return summary, pool_means


def plot(folder, game, summary):
    for optimizer in sorted({r["optimizer"] for r in summary}):
        data = [r for r in summary if r["optimizer"] == optimizer]
        fig, ax = plt.subplots(figsize=(10, 5.4))
        for method in (*REDUCED, "All"):
            values = sorted((r["K"], r["mean_holdout_payoff"]) for r in data if r["method"] == method)
            color, marker, label = STYLES[method]
            if method == "All":
                k, y = values[0]
                ax.axhline(y, ls="--", color=color, lw=1.5, label=f"All (K={k})")
                ax.scatter(k, y, color=color, marker=marker, s=115, zorder=4)
            else:
                ax.plot(*zip(*values), color=color, marker=marker, label=label, lw=1.8)
        ax.set_xticks(sorted({r["K"] for r in data}))
        ax.set_xlabel("Training opponent budget K")
        ax.set_ylabel("Mean holdout chips per hand" if game == "leduc" else "Mean holdout payoff")
        title = "Leduc Poker" if game == "leduc" else "Matrix games"
        ax.set_title(title+" · "+("GP (Soft)" if optimizer == "gp_soft" else "Exact best response"),
                     loc="left", weight="bold", pad=15)
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3)
        ax.ticklabel_format(axis="y", useOffset=False)
        fig.tight_layout()
        for extension in ("png", "pdf"):
            fig.savefig(folder/f"{game}_{optimizer}.{extension}", dpi=170)
        plt.close(fig)


def evaluate(frozen, output, seed, workers=1):
    if seed < 0 or workers < 1:
        raise ValueError("Use a nonnegative seed and positive worker count")
    meta, stamp, instances = read_snapshot(frozen)
    game, cfg = meta["game"], meta["config"]
    objective = OBJECTIVES[game]
    training_hashes = {h for _, item, _ in instances for h in item["training"]["opponents"]}
    used_seeds = {s for _, item, _ in instances for s in item["training"].get("seeds", [])}
    rows, details, manifest = [], [], []
    with fresh(output, [frozen]) as folder:
        for name, item, path in instances:
            training = item["training"]
            specs = []
            if game == "leduc":
                specs = leduc_specs(cfg, training["pool"], seed)
                seeds = {s["seed"] for s in specs}
                if len(seeds) != len(specs) or seeds & used_seeds:
                    raise ValueError("Holdout seed collision")
                used_seeds.update(seeds)
                opponents = np.stack([t for t, _ in parallel(generate, specs, workers)])
            else:
                opponents = matrix_pool(cfg, training, seed)
            n = len(opponents)
            if (n != len(training["opponents"]) or training_hashes.intersection(map(array_hash, opponents))
                    or len(set(map(array_hash, opponents))) != n):
                raise ValueError("Overlapping, duplicate or incomplete holdout")
            check(opponents.sum(axis=-1), 1.)
            if opponents.min() < 0:
                raise ValueError("Negative action probability")
            test_hash = array_hash(opponents)
            archive(folder/f"{name}.npz", opponents=opponents, weights=np.full(n, 1/n))
            manifest.append(dict(instance=name, pool_hash=training["pool_hash"],
                                 holdout_hash=test_hash, size=n, specifications=specs))
            with np.load(path) as data:
                values = score(game, data, opponents)
                if values.shape != (len(item["records"]), n) or not np.isfinite(values).all():
                    raise ValueError("Incomplete holdout evaluation")
                hashes = list(map(array_hash, data["policies"]))
            for record, payoffs, policy_hash in zip(item["records"], values, hashes, strict=True):
                if record["policy_hash"] != policy_hash:
                    raise ValueError("Frozen policy mismatch")
                run = len(rows)
                row = {k: v for k, v in record.items() if k not in ("selected_ids", "weights")}
                rows.append(dict(row, run=run, instance=name, pool_hash=training["pool_hash"],
                                 holdout_hash=test_hash, N=n, training_objective=objective,
                                 evaluation_objective=objective, test_payoff=float(payoffs.mean())))
                details.extend(dict(run=run, opponent=i, weight=1/n, payoff=float(v)) for i, v in enumerate(payoffs))
        if read_snapshot(frozen)[1] != stamp:
            raise ValueError("Training artifacts changed during evaluation")
        summary, pool_means = summaries(rows)
        save_csv(folder/"runs.csv", rows)
        save_csv(folder/"opponents.csv", details)
        save_csv(folder/"instances.csv", pool_means)
        save_csv(folder/"summary.csv", summary)
        plot(folder, game, summary)
        save_json(folder/"metadata.json", dict(game=game, training_fingerprint=stamp, seed=seed,
                  training_objective=objective, evaluation_objective=objective, pools=manifest,
                  runs=len(rows), encounters=len(details), code=digest(Path(__file__))))
    print(f"Scored {len(rows)} policies against {len(details)} equally weighted opponent entries")
