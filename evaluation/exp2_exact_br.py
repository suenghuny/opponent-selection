"""Exact Leduc responses to frozen Exp2 selection files, independent of GP."""
from collections import defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyspiel

from evaluation.exp2_combined import check_lineage, panel
from evaluation.exp2_report import interval, plt
from experiments.exp1 import save_csv, save_json
from experiments.exp2 import PGDM, digest, load_matrix, load_pool, read, validate
from experiments.exp2_extend import checked_rows
from games.leduc import leduc

TOL = 1e-9
TIE = 1e-14
METRICS = ("train_payoff", "target_payoff", "target_regret", "target_win", "target_draw",
           "target_loss", "mean_gap_error", "max_gap_error", "support_size",
           "target_pessimistic", "target_optimistic", "tie_width")
GP_METRICS = ("gp_target_soft", "gp_target_hard", "exact_minus_gp_soft", "exact_minus_gp_hard",
              "train_optimization_gap")


def optimal_policies(game, train, target):
    """Propagate primary optima and the two secondary extrema on their optimal face."""
    primary = train.copy()
    bounds = np.stack([target, target])
    actions = np.empty((3, len(game.keys)), dtype=int)
    for ids in reversed(game.levels):
        scores = primary[:-1].reshape(-1, 3)[ids]
        best = np.where(game.mask[ids], scores, -np.inf).max(axis=1)
        tied = game.mask[ids] & (scores >= best[:, None] - TIE)
        actions[0, ids] = tied.argmax(axis=1)
        parent = game.parent[ids]
        children = parent >= 0
        np.add.at(primary, parent[children], best[children])
        for j, sign in enumerate((-1, 1)):
            values = bounds[j, :-1].reshape(-1, 3)[ids]
            chosen = np.where(tied, sign * values, -np.inf).argmax(axis=1)
            actions[j+1, ids] = chosen
            np.add.at(bounds[j], parent[children], values[children, chosen[children]])
    return np.eye(3)[actions]


def spiel_values(game, mixture):
    # Condition on the opponent's own sequence. Mixing local action tables directly
    # would resample the opponent at every information set.
    denom = mixture[game.parent, None]
    table = np.divide(mixture[:-1].reshape(-1, 3), denom, out=game.uniform.copy(), where=denom > 0)
    game.validate(table)
    policy = game.policy(table)
    return np.array([pyspiel.TabularBestResponse(game.game, seat, policy).value("") for seat in (0, 1)])


def solve(game, reaches, coeff, p, q):
    train, target = (np.einsum("ij,j->i", coeff, x) for x in (p, q))
    policies = optimal_policies(game, train, target)
    responses = np.array([game.realization(table) for table in policies])
    mixtures = np.stack([np.einsum("ij,i->j", reaches, x) for x in (p, q)])
    reference = spiel_values(game, mixtures[0])
    # Check all three policies in both seats, including off-path tie choices.
    values = np.array([game.outcomes(r, mixtures) for r in responses])
    error = np.max(abs(values[:, 0, :, 3] - reference))
    if not np.isfinite(values).all() or not np.isfinite(error) or error > TOL:
        raise ValueError(f"OpenSpiel BR mismatch: {error}")
    payoff, low, high = values[:, 1, :, 3].mean(axis=1)
    if low > payoff + TOL or payoff > high + TOL:
        raise ValueError("Invalid target bounds")
    win, draw, loss = values[0, 1, :, :3].mean(axis=0)
    return dict(train_payoff=float(values[0, 0, :, 3].mean()), target_payoff=float(payoff),
                target_win=float(win), target_draw=float(draw), target_loss=float(loss),
                target_pessimistic=float(low), target_optimistic=float(high), tie_width=float(high-low),
                openspiel_max_error=float(error),
                **{f"{name}_seat{seat}": float(values[0, idx, seat, 3])
                   for idx, name in enumerate(("train", "target")) for seat in (0, 1)})


def distribution(selected, identity, matrix_hash):
    pool, method, k, seed = identity
    p = np.asarray(selected["weights"], dtype=float)
    ids = set(selected["selected_ids"])
    if ((selected["pool"], selected["method"], selected["K"], selected["selection_seed"]) != identity
            or selected["status"] != "ok" or selected["matrix_hash"] != matrix_hash
            or p.shape != (40,) or not np.isfinite(p).all() or p.min() < 0 or abs(p.sum()-1) > TOL
            or len(ids) != k or len(selected["selected_ids"]) != k or not ids <= set(range(40))
            or not set(np.flatnonzero(p)) <= ids or selected["support_size"] != np.count_nonzero(p)
            or (method == "All" and not np.all(p == 1/40))):
        raise ValueError(f"Invalid frozen distribution {identity}")
    return p


def probe_errors(matrix, p, q):
    residual = np.einsum("ij,j->i", matrix, p-q)
    i, j = np.triu_indices(len(residual), 1)
    gaps = abs(residual[i]-residual[j])
    return dict(mean_gap_error=float(gaps.mean()), max_gap_error=float(gaps.max()))


def inputs(base, additional):
    roots = [base]
    if additional is not None:
        roots.append(additional)
        cfg = check_lineage(base, additional)
    else:
        cfg = read(base/"metadata.json")["config"]
    validate(cfg)
    groups = defaultdict(list)
    for root in roots:
        meta = read(root/"metadata.json")
        if sha256(json.dumps(meta["config"], sort_keys=True).encode()).hexdigest() != meta["config_hash"]:
            raise ValueError("Invalid configuration hash")
        for row in checked_rows(root, meta["config"], root == base):
            if row["status"] != "ok":
                raise ValueError("Incomplete GP comparison")
            seed = row["seed"] if row["method"] == "Random" else None
            groups[root, row["pool"], row["method"], row["K"], seed].append(row)
    return cfg, groups


def compute(base, cfg, groups):
    game = leduc()
    q = np.full(40, 1/40)
    rows, comparisons = [], []
    for pool in range(cfg["pools"]):
        folder = base/f"pool-{pool}"
        tables, info = load_pool(folder)
        matrix, meta = load_matrix(folder, info["pool_hash"])
        reaches, coeff = game.coefficients(tables)
        optimum = solve(game, reaches, coeff, q, q)
        by_role = [optimum[f"target_seat{i}"] for i in (0, 1)]
        if (matrix.shape != (40, 40) or not np.isfinite(matrix).all()
                or not np.allclose(by_role, meta["best_by_role"], atol=TOL, rtol=0)
                or not np.isclose(optimum["target_payoff"], meta["optimum"], atol=TOL, rtol=0)):
            raise ValueError("Frozen matrix or reference optimum mismatch")
        for (root, i, method, k, seed), champions in groups.items():
            if i != pool:
                continue
            file = root/f"pool-{i}"/f"selection-{method}-k{k}-s{seed}.json"
            p = distribution(read(file), (i, method, k, seed), meta["matrix_hash"])
            identity = dict(pool=i, method=method, K=k, selection_seed=seed,
                            source="original" if root == base else "additional",
                            fingerprint=champions[0]["fingerprint"], pool_hash=info["pool_hash"],
                            matrix_hash=meta["matrix_hash"], selection_hash=digest(file))
            result = optimum if method == "All" else solve(game, reaches, coeff, p, q)
            best = optimum["target_payoff"]
            if result["target_optimistic"] > best + TOL:
                raise ValueError("Target exceeds optimum")
            rows.append(dict(identity, **result, **probe_errors(matrix, p, q),
                             support_size=int(np.count_nonzero(p)), target_optimum=best,
                             target_regret=max(0., best-result["target_payoff"])))
            for gp in champions:
                if (gp["selection_hash"] != identity["selection_hash"]
                        or gp["support_size"] != rows[-1]["support_size"]
                        or gp["train_fitness"] > result["train_payoff"] + TOL):
                    raise ValueError("Inconsistent GP training result")
                comparison = dict(identity, seed=gp["seed"], gp_seed=gp["gp_seed"],
                                  exact_target=result["target_payoff"], gp_train=gp["train_fitness"],
                                  train_optimization_gap=result["train_payoff"]-gp["train_fitness"])
                for mode in ("soft", "hard"):
                    value = gp["target_payoff_"+mode]
                    if not np.isclose(best-value, gp["target_regret_"+mode], atol=TOL, rtol=0):
                        raise ValueError("Inconsistent GP target regret")
                    comparison["gp_target_"+mode] = value
                    comparison["exact_minus_gp_"+mode] = result["target_payoff"]-value
                comparisons.append(comparison)
        print(f"Pool {pool} complete ({len(rows)} selections, {len(comparisons)} GP comparisons total)", flush=True)
    return rows, comparisons


def estimates(rows, comparisons, cfg):
    summary, paired = [], []
    for scope in [*range(cfg["pools"]), "aggregate"]:
        exact = defaultdict(dict)
        gp = defaultdict(list)
        for row in rows:
            if scope in (row["pool"], "aggregate"):
                exact[row["method"], row["K"]][row["pool"], row["selection_seed"]] = row
        for row in comparisons:
            if scope in (row["pool"], "aggregate"):
                gp[row["method"], row["K"]].append(row)
        for (method, k), group in sorted(exact.items()):
            for metric in METRICS + GP_METRICS:
                observations = defaultdict(list)
                source = group.values() if metric in METRICS else gp[method, k]
                for row in source:
                    observations[row["pool"]].append(row[metric])
                summary.append(dict(pool=scope, method=method, K=k, metric=metric, **interval(observations)))
                if metric in GP_METRICS or method == PGDM:
                    continue
                # Deterministic selections are shared by all Random seeds within a pool.
                for budget in cfg["k_values"] if method == "All" else [k]:
                    differences = defaultdict(list)
                    for (pool, _), row in group.items():
                        candidate = exact[PGDM, budget][pool, None]
                        differences[pool].append(candidate[metric]-row[metric])
                    paired.append(dict(pool=scope, K=budget, method=PGDM, comparator=method,
                                       comparator_K=k, metric=metric, **interval(differences)))
    return summary, paired


def plots(folder, summary, budgets):
    lookup = {(r["method"], r["K"], r["metric"]): r for r in summary if r["pool"] == "aggregate"}
    figures = {
        "exact_br": ("Exact best response", [
            ("train_payoff", "Training payoff (chips)"), ("target_payoff", "Target payoff (chips)"),
            ("target_regret", "Target regret (chips)"), ("target_win", "Win probability"),
            ("target_draw", "Draw probability"), ("target_loss", "Loss probability"),
            ("mean_gap_error", "Mean probe gap error"), ("max_gap_error", "Max probe gap error"),
            ("support_size", "Positive weights")]),
        "exact_br_vs_gp": ("Exact response and GP champions", [
            ("target_payoff", "Exact target payoff"), ("gp_target_soft", "GP Soft target payoff"),
            ("gp_target_hard", "GP Hard target payoff"), ("train_optimization_gap", "Exact minus GP Soft on training"),
            ("exact_minus_gp_soft", "Exact minus GP Soft on target"),
            ("exact_minus_gp_hard", "Exact minus GP Hard on target")]),
        "exact_br_ties": ("Target payoff among training optima", [
            ("target_pessimistic", "Pessimistic"), ("target_payoff", "Lowest action ID"),
            ("target_optimistic", "Optimistic")]),
    }
    for name, (title, metrics) in figures.items():
        height = 3.7*(len(metrics)//3)+1.65
        fig, axes = plt.subplots(len(metrics)//3, 3, figsize=(16, height), squeeze=False)
        for ax, (metric, label) in zip(axes.flat, metrics):
            panel(ax, lookup, budgets, metric, label, metric in ("target_win", "target_draw", "target_loss"))
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.suptitle(title, fontsize=19, weight="bold", y=1-.15/height)
        fig.legend(handles, labels, ncol=5, loc="upper center", bbox_to_anchor=(.5, 1-.55/height),
                   frameon=False)
        fig.supxlabel("Opponent budget K", y=.14/height)
        fig.tight_layout(rect=(.01, .5/height, .99, 1-1.1/height), h_pad=2, w_pad=2)
        for ext in ("png", "pdf"):
            fig.savefig(folder/f"{name}.{ext}", dpi=160)
        plt.close(fig)


def evaluate(base, additional, output):
    roots = [base] if additional is None else [base, additional]
    if any(root.resolve() == output.resolve() or root.resolve() in output.resolve().parents
           for root in roots) or (output.exists() and any(output.iterdir())):
        raise ValueError("Use a fresh output directory outside the input experiments")
    cfg, groups = inputs(base, additional)
    rows, comparisons = compute(base, cfg, groups)
    summary, paired = estimates(rows, comparisons, cfg)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        for name, data in (("runs", rows), ("summary", summary), ("paired", paired),
                           ("gp_comparison", comparisons)):
            save_csv(folder/f"exact_br_{name}.csv", data)
        plots(folder, summary, sorted(cfg["k_values"]))
        save_json(folder/"metadata.json", dict(
            inputs=[dict(path=str(root), fingerprint=digest(root/"metadata.json"),
                         runs_hash=digest(root/"runs.csv")) for root in roots],
            config=cfg, selections=len(rows), gp_comparisons=len(comparisons),
            evaluator_hash=digest(Path(__file__)), leduc_hash=digest(Path(__file__).parents[1]/"games/leduc.py"),
            open_spiel=version("open-spiel"), numpy=np.__version__, tolerance=TOL,
            tie_tolerance=TIE, tie_break="lowest legal action ID among training maxima",
            openspiel_max_error=max(r["openspiel_max_error"] for r in rows)))
        folder.rename(output)
    print(f"Saved exact BR results to {output}")
