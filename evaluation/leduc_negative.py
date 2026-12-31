"""Post-hoc diagnostics on sealed Leduc results. No strategy generation."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PG = "PGDM-Greedy"
TOL = 1e-9


def verified(path):
    expected = json.loads((path.parent / "done.json").read_text())["files"][path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Seal mismatch: {path}")
    return path


def metrics(a, p):
    if not np.isclose(sum(p), 1, atol=TOL, rtol=0) or min(p) < -TOL:
        raise ValueError("Invalid weights")
    x, y = np.einsum("ij,j->i", a, p), a.mean(axis=1)
    i, j = np.triu_indices(len(a), 1)
    u, v = x[i]-x[j], y[i]-y[j]
    strict = (abs(u) > TOL) & (abs(v) > TOL)
    return dict(gap=np.ptp(x-y), reversal=np.mean(u[strict]*v[strict] < 0) if strict.any() else np.nan,
                positive=sum(p > TOL), ess=1/(p@p), max_weight=max(p))


def analyze(root, dest):
    report = root / "report"
    instances = pd.read_csv(verified(report / "instances.csv"))
    comparisons = pd.read_csv(verified(report / "ood_comparisons.csv"))
    rows = []
    for pool in range(30):
        with np.load(verified(root / f"training/pool-{pool}/matrix.npz")) as z:
            a = z["A"]
        for r in json.loads(verified(root / f"frozen/pool-{pool}/records.json").read_text()):
            p = np.array(r["weights"])
            ids = r["selected_ids"]
            if len(ids) != r["K"] or len(set(ids)) != len(ids) or np.any(np.delete(p, ids) > TOL):
                raise ValueError("Invalid support")
            row = dict(pool=pool, K=r["K"], method=r["method"], **metrics(a, p))
            for prefix, mask in (("uniform", np.isin(np.arange(len(p)), ids)), ("active", p > TOL)):
                result = metrics(a, mask / mask.sum())
                for key in ("gap", "reversal"):
                    row[prefix+"_"+key] = result[key]
            rows.append(row)
    data = pd.DataFrame(rows).groupby(["pool", "method", "K"]).mean().reset_index()
    data = data.merge(instances, validate="one_to_one", how="outer")
    if len(data) != 990 or data.isna().any().any():
        raise ValueError("Incomplete study")
    families = list(instances.columns[6:])
    deltas, groups = [], []
    for c in comparisons.itertuples():
        def group(method):
            k = 40 if method == "All" else c.K
            return data[(data.method == method) & (data.K == k)].set_index("pool").sort_index()
        pg, other = group(PG), group(c.competitor)
        diff = pg.drop(columns=["method", "K"]) - other.drop(columns=["method", "K"])
        if not np.isclose(diff.ood_payoff.mean(), c.mean_difference, atol=TOL, rtol=0):
            raise ValueError("Paired result mismatch")
        strict = (diff.id_payoff.abs() > TOL) & (diff.ood_payoff.abs() > TOL)
        deltas.append(dict(K=c.K, competitor=c.competitor, holm_p=c.holm_p, wins=c.wins,
                           ties=c.ties, losses=c.losses, id_ood_flips=int(((diff.id_payoff*diff.ood_payoff < 0) & strict).sum()),
                           strict_pairs=int(strict.sum()), smaller_gap_but_loss=int(((diff.gap < -TOL) &
                           (diff.ood_payoff < -TOL)).sum()), **diff.mean().to_dict()))
        for name, mask in (("win", diff.ood_payoff > TOL), ("loss", diff.ood_payoff < -TOL),
                           ("tie", diff.ood_payoff.abs() <= TOL)):
            if mask.any():
                groups.append(dict(K=c.K, competitor=c.competitor, outcome=name, n=int(mask.sum()),
                                   **pg.loc[mask, ["ess", "max_weight", "gap", "reversal"]].mean().to_dict(),
                                   **diff.loc[mask, families].mean().to_dict()))
    dest.mkdir(parents=True, exist_ok=False)
    for name, frame in (("pools", data), ("means", data.groupby(["method","K"]).mean().drop(columns="pool").reset_index()),
                        ("paired", pd.DataFrame(deltas)), ("by_outcome", pd.DataFrame(groups))):
        for appendix in (False, True):
            frame[(frame.K == 3) == appendix].to_csv(dest / (("appendix_k3_" if appendix else "")+name+".csv"), index=False)


    plot(dest)


def plot(dest):
    from matplotlib.figure import Figure
    import matplotlib.colors as colors

    m = pd.read_csv(dest/"means.csv")
    pg = m[m.method == PG]
    d = pd.read_csv(dest/"paired.csv")
    fig = Figure(figsize=(12, 8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.25])
    for i, (field, label, scale) in enumerate([("gap", "Payoff-gap discrepancy", 1),
                                               ("reversal", "Strict reversals (%)", 100)]):
        ax = fig.add_subplot(grid[0, i])
        for prefix, name, color in [("uniform_", "Uniform on selected slots", "#b85f20"),
                                    ("", "PGDM weights", "#12667c")]:
            ax.plot(pg.K, scale*pg[prefix+field], "o-", label=name, color=color)
        ax.set(yscale="log", xticks=pg.K, xlabel="K")
        ax.set_title(label, loc="left", weight="bold")
        ax.grid(axis="y", alpha=.2)
        ax.spines[["top","right"]].set_visible(False)
        ax.legend(frameon=False)
    ax = fig.add_subplot(grid[1, :])
    table = d[d.competitor == "Random"].set_index("K").iloc[:, -6:].T
    image = ax.imshow(table, aspect="auto", cmap="RdBu", norm=colors.CenteredNorm(halfrange=.055))
    ax.set(xticks=range(len(table.columns)), xticklabels=table.columns, xlabel="K",
           yticks=range(len(table)), yticklabels=table.index)
    for (i, j), x in np.ndenumerate(table.values):
        ax.text(j, i, f"{x:+.4f}", ha="center", va="center", color="white" if abs(x)>.03 else "#19212a")
    ax.set_title("OOD chips per hand  /  PGDM minus Random by opponent family", loc="left", weight="bold")
    fig.colorbar(image, ax=ax, extend="both", shrink=.8)
    fig.suptitle("Leduc Poker   |   30 training pools, 10 shared OOD panels", fontsize=16, weight="bold")
    fig.savefig(dest/"diagnostics.png", dpi=150)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/leduc-large"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.root, args.output)
