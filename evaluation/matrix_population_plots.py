"""Population-only figures, with categorical budget positions."""
import numpy as np

from evaluation.exp2_combined import STYLES
from evaluation.exp2_report import plt
from evaluation.matrix_population import BUDGETS, METHODS, OPTIMIZERS, PGDM, FAMILIES, SIZES

LABELS = dict(population_payoff="Population payoff", population_regret="Population regret",
              gap="Training payoff − population payoff", E_train="Training mean error (L2)",
              E_population="Population mean discrepancy (L2)", E_payoff="Training payoff error (L∞)",
              E_population_payoff="Population payoff discrepancy (L∞)")


def style(method):
    color, marker, label = STYLES[method]
    return color, marker, "All (K=35)" if method == "All" else label


def curves(ax, rows, metric):
    for method in METHODS:
        color, marker, label = style(method)
        values = {r["K"]: r[metric] for r in rows if r["method"] == method}
        if method == "All":
            ax.axhline(values[35], color=color, ls="--", label=label)
            ax.scatter(len(BUDGETS)-1, values[35], marker=marker, color=color, s=100)
        else:
            ax.plot(range(len(BUDGETS)), [values[k] for k in BUDGETS],
                    color=color, marker=marker, label=label)
    if metric == "population_payoff":
        ax.axhline(rows[0]["oracle"], ls=":", color="#242730", label="Oracle")
    if max(abs(r[metric]) for r in rows) < 1e-12:
        ax.set_ylim(-1e-12, 1e-12)


def plot(folder, tables):
    for opt in OPTIMIZERS:
        title = "Exact best response" if opt == "exact_br" else "Soft GP"
        panels = dict(family=("family_summary", "family", FAMILIES), size=("size_summary", "m", SIZES))
        for figure in (*LABELS, *panels, "paired"):
            table, field, groups = panels.get(figure, ("summary", None, [None]))
            metric = figure if figure in LABELS else "population_payoff"
            fig, axes = plt.subplots(1, len(groups), figsize=(14 if field else 10, 5.6), squeeze=False)
            for ax, group in zip(axes[0], groups):
                if figure == "paired":
                    ax.axhline(0, color="#242730", lw=1)
                    others = [x for x in METHODS if x != PGDM]
                    for method, offset in zip(others, np.linspace(-.24, .24, len(others))):
                        color, marker, label = style(method)
                        rows = [r for r in tables["paired_comparisons"]
                                if r["optimizer"] == opt and r["competitor"] == method]
                        x = np.arange(len(rows))+offset
                        ax.vlines(x, [r["ci_low"] for r in rows], [r["ci_high"] for r in rows], color=color)
                        ax.scatter(x, [r["mean_difference"] for r in rows], color=color, marker=marker, label=label)
                    ax.set_ylabel("PGDM − competitor payoff (95% CI)")
                else:
                    rows = [r for r in tables[table] if r["optimizer"] == opt and r.get(field) == group]
                    curves(ax, rows, metric)
                    if ax is axes[0, 0]:
                        ax.set_ylabel(LABELS[metric])
                if field:
                    ax.set_title(f"m = {group}" if field == "m" else group.title())
                ax.set_xticks(range(len(BUDGETS)), BUDGETS)
                ax.set_xlabel("Training opponent budget K")
                ax.grid(axis="y", alpha=.2)
                ax.spines[["top", "right"]].set_visible(False)
                ax.ticklabel_format(axis="y", useOffset=False)
            fig.suptitle(f"Matrix games · {title}", weight="bold")
            fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
            fig.tight_layout(rect=(0, .12, 1, .98))
            for ext in ("png", "pdf"):
                fig.savefig(folder/f"{opt}_{figure}.{ext}", dpi=170)
            plt.close(fig)
