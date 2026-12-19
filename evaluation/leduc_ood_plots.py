"""Descriptive pilot figures. Each point weights training pools equally."""
import numpy as np

from evaluation.exp2_combined import STYLES
from evaluation.exp2_report import plt
from evaluation.leduc_ood import FAMILIES, METHODS, OPTIMIZERS, PGDM


def plot(folder, tables, budgets):
    x = np.arange(len(budgets))
    for opt in OPTIMIZERS:
        title = "Exact best response" if opt == "exact_br" else "Soft GP"
        summary = [r for r in tables["summary"] if r["optimizer"] == opt]
        pairs = [r for r in tables["paired_comparisons"] if r["optimizer"] == opt]

        def save(fig, name, legend=True):
            fig.suptitle(f"Leduc Poker · {title}", weight="bold")
            if legend:
                fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
            fig.tight_layout(rect=(0, .13 if legend else 0, 1, .97))
            for ext in ("png", "pdf"):
                fig.savefig(folder/f"{opt}_{name}.{ext}", dpi=170)
            plt.close(fig)

        for name, metrics, heading in (
            ("ood", ["ood_payoff"], "Mean OOD payoff"),
            ("id", ["id_payoff"], "Mean ID payoff"),
            ("comparison", ["id_payoff", "ood_payoff"], "ID and OOD"),
            ("families", FAMILIES, "OOD families"),
            ("minimum", ["minimum_family"], "Mean of per-policy minimum family payoffs"),
            ("pgdm_all", ["difference"], "PGDM minus All"),
            ("pgdm_competitors", ["difference"], "PGDM minus competitor")):
            n = len(metrics)
            fig, axes = plt.subplots(2 if n == 6 else 1, min(n, 3), squeeze=False,
                                     figsize=(15 if n > 1 else 10, 9 if n == 6 else 5.6),
                                     sharey=name == "comparison")
            for ax, metric in zip(axes.flat, metrics):
                if metric == "difference":
                    ax.axhline(0, color="#333333", lw=1)
                for method in METHODS:
                    color, marker, label = STYLES[method]
                    if metric == "difference":
                        if method == PGDM or (name == "pgdm_all" and method != "All"):
                            continue
                        vals = {r["K"]: r["mean_difference"] for r in pairs if r["competitor"] == method}
                    else:
                        vals = {r["K"]: r[metric] for r in summary if r["method"] == method}
                        if method == "All":
                            ax.axhline(vals[40], color=color, ls="--", label=label)
                            continue
                    ax.plot(x, [vals[k] for k in budgets], color=color, marker=marker, label=label)
                ax.set_xticks(x, budgets)
                ax.set_title(heading if n == 1 else {"id_payoff":"ID", "ood_payoff":"OOD"}.get(metric, metric))
                ax.set_xlabel("Training opponent budget K")
                ax.set_ylabel("Chip difference per hand" if metric == "difference" else "Expected chips per hand")
                ax.grid(axis="y", alpha=.2)
                ax.spines[["top", "right"]].set_visible(False)
            save(fig, name)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
        y = np.arange(len(FAMILIES))
        for ax, key, label in zip(axes, ("policy_tv", "payoff_distance"),
                                  ("Mean total variation", "Maximum payoff difference (chips)")):
            for offset, prefix, legend, color in ((-.25, "within_", "Within family", "#4252ba"),
                                                   (0, "training_", "To training pool", "#992858"),
                                                   (.25, "nearest_training_", "Nearest training opponent", "#007e70")):
                vals = [r[prefix+key] for r in tables["opponent_diagnostics"]]
                ax.barh(y+offset, vals, height=.23, color=color, label=legend)
            ax.set_yticks(y, FAMILIES)
            ax.set_xlabel(label)
        save(fig, "distances")
