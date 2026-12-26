"""Predeclared v2 contrasts conditional on shared frozen panels."""
from collections import defaultdict

import numpy as np

from evaluation.exp2_report import plt
from evaluation.leduc_large_report import comparison, holm
from experiments.exp1 import save_csv
from experiments.exp2 import REDUCED, PGDM
from selection.extended import ED, DIV, UNIFORM, RANDOM_LP

FACTORIAL = (PGDM, UNIFORM, RANDOM_LP, "Random")
MAIN = (*REDUCED, ED)


def contrasts(cells, grid, stats, domain, pools, *, security=True):
    rows = []
    reference = "All" if ("All", None) in cells else "Uniform-All"
    def add(family, left, right, terms):
        groups = [cells.get((m,b), {}) for m,b,_ in terms]
        ids = sorted(set(pools).intersection(*groups))
        delta = np.array([sum(w*group[i] for group,(_,_,w) in zip(groups,terms)) for i in ids])
        eligible = len(ids)>=stats.get("minimum_pools",2)
        if eligible:
            row = comparison((domain,k,right,delta,stats))
        else:
            row = dict(domain=domain,K=k,competitor=right,training_pools=len(ids),raw_p=1.,
                       mean_difference=float(delta.mean()) if ids else None)
        rows.append(dict(row,family=family,target=left,matched=ids,missing=sorted(set(pools)-set(ids)),
                         eligible=eligible))

    supplementary = ("Nash", "Nash-TOP-K", "PE-Greedy") if security else ()
    for k in grid:
        for m in (*MAIN, DIV, *supplementary, reference):
            if m == PGDM:
                continue
            family = "primary" if m in MAIN else "security"
            if m == DIV:
                family = "diversity"
            if m == reference:
                family = "planned_all" if k == max(grid) else "other_all"
            add(family,PGDM,m,[(PGDM,k,1),(m,None if m in (reference,"Nash") else k,-1)])
        for a,b in ((PGDM,UNIFORM),(RANDOM_LP,"Random"),(PGDM,RANDOM_LP),(UNIFORM,"Random")):
            add("ablation",a,b,[(a,k,1),(b,k,-1)])
        add("ablation","PGDM - PGDM-Uniform","Random-PGDM - Random",
            [(m,k,w) for m,w in zip(FACTORIAL,(1,-1,-1,1))])
    for family in {r["family"] for r in rows}:
        holm([r for r in rows if r["family"]==family],stats["alpha"])
    for r in rows:
        if not r["eligible"]:
            r.update(raw_p=None,holm_p=None,significant=None)
    return rows


def summarize(out, cfg, cells, selections, family_runs, pools):
    d = cfg.get("params",cfg)
    stats = d.get("stats",cfg.get("stats"))
    grid = sorted(d["k_values"])
    domain = "id" if cfg["game"]=="matrix" else "ood"
    security = cfg["game"] not in ("slimevolley", "sumo-ants") or cfg.get("security_baselines", True)
    tests = contrasts(cells,grid,stats,domain,pools,security=security)
    if security:
        save_csv(out/"security_paired_comparisons.csv",[r for r in tests if r["family"]=="security"])
    save_csv(out/"ablation_paired_comparisons.csv",[r for r in tests if r["family"]=="ablation"])
    costs, ranking = [], []
    series = defaultdict(lambda:defaultdict(list))
    for pool,r in selections:
        m,k = r["method"],r["K"]
        info = dict(pool=pool,method=m,K=k,selection_seed=r["selection_seed"],status=r["status"])
        extra = r.get("prep_seconds",r.get("parent_seconds",0.))
        costs.append(dict(info,incremental=r["selection_seconds"],standalone=r["selection_seconds"]+extra,
                          amortized=r["selection_seconds"]+r.get("amortized_seconds",0.),
                          **{x:r.get(x) for x in ("singleton_steps","feature_steps","singleton_seconds","feature_seconds")}))
        if "B_G" in r:
            ranking.append(dict(info,**{x:r[x] for x in ("B_G","B_PB","ED","eligible","tie_tolerance",
                            "induced_ties","reversals","reversal_rate","retained_rate")}))
            for metric in ("B_G","reversal_rate"):
                if r[metric] is not None:
                    series[metric,m,k][pool].append(r[metric])
    save_csv(out/"ranking_diagnostics.csv",ranking)
    save_csv(out/"selection_costs.csv",costs)
    for (m,k),group in cells.items():
        for pool,v in group.items():
            series[domain,m,k][pool].append(np.mean(v))
    for m,k,pool,values in family_runs:
        if pool in cells[m,k]:
            for family,value in values.items():
                series["family/"+family,m,k][pool].append(value)
    points = {}
    for (metric,m,k),group in series.items():
        v = np.array([np.mean(x) for x in group.values()])
        lo = hi = None
        if len(v)>=stats.get("minimum_pools",2):
            rng = np.random.default_rng(stats["seed"])
            lo,hi = np.quantile(rng.choice(v,(stats["bootstrap"],len(v))).mean(axis=1),[.025,.975])
        points[metric,m,k] = dict(metric=metric,method=m,K=k,pools=len(v),mean=v.mean(),low=lo,high=hi)
    save_csv(out/"family_summary.csv",[v for (t,m,k),v in points.items() if t.startswith("family/")])
    save_csv(out/"ablation_summary.csv",[points.get((domain,m,k),dict(method=m,K=k,pools=0))
                                         for m in FACTORIAL for k in grid])
    save_csv(out/"intervals.csv",list(points.values()))
    for title,metric,methods in (("ablation",domain,FACTORIAL),("compression",domain,MAIN),
                                 ("gap","B_G",MAIN),("reversal","reversal_rate",MAIN)):
        fig,ax = plt.subplots(figsize=(8,5))
        for m in methods:
            data = [points.get((metric,m,k),{}) for k in grid]
            line, = ax.plot(grid,[r.get("mean",np.nan) for r in data],marker="o",label=m)
            ax.fill_between(grid,*[np.array([r.get(x) for r in data],float) for x in ("low","high")],
                            color=line.get_color(),alpha=.14)
        if title=="compression":
            for name in ("All","Uniform-All"):
                if (metric,name,None) in points:
                    ax.axhline(points[metric,name,None]["mean"],ls="--",color="black",label="All")
        ax.set(xticks=grid,xlabel="Opponent budget K",ylabel=metric.upper()+" native payoff"
               if metric==domain else metric,title=cfg["game"])
        ax.legend(fontsize=8)
        fig.tight_layout()
        for ext in ("png","pdf"):
            fig.savefig(out/f"{title}.{ext}",dpi=180)
        plt.close(fig)
    return tests
