"""Pool-paired inference, independent crossed bootstrap and Exact BR reports."""
from collections import defaultdict
import csv
from itertools import product
from pathlib import Path

import numpy as np

from evaluation.exp2_combined import STYLES
from evaluation.exp2_report import plt
from experiments.exp1 import save_csv, save_json
from experiments.exp1_artifacts import fingerprint
from experiments.exp2 import REDUCED, PGDM, read, parallel, digest
from experiments.leduc_large import tasks
from population.leduc_ood import FAMILIES, require

METHODS = (*REDUCED, "All")
COMPETITORS = tuple(m for m in METHODS if m != PGDM)


def sign_flip(d, stats, rng):
    n = len(d)
    exact = n <= stats["exact_limit"]
    total = 2**n if exact else stats["permutations"]
    threshold = abs(d.sum())-1e-14
    extreme = 0
    for start in range(0,total,8192):
        stop = min(start+8192,total)
        if exact:
            bits = (np.arange(start,stop)[:,None] >> np.arange(n)) & 1
        else:
            bits = rng.integers(2,size=(stop-start,n),dtype=np.int8)
        sums = np.einsum("ij,j->i",2*bits-1,d)
        extreme += int(np.count_nonzero(abs(sums) >= threshold))
    return (extreme+int(not exact))/(total+int(not exact)), total, exact


def comparison(job):
    kind,k,other,delta,stats = job
    # Rows are training pools. Columns are shared OOD panels, or one ID mean.
    n,m = delta.shape
    seeds = np.random.SeedSequence([stats["seed"],int(kind=="ood")]).spawn(3)
    rng,train_rng,ood_rng = map(np.random.default_rng,seeds)
    d = delta.mean(axis=1)
    p,draws,exact = sign_flip(d,stats,rng)
    b = stats["bootstrap"]
    counts = train_rng.multinomial(n,np.full(n,1/n),size=b)/n
    conditional = np.einsum("bi,i->b",counts,d)
    low,high = np.quantile(conditional,[.025,.975])
    mean,sd = float(d.mean()),float(d.std(ddof=1))
    tol = stats["tie"]
    row = dict(domain=kind,K=k,competitor=other,training_pools=n,panels=m if kind=="ood" else None,
               mean_difference=mean,sd=sd,ci_low=low,ci_high=high,raw_p=p,exact=exact,sign_flips=draws,
               cohen_dz=mean/sd if sd else None,wins=int(sum(d>tol)),ties=int(sum(abs(d)<=tol)),
               losses=int(sum(d < -tol)),direction="positive" if mean>tol else "negative" if mean < -tol else "tie",
               conditional_se=conditional.std(ddof=1))
    if kind == "ood":
        # Separate multinomial draws represent independent resampling of each axis.
        panels = ood_rng.multinomial(m,np.full(m,1/m),size=b)/m
        crossed = np.einsum("bj,bj->b",np.einsum("bi,ij->bj",counts,delta),panels)
        row["crossed_low"],row["crossed_high"] = np.quantile(crossed,[.025,.975])
        row.update(crossed_se=crossed.std(ddof=1),panel_sd=delta.mean(axis=0).std(ddof=1))
    return row


def holm(rows,alpha):
    adjusted = 0.
    for i,row in enumerate(sorted(rows,key=lambda r:r["raw_p"])):
        adjusted = max(adjusted,min(1.,(len(rows)-i)*row["raw_p"]))
        row.update(holm_p=adjusted, significant=adjusted<=alpha)


def collect(root,cfg):
    n,m = cfg["pools"],len(cfg["ood_seeds"])
    keys = [(method,k) for method in METHODS for k in
            ([cfg["training_size"]] if method=="All" else cfg["k_values"])]
    cells = {key:np.full((n,m,1+len(FAMILIES)),np.nan) for key in keys}
    ids = {key:np.full((n,1),np.nan) for key in keys}
    hashes = [fingerprint(read(root/"ood"/str(j)/"entries.json")) for j in range(m)]
    require(len(set(hashes)) == m,"Repeated OOD panel")
    for i in range(n):
        pool = f"pool-{i}"
        frozen = read(root/"frozen"/pool/"records.json")
        for kind,j in [("id",i)]+[("ood",j) for j in range(m)]:
            path = root/"scores"/kind/pool/str(j)/"scores.csv"
            stamp = hashes[j] if kind=="ood" else fingerprint(read(root/"id"/pool/"entries.json"))
            sums = defaultdict(list)
            with path.open(newline="") as file:
                for r,key,policy in zip(csv.DictReader(file),tasks(cfg),frozen,strict=True):
                    method,k,seed = key
                    require((r["method"],int(r["K"]),r["selection_seed"]) ==
                            (method,k,"" if seed is None else str(seed)) and int(r["pool"]) == i
                            and int(r["population"]) == j and r["population_hash"] == stamp
                            and r["policy_hash"] == policy["policy_hash"]
                            and r["selection_hash"] == policy["selection_hash"],"Unpaired observation")
                    fields = ("payoff",*FAMILIES) if kind=="ood" else ("payoff",)
                    sums[method,k].append([float(r[x]) for x in fields])
            for key in keys:
                values = np.mean(sums[key],axis=0)
                require(np.isfinite(values).all(),"Missing or nonfinite observation")
                if kind=="ood":
                    cells[key][i,j] = values
                else:
                    ids[key][i] = values
    return ids,cells


def report(root,cfg,out,workers):
    ids,cells = collect(root,cfg)
    ood = {key:v[:,:,0] for key,v in cells.items()}
    summary,instances,panels,families,grid = [],[],[],[],[]
    for (method,k),v in cells.items():
        key = method,k
        common = dict(method=method,K=k)
        within = v.mean(axis=1)
        worst = within[:,1:].min(axis=1)
        for i,x in enumerate(within):
            instances.append(dict(common,pool=i,id_payoff=ids[key][i,0],ood_payoff=x[0],
                                  worst_family=worst[i],**dict(zip(FAMILIES,x[1:]))))
            for j,y in enumerate(v[i]):
                grid.append(dict(common,pool=i,population=j,ood_payoff=y[0],**dict(zip(FAMILIES,y[1:]))))
        for j,x in enumerate(v.mean(axis=0)):
            panels.append(dict(common,population=j,ood_payoff=x[0],**dict(zip(FAMILIES,x[1:]))))
        for family,x in zip(FAMILIES,within[:,1:].mean(axis=0)):
            families.append(dict(common,family=family,payoff=x))
        summary.append(dict(common,id_payoff=ids[key].mean(),ood_payoff=within[:,0].mean(),
                            worst_family=worst.mean(),training_sd=within[:,0].std(ddof=1),
                            panel_sd=v[:,:,0].mean(axis=0).std(ddof=1),id_sd=ids[key].std(ddof=1)))
    for name,rows in (("summary",summary),("instances",instances),("populations",panels),
                      ("families",families),("crossed_cells",grid)):
        save_csv(out/f"{name}.csv",rows)
    diffs, comparisons = [],{}
    for kind,values in (("ood",ood),("id",ids)):
        work = []
        for k,method in product(cfg["k_values"],COMPETITORS):
            delta = values[PGDM,k]-values[method,cfg["training_size"] if method=="All" else k]
            work.append((kind,k,method,delta,cfg["stats"]))
            diffs.extend(dict(domain=kind,K=k,competitor=method,pool=i,difference=d)
                         for i,d in enumerate(delta.mean(axis=1)))
        rows = parallel(comparison,work,workers)
        holm(rows,cfg["stats"]["alpha"])
        comparisons[kind] = rows
        save_csv(out/f"{kind}_comparisons.csv",rows)
        print(kind,"paired tests:",len(rows),flush=True)
    save_csv(out/"paired_pools.csv",diffs)
    figures(out,summary,families,comparisons["ood"],cfg)
    save_json(out/"audit.json",dict(training_pools=cfg["pools"],ood_panels=len(cfg["ood_seeds"]),
              policies=cfg["pools"]*len(list(tasks(cfg))),optimizer="exact_br",objective="expected_chips",
              identical_panels=True,random_repeats=len(cfg["seeds"]),weights="uniform within and across panels",
              mean_br_chips="unavailable; disabled",stats=cfg["stats"],primary_tests=len(comparisons["ood"]),
              code=digest(Path(__file__)),stages={s:digest(root/f"{s}.json") for s in ("pools","freeze","ood","evaluate")}))


def figures(out,summary,families,comparisons,cfg):
    budgets = cfg["k_values"]
    x = np.arange(len(budgets))

    def save(fig,name,legend=True):
        if legend:
            fig.legend(*fig.axes[0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False)
        fig.tight_layout(rect=(0,.13 if legend else 0,1,1))
        for ext in ("pdf","png"):
            fig.savefig(out/f"{name}.{ext}",dpi=160)
        plt.close(fig)

    def axes_style(ax,title):
        ax.set_title(title)
        ax.set_xticks(x,budgets)
        ax.set_xlabel("Training opponent budget K")
        ax.grid(axis="y",alpha=.2)
        ax.spines[["top","right"]].set_visible(False)

    labels = dict(id_payoff="ID chips per hand",ood_payoff="OOD chips per hand",
                  worst_family="Mean worst-family chips per hand",training_sd="SD across training pools (chips)",
                  panel_sd="SD across OOD populations (chips)")
    for name,fields in [(f,[f]) for f in labels]+[("id_vs_ood",["id_payoff","ood_payoff"]),("families",FAMILIES)]:
        n = len(fields)
        fig,axes = plt.subplots(2 if n==6 else 1,min(n,3),figsize=(15 if n>1 else 9,9 if n==6 else 5.5),
                                squeeze=False,sharey=name=="id_vs_ood")
        for ax,field in zip(axes.flat,fields):
            rows = [r for r in families if r["family"]==field] if n==6 else summary
            for method in METHODS:
                color,marker,label = STYLES[method]
                vals = {r["K"]:r["payoff" if n==6 else field] for r in rows if r["method"]==method}
                if method=="All":
                    ax.axhline(vals[cfg["training_size"]],color=color,ls="--",label=label)
                else:
                    ax.plot(x,[vals[k] for k in budgets],color=color,marker=marker,label=label)
            axes_style(ax,labels.get(field,f"{field} · chips per hand"))
        save(fig,name)
    for name,methods in (("pgdm_all",["All"]),("pgdm_competitors",COMPETITORS),
                         ("paired_ci",COMPETITORS),("crossed_ci",COMPETITORS)):
        fig,ax = plt.subplots(figsize=(11,5.5))
        ax.axhline(0,color="black",lw=.8)
        for method,offset in zip(methods,np.linspace(-.24,.24,len(methods))):
            color,marker,label = STYLES[method]
            rows = [r for r in comparisons if r["competitor"]==method]
            means = [r["mean_difference"] for r in rows]
            if name.endswith("_ci"):
                xx = x+offset
                key = "crossed" if name=="crossed_ci" else "ci"
                ax.vlines(xx,[r[key+"_low"] for r in rows],[r[key+"_high"] for r in rows],color=color)
                ax.scatter(xx,means,color=color,marker=marker,label=label)
            else:
                ax.plot(x,means,color=color,marker=marker,label=label)
        suffix = {"paired_ci":" · conditional 95% CI","crossed_ci":" · crossed 95% CI"}.get(name,"")
        axes_style(ax,"PGDM minus comparator · OOD chips per hand"+suffix)
        save(fig,name)
    fig,ax = plt.subplots(figsize=(12,4))
    scores = np.array([[next(r for r in comparisons if r["competitor"]==m and r["K"]==k)
                        for k in budgets] for m in COMPETITORS])
    ax.imshow([[np.sign(r["mean_difference"]) if r["significant"] else 0 for r in line] for line in scores],
              cmap="RdBu",vmin=-1,vmax=1,aspect="auto",alpha=.55)
    for (i,j),r in np.ndenumerate(scores):
        ax.text(j,i,format(r["holm_p"],".3g")+("*" if r["significant"] else ""),ha="center",va="center")
    ax.set_xticks(x,budgets)
    ax.set_yticks(range(len(COMPETITORS)),[STYLES[m][2] for m in COMPETITORS])
    ax.set_xlabel("Training opponent budget K")
    ax.set_title("OOD Holm-adjusted p · * significant · blue favors PGDM, red favors comparator")
    save(fig,"significance",False)
