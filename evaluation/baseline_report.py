"""Reconstruct paired observations from sealed raw native payoffs."""
from collections import defaultdict
import csv
import gzip
import json

import numpy as np

from evaluation.exp2_combined import STYLES
from evaluation.exp2_report import plt
from evaluation.leduc_large_report import comparison, holm
from experiments.baselines import instances
from experiments.exp1 import save_csv, save_json
from experiments.exp2 import PGDM, digest, read
from population.leduc_ood import require


def audit(root, cfg):
    runs, cells, shared = [], [], {}
    for inst in instances(cfg):
        name = inst["name"]
        frozen = root/"frozen"/name
        folder = root/"evaluation"/name
        records = read(frozen/"manifest.json")["records"]
        ok = {}
        for i,r in enumerate(records):
            simple = {k:v for k,v in r.items() if not isinstance(v,(list,dict))}
            row = dict(simple, instance=name, record=i, manifest=f"frozen/{name}/manifest.json")
            runs.append(row)
            if r["status"] == "ok":
                ok[r["policy_index"]] = row
        seen = set()
        with gzip.open(folder/"encounters.csv.gz","rt",newline="") as stream:
            raw = csv.DictReader(stream)
            for score in read(folder/"scores.json"):
                idx,kind,j = score["run"],score["split"],score["panel"]
                key = idx,kind,j
                require(key not in seen,"Duplicate evaluation")
                seen.add(key)
                panel = (kind,j,name if kind=="id" else None)
                require(shared.setdefault(panel,score["panel_hash"])==score["panel_hash"],"Unmatched panel")
                n = score["opponents"]
                values = []
                for pos in range(n):
                    x = next(raw)
                    require(x["instance"] == name and int(x["run"]) == idx and int(x["opponent"]) == pos
                            and x["policy_hash"] == ok[idx]["policy_hash"] and float(x["weight"]) == 1/n
                            and x["split"] == kind and int(x["panel"]) == j and int(x["seed"]) == score["seed"],
                            "Unmatched encounter")
                    value = float(x["payoff"])
                    if cfg["game"]=="leduc":
                        require(abs((float(x["seat0"])+float(x["seat1"]))/2-value)<1e-10,"Seat error")
                    values.append(value)
                require(abs(np.mean(values)-score["test_payoff"])<1e-10,"Raw mean mismatch")
                cells.append(dict(ok[idx],**score))
            expected = {(idx,"id",inst.get("pool",inst.get("instance_seed"))) for idx in ok}
            expected.update((idx,"ood",j) for idx in ok for j in range(len(cfg["params"].get("ood_seeds",[]))))
            require(seen==expected and next(raw,None) is None,"Incomplete grid")
    return runs,cells


def key(row):
    return row["method"],row["K"],row.get("output","policy")


def aggregate(runs,cells,split):
    by_run = defaultdict(list)
    for r in runs:
        by_run[key(r),r["instance"]].append(r)
    values = defaultdict(lambda:defaultdict(list))
    for r in cells:
        if r["split"]==split:
            values[key(r),r["instance"]][r["panel"]].append(r["test_payoff"])
    paired, means, groups = defaultdict(dict), [], defaultdict(list)
    for (label,instance),rows in by_run.items():
        panels = values[label,instance]
        good = sum(r["status"]=="ok" for r in rows)
        require(all(len(v)==good for v in panels.values()),"Unbalanced replicate counts")
        value = None
        if good == len(rows):
            vector = np.array([np.mean(panels[j]) for j in sorted(panels)])
            value = float(vector.mean())
            paired[label][instance] = vector
        m,k,out = label
        row = dict(method=m,K=k,output=out,instance=instance,split=split,test_payoff=value,
                   runs=len(rows),failed=len(rows)-good,panel_count=len(panels),
                   support=np.mean([r["support"] for r in rows if r["status"]=="ok"]) if good else None,
                   selection_seconds=np.mean([r["selection_seconds"] for r in rows]),
                   training_seconds=np.mean([r.get("training_seconds",0.) for r in rows]))
        means.append(row)
        groups[label].append(row)
    summary = []
    for (m,k,out),rows in groups.items():
        valid = [r for r in rows if r["test_payoff"] is not None]
        summary.append(dict(method=m,K=k,output=out,split=split,instances=len(valid),dropped=len(rows)-len(valid),
                            failed=sum(r["failed"] for r in rows),runs=sum(r["runs"] for r in rows),
                            support=np.mean([r["support"] for r in valid]) if valid else None,
                            test_payoff=np.mean([r["test_payoff"] for r in valid]) if valid else None,
                            selection_seconds=np.mean([r["selection_seconds"] for r in rows]),
                            training_seconds=np.mean([r["training_seconds"] for r in rows])))
    return means,summary,paired


def compare(summary,paired,cfg,split):
    psro = cfg["protocol"]=="baseline-psro"
    target = "PSRO-PGDM" if psro else PGDM
    stats = cfg["params"].get("stats",cfg.get("stats"))
    rows = []
    names = {i["name"] for i in instances(cfg)}
    for a in summary:
        if a["method"] != target:
            continue
        left = key(a)
        for b in summary:
            if b["method"]==target or b["output"]!=a["output"] or b["K"] not in (None,a["K"]):
                continue
            right = key(b)
            ids = sorted(set(paired[left]) & set(paired[right]))
            # ID panels have instance-specific IDs. Each has one column.
            delta = np.array([paired[left][i]-paired[right][i] for i in ids])
            if len(ids)>1:
                row = comparison((split,a["K"],b["method"],delta,stats))
            else:
                row = dict(domain=split,K=a["K"],competitor=b["method"],training_pools=len(ids),
                           raw_p=1.,mean_difference=float(delta.mean()) if ids else None)
            row.update(target=target,output=a["output"],matched=json.dumps(ids),
                       dropped=len(names)-len(ids),missing=json.dumps(sorted(names-set(ids))))
            rows.append(row)
    holm(rows,stats["alpha"])
    for row in rows:
        if row["training_pools"]<2:
            row.update(raw_p=None,holm_p=None,significant=None)
    return rows


def plots(out,summary,split,cfg):
    for output in dict.fromkeys(r["output"] for r in summary):
        points = [r for r in summary if r["output"]==output]
        for metric in ("test_payoff","runtime"):
            fig,ax = plt.subplots(figsize=(11,6))
            for i,method in enumerate(dict.fromkeys(r["method"] for r in points)):
                rows = [r for r in points if r["method"]==method]
                color,marker,label = STYLES.get(method,(f"C{(i+2)%10}","o",method))
                if method=="All":
                    label="All"
                y = [r["test_payoff"] if metric=="test_payoff" else
                     r["selection_seconds"]+r["training_seconds"] for r in rows]
                if rows[0]["K"] is None:
                    if method in ("Nash","All"):
                        n = cfg["params"].get("training_size",cfg["params"].get("population_size"))
                        supp = rows[0]["support"]
                        label += f" (N={n}, mean support {supp:.1f})" if supp is not None else " (failed)"
                    if y[0] is not None:
                        ax.axhline(y[0],color=color,ls="--",label=label)
                else:
                    ax.plot([r["K"] for r in rows],y,label=label,marker=marker,color=color)
            ax.set_xticks(sorted({r["K"] for r in points if r["K"] is not None}))
            ax.set_xlabel("Opponent budget K")
            ax.set_ylabel("Selection + training seconds" if metric=="runtime" else
                          ("Expected chips per hand" if cfg["game"]=="leduc" else "Expected payoff"))
            ax.set_title(f"{cfg['protocol']} · {cfg['game']} · {split.upper()} · {output}")
            ax.grid(axis="y",alpha=.2)
            ax.legend(loc="upper center",bbox_to_anchor=(.5,-.14),ncol=3,frameon=False)
            fig.tight_layout()
            for ext in ("png","pdf"):
                fig.savefig(out/f"{split}_{output}_{metric}.{ext}",dpi=150)
            plt.close(fig)


def report(root,cfg,out):
    runs,cells = audit(root,cfg)
    if cfg["protocol"]=="baseline-pfsp":
        curves,updates = [],[]
        for inst in instances(cfg):
            records = read(root/"frozen"/inst["name"]/"manifest.json")["records"]
            for r in records:
                if r["status"] != "ok":
                    continue
                ident = dict(instance=inst["name"],run=r["policy_index"],method=r["method"],K=r["K"],
                             selection_seed=r["selection_seed"],learner_seed=r["learner_seed"])
                curves.extend(dict(ident,**point) for point in r["curve"])
                updates.extend(dict(ident,**point) for point in r["refreshes"])
        save_csv(out/"training_curves.csv",curves)
        save_csv(out/"refreshes.csv",updates)
    summaries,means,tests = [],[],[]
    for split in (["id","ood"] if cfg["game"]=="leduc" else ["id"]):
        rows,summary,paired = aggregate(runs,cells,split)
        means.extend(rows)
        summaries.extend(summary)
        if cfg.get("baselines_v2"):
            if split=="ood" or cfg["game"]=="matrix":
                from evaluation.extended import summarize
                groups = {(m,k):paired[m,k,o] for m,k,o in map(key,summary)}
                families = [(r["method"],r["K"],r["instance"],r["families"]) for r in cells if "families" in r]
                tests.extend(summarize(out,cfg,groups,[(r["instance"],r) for r in runs],families,
                                       [i["name"] for i in instances(cfg)]))
        else:
            tests.extend(compare(summary,paired,cfg,split))
        save_csv(out/f"{split}_summary.csv",summary)
        plots(out,summary,split,cfg)
    for name,rows in (("runs",runs),("evaluations",cells),("instances",means),
                      ("summary",summaries),("paired_comparisons",tests)):
        save_csv(out/f"{name}.csv",rows)
    save_json(out/"audit.json",dict(runs=len(runs),failed=sum(r["status"]!="ok" for r in runs),
              evaluations=len(cells),encounters=sum(r["opponents"] for r in cells),planned_tests=len(tests),
              raw_means_verified=True,shared_panels=True,uniform_weights=True,
              seals={p:digest(root/f"{p}.json") for p in ("metadata","frozen","evaluation","evaluation_sources")}))
