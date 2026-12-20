"""Audit native simulator episodes and compare matched training-pool means."""
from collections import defaultdict
import csv

import numpy as np

from evaluation.exp2_combined import STYLES
from evaluation.exp2_report import plt
from evaluation.leduc_large_report import comparison, holm
from experiments.deep_rl import plans, PFSP, stages
from experiments.exp1 import save_csv, save_json
from experiments.exp2 import PGDM, read, digest
from experiments.exp1_artifacts import fingerprint
from algorithms.deep_ppo import seed
from population.leduc_ood import require


def records(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def audited_mean(root, cfg, name, actor_hash, panels, families=None):
    path = root/"evaluate"/name
    rows = iter(records(path/"episodes.csv"))
    test = cfg["evaluation"]
    count = test["per_role"]
    panel_means = []
    for j,entries in enumerate(panels):
        means = []
        for k,entry in enumerate(entries):
            by_role = [[],[]]
            for t in range(count):
                for role in range(2):
                    r = next(rows)
                    value = float(r["payoff"])
                    require((int(r["panel"]),int(r["opponent"]),int(r["role"])) == (j,k,role)
                            and int(r["seed"])==seed(seed(test["seed"],j,k),t)
                            and r["opponent_hash"]==entry["hash"] and r["policy_hash"]==actor_hash
                            and float(r["weight"])==1/(len(entries)*len(panels)*count*2)
                            and [int(r[x]) for x in ("win","draw","loss")]==[value>0,value==0,value<0],
                            "Unpaired or inconsistent OOD episode")
                    by_role[role].append(value)
            means.append(np.mean([np.mean(v) for v in by_role]))
        if families is not None:
            for value,entry in zip(means,entries):
                families[entry["family"]].append(value)
        panel_means.append(float(np.mean(means)))
    require(next(rows,None) is None and
            abs(np.mean(panel_means)-read(path/"result.json")["mean"])<1e-10,"OOD aggregate mismatch")
    return panel_means


def infer(cfg,cells):
    stats = cfg["stats"]
    tests = []
    n = len(cfg["pool_seeds"])
    for k in cfg["k_values"]:
        pgdm = cells[PGDM,k]
        for (method,budget),other in cells.items():
            if method==PGDM or budget not in (None,k):
                continue
            pools = sorted(set(pgdm)&set(other))
            delta = np.array([pgdm[i]-other[i] for i in pools])
            row = dict(K=k,competitor=method,training_pools=len(pools),raw_p=1.,holm_p=None,
                       family="adaptive" if method==PFSP else "fixed",pool_ids=pools,dropped=n-len(pools),
                       mean_difference=delta.mean() if len(pools) else None,
                       sd=delta.mean(axis=1).std(ddof=1) if len(pools)>1 else None,
                       ci_low=None,ci_high=None,status="insufficient independent pools")
            if len(pools)>=stats["minimum_pools"]:
                # Conditional on the frozen panel mix. Resample training pools only.
                row.update(comparison(("id",k,method,delta.mean(axis=1,keepdims=True),stats)))
                row.update(domain="ood",status="conditional",panels=delta.shape[1])
            tests.append(row)
    for family in ("fixed","adaptive"):
        holm([r for r in tests if r["family"]==family],stats["alpha"])
    for row in tests:
        if row["status"]!="conditional":
            row.update(raw_p=None,holm_p=None,significant=None)
    return tests


def plots(out,cfg,summary):
    for key,label in (("ood_payoff","Mean OOD payoff"),("total_steps","Total interactions per learner")):
        fig,ax = plt.subplots(figsize=(11,6))
        for i,m in enumerate(dict.fromkeys(r["method"] for r in summary)):
            values = [r for r in summary if r["method"]==m]
            color,marker,title = STYLES.get(m,(f"C{i%10}","o",m))
            if values[0]["K"] is None:
                if values[0][key] is not None:
                    ax.axhline(values[0][key],color=color,label=title,ls="--")
            else:
                ax.plot([r["K"] for r in values],[r[key] for r in values],color=color,marker=marker,label=title)
        ax.set_title(f"{cfg['game']} · {cfg['mode']} · {cfg['objective']}")
        ax.set_xticks(cfg["k_values"])
        ax.set_xlabel("Training opponent budget K")
        ax.set_ylabel(label)
        ax.grid(axis="y",alpha=.2)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.14),ncol=3,frameon=False)
        fig.tight_layout(rect=(0,.06,1,1))
        for ext in ("png","pdf"):
            fig.savefig(out/f"{key}.{ext}",dpi=150)
        plt.close(fig)


def costs(root,cfg,out):
    rows = []
    for stage in stages(cfg)[:-1]:
        for file in sorted((root/stage).glob("*/cost.json")):
            rows.append(dict(stage=stage,unit=file.parent.name,**read(file)))
    save_csv(out/"costs.csv",rows)
    totals = {}
    for stage in stages(cfg)[:-1]:
        group = [r for r in rows if r["stage"]==stage]
        seconds = sum(r["seconds"] for r in group)
        steps = sum(r["steps"] for r in group)
        totals[stage] = dict(seconds=seconds,steps=steps,steps_per_second=steps/seconds if seconds else None)
    return dict(stages=totals,peak_rss_bytes=max(r["peak_rss_bytes"] for r in rows),gpu_bytes=0)


def report(out,root,cfg):
    panels = [read(root/"ood"/str(j)/"manifest.json")["entries"] for j in range(cfg["ood"]["panels"])]
    grouped = defaultdict(lambda:defaultdict(list))
    runs,curves,profiles,uncertainty = [],[],[],[]
    family_runs = []
    paired_init = {}
    matrix_hashes = {}
    signals = 0
    for i in range(len(cfg["pool_seeds"])):
        with np.load(root/"payoff"/str(i)/"game.npz") as data:
            matrix_hashes[i] = fingerprint(data["G"].tolist())
        profiles.extend(records(root/"evaluate"/f"profiles-{i}"/"profiles.csv"))
        uncertainty.extend(dict(pool=i,**r) for r in records(root/"payoff"/str(i)/"cells.csv"))
    for name,r,learner in plans(root,cfg):
        i = r["pool"]
        row = dict(run=name,pool=i,method=r["method"],K=r["K"],selection_seed=r["selection_seed"],
                   status=r["status"],learner_seed=learner,support=r.get("support"),failure=r.get("failure"),
                   population_hash=r["population_hash"],matrix_hash=r["matrix_hash"])
        require(r["matrix_hash"] == matrix_hashes[i],"Mismatched selector input")
        if r["status"]=="ok":
            p = read(root/"train"/name/"policy.json")
            require(p["learner_steps"]==cfg["learner_steps"] and
                    paired_init.setdefault((i,learner),p["initial_hash"])==p["initial_hash"],"Unmatched PPO")
            require(p["selection"] == fingerprint(r) and
                    sum(e["steps"] for e in p["episodes"]) == p["learner_steps"] and
                    sum(x["native_reward"] for x in p["curve"]) ==
                    sum(e["native_return"] for e in p["episodes"]) and
                    all(x["native_reward"] == x["discounted_reward"] and np.isfinite(x["loss"])
                        for x in p["curve"]), "PPO trace mismatch")
            require(p["total_steps"] == p["match_steps"] + p["learner_steps"] and
                    p["match_steps"] == sum(x["steps"] for x in p["refreshes"]) and
                    bool(p["refreshes"]) == (r["method"] == PFSP), "Incorrect PFSP accounting")
            signals += int(any(e["native_return"] for e in p["episodes"]))
            families = defaultdict(list)
            means = audited_mean(root,cfg,name,p["hash"],panels,families if cfg.get("baselines_v2") else None)
            family_runs.append((r["method"],r["K"],i,{f:np.mean(v) for f,v in families.items()}))
            row.update(policy_hash=p["hash"],ood_payoff=np.mean(means),panel_means=means,
                       **{k:p[k] for k in ("learner_steps","match_steps","total_steps","learner_seconds",
                                           "match_seconds","seconds")})
            returns = [e["native_return"] for e in p["episodes"] if e["complete"]]
            half = len(returns)//2
            row.update(completed_episodes=len(returns),early_return=np.mean(returns[:half]) if half else None,
                       late_return=np.mean(returns[-half:]) if half else None,
                       parameter_change=p["hash"]!=p["initial_hash"])
            curves.extend(dict(run=name,**x) for x in p["curve"])
        grouped[r["method"],r["K"]][i].append(row)
        runs.append(row)
    cells,summary,instances = {},[],[]
    for (method,k),groups in grouped.items():
        valid = {}
        successful = []
        for i,rows in groups.items():
            good = [r for r in rows if r["status"]=="ok"]
            successful.extend(good)
            expected = len(cfg["learner_seeds"])*(len(cfg["seeds"]) if method in ("Random","Random-PGDM") else 1)
            require(len(rows)==expected,"Incorrect learner or Random repeats")
            if len(good)==expected:
                valid[i] = np.mean([r["panel_means"] for r in good],axis=0)
            instances.append(dict(pool=i,method=method,K=k,runs=len(rows),failed=len(rows)-len(good),
                                  ood_payoff=valid[i].mean() if i in valid else None))
        cells[method,k] = valid
        summary.append(dict(method=method,K=k,pools=len(valid),dropped=len(groups)-len(valid),
                            ood_payoff=np.mean(list(valid.values())) if valid else None,
                            **{field:np.mean([r[field] for r in successful]) if successful else None
                               for field in ("learner_steps","match_steps","total_steps","seconds","support")}))
    if cfg.get("baselines_v2"):
        from evaluation.extended import summarize
        pools = range(len(cfg["pool_seeds"]))
        selections = [(i,r) for i in pools for r in read(root/"select"/str(i)/"selections.json") if r["method"]!=PFSP]
        tests = summarize(out,cfg,cells,selections,family_runs,pools)
        save_csv(out/"adaptive_paired_comparisons.csv",
                 [r for r in infer(cfg,cells) if r["family"]=="adaptive"])
    else:
        tests = infer(cfg,cells)
    for name,rows in (("runs",runs),("curves",curves),("instances",instances),("summary",summary),
                      ("paired_comparisons",tests),("payoff_uncertainty",uncertainty),("ood_profiles",profiles)):
        save_csv(out/f"{name}.csv",rows)
    plots(out,cfg,summary)
    cost = costs(root,cfg,out)
    save_json(out/"audit.json",dict(cost,objective=cfg["objective"],runs=len(runs),
              failed=sum(r["status"]!="ok" for r in runs),comparisons=len(tests),
              independent_units=len(cfg["pool_seeds"]),panel_count=len(panels),
              seals={s:digest(root/f"{s}.json") for s in stages(cfg)[:-1]},uniform_ood_verified=True,
              changed_actors=sum(bool(r.get("parameter_change")) for r in runs),
              runs_with_nonzero_return=signals,
              distinct_ood_profiles=len({(r["pool"],r["profile"]) for r in profiles}),
              paired_initialization_verified=True,learning="Exploratory only. Parameter change is not evidence of improved payoff."))
    return dict(steps=0)
