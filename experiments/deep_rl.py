"""Serial, opt-in simulator stages with atomic per-unit checkpoints."""
from pathlib import Path
from importlib import metadata
from time import perf_counter
import fcntl
import resource
import sys
import unittest

import numpy as np
import torch

from algorithms.deep_ppo import learn, policy_hash, seed
from experiments.baseline_fixed import selections
from experiments.exp1 import save_json, save_csv
from experiments.exp1_artifacts import fingerprint
from experiments.exp2 import digest, read
from experiments.leduc_large import commit, verify
from games.deep_rl import Blocked, make
from population.deep_rl import build_pool, build_panel, payoff, load_actor, save_actor, population, matchup
from population.leduc_ood import require, revision

STAGES = ("pools","payoff","select","train","ood","evaluate","report")
GAMES = ("slimevolley","sumo-ants")
PFSP = "PFSP-Hard-Full"


def stages(cfg):
    return STAGES[:2]+("singletons",)+STAGES[2:] if cfg.get("baselines_v2") else STAGES


def validate(cfg,game):
    require("baselines_v2" not in cfg or cfg["baselines_v2"] is True, "Invalid fixed extension")
    if cfg["mode"]=="production" and (cfg.get("approved") is not True or None in cfg.values()):
        raise Blocked("Production requires an explicitly approved and completed configuration")
    expected = ("native_episode_return","identity") if game=="slimevolley" else ("terminal_zero_sum","time_fraction")
    require(cfg["game"]==game and (cfg["objective"],cfg["preprocessing"])==expected,
            "Mismatched game, preprocessing or payoff")
    require(cfg["mode"] in ("smoke","pilot","production") and cfg["device"]=="cpu"
            and cfg["ppo"]["gamma"]==1 and cfg["duplicate_rule"]=="abort", "Unsupported experiment settings")
    for key in ("pool_seeds","learner_seeds","seeds","k_values"):
        require(len(set(cfg[key]))==len(cfg[key])>0 and min(cfg[key])>=0,f"Invalid {key}")
    n = cfg["population_size"]
    require(0 < cfg["initial_policies"] < n and (n-cfg["initial_policies"])%2==0
            and 1<=min(cfg["k_values"])<=max(cfg["k_values"])<=n,"Invalid paired PSRO expansion or K")
    require(cfg["solver_feasibility_tolerance"]==1e-9 and cfg["solver_time_limit_seconds"]>0,
            "Selector settings differ from repository conventions")
    pf = cfg["pfsp"]
    require(pf["draw"]=="nonwin" and 0 < pf["refresh_rollouts"]*cfg["ppo"]["rollout"] < cfg["learner_steps"]
            and min(pf["per_role"],pf["alpha"],cfg["payoff_per_role"],cfg["psro_steps"],
                    cfg["evaluation"]["per_role"],cfg["ood"]["panels"],cfg["ood"]["self_play_steps"],
                    cfg["ood"]["self_play"],cfg["ood"]["trackers" if game=="slimevolley" else "gaits"])>0,
            "Incomplete evaluation or learning budgets")


def training_config(cfg):
    return {k:v for k,v in cfg.items() if k not in ("ood","evaluation","stats")}


def provenance(cfg,env):
    files = ["main.py","games/deep_rl.py","games/sumo_ants.py","algorithms/deep_ppo.py",
             "population/deep_rl.py","experiments/deep_rl.py","evaluation/deep_rl.py",
             "experiments/baseline_fixed.py","experiments/baseline_pfsp.py","experiments/exp2.py",
             "experiments/leduc_large.py","evaluation/leduc_large_report.py","selection/exp1.py",
             "selection/static.py","selection/game_theoretic.py","requirements-deep-rl.txt"]
    if cfg.get("baselines_v2"):
        files.extend(["selection/extended.py","evaluation/extended.py"])
    deps = ["numpy","torch","scipy","open-spiel","matplotlib"]
    deps.extend(["gym","slimevolleygym","opencv-python"] if cfg["game"]=="slimevolley" else ["mujoco"])
    packages = {}
    for name in deps:
        dist = metadata.distribution(name)
        packages[name] = dict(version=dist.version,record=fingerprint(dist.read_text("RECORD")))
    return dict(config=cfg,python=sys.version,environment=env.metadata,packages=packages,
                training_config_hash=fingerprint(training_config(cfg)),code={p:digest(Path(p)) for p in files})


def singleton_unit(out, root, cfg, env, i):
    folder = root/"pools"/str(i)
    manifest = read(folder/"manifest.json")
    opponents = population(folder)
    base = manifest["root"]
    entries, raw = [], []
    h = np.empty((len(opponents),)*2)
    start = perf_counter()
    for j,q in enumerate(np.eye(len(h))):
        init = seed(base,5,j)
        actor, log = learn(env,opponents,q,cfg,init,cfg["learner_steps"])
        require(log["learner_steps"]==cfg["learner_steps"] and all(
            e["opponent"]==j and e["hash"]==manifest["entries"][j]["hash"] for e in log["episodes"]),
            "Invalid singleton trace")
        entries.append(dict(save_actor(out,j,actor),init=init,opponent=j,log=log))
    trained = perf_counter()
    for j,entry in enumerate(entries):
        actor = load_actor(out,entry)
        for l,opponent in enumerate(opponents):
            cell = matchup(env,actor,opponent,seed(base,2),cfg["payoff_per_role"],cfg["deterministic"])
            h[j,l] = np.mean([r["payoff"] for r in cell])
            raw.extend(dict(r,singleton=j,opponent=l) for r in cell)
    require([policy_hash(a) for a in opponents]==[e["hash"] for e in manifest["entries"]],"Opponent mutation")
    prep = dict(singleton_steps=sum(e["log"]["total_steps"] for e in entries),
                feature_steps=sum(r["steps"] for r in raw), singleton_seconds=trained-start,
                feature_seconds=perf_counter()-trained,prep_seconds=perf_counter()-start,
                unique_brs=len({e["hash"] for e in entries}),feature_hash=fingerprint(h.tolist()))
    save_csv(out/"raw.csv",raw)
    save_json(out/"manifest.json",dict(entries=entries,H=h.tolist(),prep=prep,
              population_hash=manifest["population_hash"]))
    return dict(prep,steps=prep["singleton_steps"]+prep["feature_steps"])


def select_rows(cfg, i, g, pool_hash, features=None):
    n = len(g)
    data = dict(A=g,target_weights=np.full(n,1/n),pool=range(n))
    common = dict(game=cfg["game"],params=cfg)
    if cfg.get("baselines_v2"):
        common["baselines_v2"] = True
        require(features and features["population_hash"]==pool_hash and
                fingerprint(features["H"])==features["prep"]["feature_hash"],"Wrong singleton data")
        data.update(H=np.array(features["H"]),prep=features["prep"],population_hash=pool_hash)
    rows = []
    for r,_ in selections(common,dict(pool=i),data):
        if r["method"]=="All":
            r["method"]="Uniform-All"
        rows.append(r)
    rows.append(dict(method=PFSP,K=None,selection_seed=None,status="ok",selection_seconds=0.,
                     support=n,selected_ids=list(range(n)),weights=data["target_weights"].tolist(),
                     reference=data["target_weights"].tolist(),pool_size=n))
    for j,r in enumerate(rows):
        r.update(id=j,pool=i,population_hash=pool_hash,matrix_hash=fingerprint(g.tolist()))
    return rows


def select_unit(out,root,cfg,i):
    pool_hash = read(root/"pools"/str(i)/"manifest.json")["population_hash"]
    with np.load(root/"payoff"/str(i)/"game.npz") as arrays:
        g,p = arrays["G"],arrays["p"]
    require(g.shape==(cfg["population_size"],)*2 and np.all(p==1/len(g)), "Incompatible game")
    features = read(root/"singletons"/str(i)/"manifest.json") if cfg.get("baselines_v2") else None
    rows = select_rows(cfg,i,g,pool_hash,features)
    save_json(out/"selections.json",rows)
    return dict(steps=0,failures=sum(r["status"]!="ok" for r in rows))


def plans(root,cfg):
    for i in range(len(cfg["pool_seeds"])):
        for r in read(root/"select"/str(i)/"selections.json"):
            for learner in cfg["learner_seeds"]:
                yield f"{i}-{r['id']}-{learner}",r,learner


def train_unit(out,root,cfg,env,r,learner):
    pool = root/"pools"/str(r["pool"])
    opponents = population(pool)
    manifest = read(pool/"manifest.json")
    require(manifest["population_hash"]==r["population_hash"],"Wrong training population")
    init = seed(manifest["root"],4,learner)
    actor,log = learn(env,opponents,r["weights"],cfg,init,cfg["learner_steps"],adaptive=r["method"]==PFSP)
    require([policy_hash(a) for a in opponents]==[e["hash"] for e in manifest["entries"]],"Opponent mutation")
    save_json(out/"policy.json",dict(save_actor(out,"actor",actor),selection=fingerprint(r),
                                  learner_seed=learner,**log))
    return dict(steps=log["total_steps"],learner_steps=log["learner_steps"],match_steps=log["match_steps"],
                match_seconds=log["match_seconds"],learner_seconds=log["learner_seconds"])


def evaluate_unit(out,root,cfg,env,name):
    training = root/"train"/name
    actor = load_actor(training,read(training/"policy.json"))
    test = cfg["evaluation"]
    rows = []
    for j in range(cfg["ood"]["panels"]):
        panel = root/"ood"/str(j)
        entries = read(panel/"manifest.json")["entries"]
        for k,e in enumerate(entries):
            episodes = matchup(env,actor,load_actor(panel,e),seed(test["seed"],j,k),
                               test["per_role"],cfg["deterministic"])
            rows.extend(dict(x,panel=j,opponent=k,family=e["family"],opponent_hash=e["hash"],
                             policy_hash=policy_hash(actor),weight=1/(len(entries)*len(episodes)*cfg["ood"]["panels"]))
                        for x in episodes)
    save_csv(out/"episodes.csv",rows)
    save_json(out/"result.json",dict(mean=float(np.mean([r["payoff"] for r in rows])),episodes=len(rows)))
    return dict(steps=sum(r["steps"] for r in rows))


def profiles(out,root,cfg,env,i):
    """Training probes only. These diagnostic interactions never feed back into learning."""
    probes = population(root/"pools"/str(i))
    with np.load(root/"payoff"/str(i)/"game.npz") as data:
        g = data["G"]
    rows,raw,columns = [],[],[]
    for j in range(cfg["ood"]["panels"]):
        folder = root/"ood"/str(j)
        for k,e in enumerate(read(folder/"manifest.json")["entries"]):
            enemy = load_actor(folder,e)
            col = []
            for b,probe in enumerate(probes):
                episodes = matchup(env,probe,enemy,seed(cfg["pool_seeds"][i],2),
                                   cfg["payoff_per_role"],cfg["deterministic"])
                col.append(float(np.mean([x["payoff"] for x in episodes])))
                raw.extend(dict(x,panel=j,opponent=k,probe=b) for x in episodes)
            columns.append(col)
            rows.append(dict(pool=i,panel=j,opponent=k,family=e["family"],profile=col,
                             nearest_training_linf=float(abs(g.T-col).max(axis=1).min())))
    for j,r in enumerate(rows):
        r["nearest_ood_linf"] = min(float(np.max(abs(np.subtract(r["profile"],c))))
                                    for k,c in enumerate(columns) if k!=j)
    save_csv(out/"profiles.csv",rows)
    save_csv(out/"raw.csv",raw)
    return dict(steps=sum(r["steps"] for r in raw))


def unit(path, build):
    def timed(out):
        start = perf_counter()
        record = build(out)
        seconds = perf_counter()-start
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        save_json(out/"cost.json",dict(record,seconds=seconds,steps_per_second=record["steps"]/seconds,
                  peak_rss_bytes=rss if sys.platform=="darwin" else rss*1024,gpu_bytes=0))
    commit(path,timed)


def stage_files(folder):
    return {p.name:fingerprint(verify(p)) for p in sorted(folder.iterdir()) if p.is_dir()
            and (p/"done.json").exists()}


def check_stage(root,stage):
    seal = read(root/f"{stage}.json")
    require(seal==stage_files(root/stage) and seal, f"Changed or missing {stage} units")


def execute(stage,root,cfg,env):
    folder = root/stage
    if stage in ("pools","payoff","singletons","select"):
        for i,s in enumerate(cfg["pool_seeds"]):
            if stage=="pools":
                unit(folder/str(i),lambda out:build_pool(out,env,cfg,s))
            elif stage=="singletons":
                unit(folder/str(i),lambda out:singleton_unit(out,root,cfg,env,i))
            elif stage=="payoff":
                unit(folder/str(i),lambda out:payoff(out,env,cfg,root/"pools"/str(i)))
            else:
                unit(folder/str(i),lambda out:select_unit(out,root,cfg,i))
    elif stage=="train":
        for name,r,learner in plans(root,cfg):
            if r["status"]=="ok":
                unit(folder/name,lambda out:train_unit(out,root,cfg,env,r,learner))
            else:
                unit(folder/name,lambda out:failed(out,r))
    elif stage=="ood":
        hashes = [r["hash"] for i in range(len(cfg["pool_seeds"]))
                  for r in read(root/"pools"/str(i)/"manifest.json")["entries"]]
        forbidden = set(hashes)
        for j in range(cfg["ood"]["panels"]):
            unit(folder/str(j),lambda out:build_panel(out,env,cfg,j,forbidden.copy()))
            for e in read(folder/str(j)/"manifest.json")["entries"]:
                require(e["hash"] not in forbidden,"Training or OOD overlap")
                forbidden.add(e["hash"])
    elif stage=="evaluate":
        panel_hashes = {e["hash"] for j in range(cfg["ood"]["panels"])
                        for e in read(root/"ood"/str(j)/"manifest.json")["entries"]}
        for name,r,_ in plans(root,cfg):
            if r["status"]=="ok":
                require(read(root/"train"/name/"policy.json")["hash"] not in panel_hashes,
                        "Frozen friendly actor overlaps OOD panel")
        for name,r,_ in plans(root,cfg):
            if r["status"]=="ok":
                unit(folder/name,lambda out:evaluate_unit(out,root,cfg,env,name))
        for i in range(len(cfg["pool_seeds"])):
            unit(folder/f"profiles-{i}",lambda out:profiles(out,root,cfg,env,i))
    else:
        from evaluation.deep_rl import report
        unit(folder/"tables",lambda out:report(out,root,cfg))


def failed(out, r):
    save_json(out/"failure.json",r)
    return dict(steps=0,failed=True)


def run(game,stage,config,root,workers):
    require(workers==1,"Use --workers 1 for serial native simulation")
    cfg = read(config)
    validate(cfg,game)
    torch.set_num_threads(1)
    env = make(game)
    identity = provenance(cfg,env)
    root.mkdir(parents=True,exist_ok=True)
    with (root.parent/f".{root.name}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path = root/"metadata.json"
        if path.exists():
            require(read(path)["identity"]==identity,"Incompatible config, code, environment or dependencies")
        else:
            require(stage=="pools" and not any(root.iterdir()),"Start pools in a fresh directory")
            save_json(path,dict(identity=identity,revision=revision()))
        previous = stages(cfg)[:stages(cfg).index(stage)]
        for prior in previous:
            check_stage(root,prior)
        seal = root/f"{stage}.json"
        if seal.exists():
            check_stage(root,stage)
            print(stage,"already verified")
            return
        try:
            execute(stage,root,cfg,env)
            for prior in previous:
                check_stage(root,prior)
            save_json(seal,stage_files(root/stage))
            check_stage(root,stage)
        except (Exception,KeyboardInterrupt) as exc:
            save_json(root/f"failure-{stage}.json",dict(stage=stage,reason=repr(exc),
                      diagnostics=getattr(exc,"diagnostics",None)))
            raise


def smoke(root,workers):
    require(workers==1,"Serial verification requires --workers 1")
    root.mkdir(parents=True,exist_ok=True)
    require(not any(root.iterdir()) or (root/"suite.json").is_file(),"Use a fresh smoke directory")
    files = {g:Path(f"configs/deep-rl-{g}-smoke.json") for g in GAMES}
    suite = {g:digest(f) for g,f in files.items()}
    if (root/"suite.json").exists():
        require(suite==read(root/"suite.json"),"Incompatible smoke configs")
    else:
        save_json(root/"suite.json",suite)
    torch.set_num_threads(1)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover("tests","test_deep_rl*.py"))
    outcome = dict(tests=result.testsRun,skipped=len(result.skipped),errors=len(result.errors),
                   failures=len(result.failures),games={})
    for game,file in files.items():
        try:
            require(read(file)["mode"]=="smoke","Expected smoke config")
            for stage in STAGES:
                run(game,stage,file,root/game,workers)
            audit = read(root/game/"report/tables/audit.json")
            require(audit["failed"]==0,"Selection failure in smoke")
            require(audit["changed_actors"]==audit["runs"] and audit["runs_with_nonzero_return"]>0,
                    "No payoff signal or missing learner updates in smoke")
            outcome["games"][game] = audit
        except Exception as exc:
            outcome["games"][game] = dict(error=repr(exc))
            print(game,repr(exc),file=sys.stderr)
    save_json(root/"verification.json",outcome)
    if (not result.testsRun or result.skipped or not result.wasSuccessful()
            or any("error" in r for r in outcome["games"].values())):
        raise SystemExit("Deep RL verification incomplete. See verification.json")
    print("Verified both simulators",outcome["tests"],"tests")
