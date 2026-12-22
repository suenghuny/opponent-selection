"""PPO budget calibration. No final test panel is generated or accessed."""
from collections import defaultdict
import fcntl
from pathlib import Path

import numpy as np
import torch

from algorithms.deep_ppo import learn, policy_hash, seed
from experiments.deep_rl import provenance
from experiments.exp1 import save_csv, save_json
from experiments.exp2 import digest, read
from experiments.leduc_large import commit, verify
from games.deep_rl import make
from population.deep_rl import build_pool, load_actor, matchup, population, save_actor
from population.leduc_ood import require, revision


def configuration(game, mode):
    base = read(Path(f"configs/deep-rl-{game}-pilot-v2.json"))
    cfg = {k:base[k] for k in ("game", "device", "objective", "preprocessing", "ppo", "deterministic",
            "initial_policies", "payoff_per_role", "solver_feasibility_tolerance", "solver_time_limit_seconds")}
    cfg.update(read(Path("configs/deep-rl-calibration.json")), mode=mode)
    val = cfg["validation"]
    if mode == "smoke":
        cfg.update(population_size=4, checkpoints=[32,64,96,128], payoff_per_role=1)
        cfg["ppo"].update(rollout=32, minibatch=32, epochs=1)
        val.update(psro_steps=32, per_role=1)
    steps = cfg["checkpoints"]
    require(mode in ("smoke","full") and steps == sorted(set(steps)) and len(steps)==4
            and all(s>0 and s%cfg["ppo"]["rollout"]==0 for s in steps), "Invalid checkpoint grid")
    require(len(set(cfg["pool_seeds"]))==len(cfg["pool_seeds"])==2 and
            len(set(cfg["learner_seeds"]))==len(cfg["learner_seeds"])==3 and
            val["root"] not in (*cfg["pool_seeds"],base["ood"]["root"]) and
            val["match_seed"] != base["evaluation"]["seed"] and val["per_role"]>0
            and val["psro_steps"]>0 and cfg["population_size"] in (4,10)
            and cfg["ppo"]["gamma"]==1, "Invalid calibration design")
    cfg.update(psro_steps=steps[-1],learner_steps=steps[-1])
    return cfg


def trajectory(path, env, cfg, opponents, weights, init):
    """One uninterrupted run. Serialization is the only checkpoint side effect."""
    parents = list(map(policy_hash,opponents))
    weights = np.asarray(weights).tolist()

    def train(out):
        snapshots = []

        def snapshot(step, actor, completed, reward):
            snapshots.append(dict(save_actor(out,step,actor),steps=step,completed_episodes=completed,
                                  training_mean=reward/completed if completed else None))
            print(path.name, step, "steps,", completed, "episodes", flush=True)

        final,log = learn(env,opponents,weights,cfg,init,cfg["checkpoints"][-1],
                          checkpoints=cfg["checkpoints"],on_checkpoint=snapshot)
        require(policy_hash(final)==snapshots[-1]["hash"] and parents==list(map(policy_hash,opponents)),
                "Changed final snapshot or opponent")
        save_json(out/"training.json",dict(log,parents=parents,weights=weights,snapshots=snapshots))

    commit(path,train)
    log = read(path/"training.json")
    require(log["init"]==init and log["parents"]==parents and log["weights"]==weights
            and [r["steps"] for r in log["snapshots"]]==cfg["checkpoints"],"Incompatible trajectory")
    return load_actor(path,log["snapshots"][-1]),log


def prepare(root, env, cfg):
    jobs = {}
    val = cfg["validation"]
    validation = root/"validation"
    commit(validation,lambda out:build_pool(out,env,dict(cfg,psro_steps=val["psro_steps"]),val["root"]))
    panel = population(validation)
    seen = set(map(policy_hash,panel))
    n = cfg["population_size"]
    require(len(seen)==n,"Incomplete validation population")
    for i,pool_seed in enumerate(cfg["pool_seeds"]):
        folder = root/"pools"/str(i)

        def response(actors,weights,init,round_id,side):
            name = f"pool{i}-round{round_id}-side{side}"
            return trajectory(root/"runs"/name,env,cfg,actors,weights,init)

        commit(folder,lambda out:build_pool(out,env,cfg,pool_seed,response_trainer=response))
        actors = population(folder)
        hashes = list(map(policy_hash,actors))
        require(len(set(hashes))==n and seen.isdisjoint(hashes),"Overlapping populations")
        seen.update(hashes)
        history = read(folder/"manifest.json")["history"]
        for j,step in enumerate(history):
            for side,log in enumerate(step["responses"]):
                name = f"pool{i}-round{j}-side{side}"
                run = root/"runs"/name
                verify(run)
                stored = read(run/"training.json")
                require(stored["snapshots"][-1]["hash"]==log["hash"]==hashes[len(step["ids"])+side]
                        and stored["parents"]==step["ids"],"PSRO response mismatch")
                jobs[name] = dict(pool=i,method="PSRO-response",round=j,side=side)
        for learner in cfg["learner_seeds"]:
            name = f"pool{i}-uniform-{learner}"
            trajectory(root/"runs"/name,env,cfg,actors,np.full(n,1/n),seed(pool_seed,4,learner))
            jobs[name] = dict(pool=i,method="Uniform-All",learner_seed=learner)
    return panel,jobs


def evaluate(out, env, val, path, panel, snapshots):
    raw,means = [],[]
    for point in snapshots:
        actor = load_actor(path,point)
        values = []
        for j,opponent in enumerate(panel):
            # Reuse paired game seeds across budgets, pools, trajectories and roles.
            cell = matchup(env,actor,opponent,seed(val["match_seed"],j),val["per_role"],val["deterministic"])
            values.append(float(np.mean([r["payoff"] for r in cell])))
            raw.extend(dict(r,checkpoint=point["steps"],opponent=j,opponent_hash=policy_hash(opponent),
                            actor_hash=point["hash"]) for r in cell)
        means.append(dict(point,validation_payoff=float(np.mean(values))))
    save_csv(out/"episodes.csv",raw)
    save_json(out/"scores.json",means)


def report(out, rows, curves, cfg):
    from evaluation.exp2_report import plt

    save_csv(out/"checkpoints.csv",rows)
    save_csv(out/"training_curves.csv",curves)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["method"],r["steps"],r["pool"]].append(r)
    by_pool,summary = [],[]
    fig,axes = plt.subplots(1,2,figsize=(11,4),sharey=True)
    for ax,method in zip(axes,("Uniform-All","PSRO-response")):
        expected = len(cfg["learner_seeds"]) if method=="Uniform-All" else cfg["population_size"]-cfg["initial_policies"]
        for step in cfg["checkpoints"]:
            values = []
            for pool in range(len(cfg["pool_seeds"])):
                group = grouped[method,step,pool]
                require(len(group)==expected,"Missing calibration runs")
                payoff = np.mean([r["validation_payoff"] for r in group])
                values.append(payoff)
                by_pool.append(dict(method=method,steps=step,pool=pool,runs=expected,validation_payoff=payoff,
                                    mean_completed_episodes=np.mean([r["completed_episodes"] for r in group])))
            summary.append(dict(method=method,steps=step,validation_payoff=np.mean(values),
                                pool_sd=np.std(values,ddof=1),pools=len(values),runs=len(values)*expected))
        for pool in range(len(cfg["pool_seeds"])):
            ax.plot(cfg["checkpoints"],[r["validation_payoff"] for r in by_pool
                                        if r["method"]==method and r["pool"]==pool],ls="--",label=f"Pool {pool}")
        ax.plot(cfg["checkpoints"],[r["validation_payoff"] for r in summary if r["method"]==method],
                color="black",marker="o",label="Mean")
        ax.set_xscale("log",base=2)
        ax.set_xticks(cfg["checkpoints"],[f"{s:,}" for s in cfg["checkpoints"]],rotation=20)
        ax.set(title=method,xlabel="PPO timesteps per policy")
        ax.legend()
    axes[0].set_ylabel("Mean native validation payoff")
    fig.suptitle(cfg["game"]+" · "+cfg["mode"])
    fig.tight_layout()
    for ext in ("png","pdf"):
        fig.savefig(out/f"learning_curves.{ext}",dpi=160)
    plt.close(fig)
    save_csv(out/"per_pool.csv",by_pool)
    save_csv(out/"summary.csv",summary)


def run(output, game, mode):
    cfg = configuration(game,mode)
    torch.set_num_threads(1)
    env = make(game)
    root = output/game/mode
    root.mkdir(parents=True,exist_ok=True)
    with (root.parent/f".{mode}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity = provenance(cfg,env)
        identity["code"]["experiments/calibration.py"] = digest(Path(__file__))
        meta = root/"metadata.json"
        if meta.exists():
            require(read(meta)["identity"]==identity,"Changed calibration inputs. Use a new output root.")
        else:
            require(not any(root.iterdir()),"Expected an empty calibration directory")
            save_json(meta,dict(identity=identity,revision=revision()))
        panel,jobs = prepare(root,env,cfg)
        validation = dict(cfg["validation"],deterministic=cfg["deterministic"])
        rows,curves = [],[]
        for name,labels in jobs.items():
            path = root/"runs"/name
            log = read(path/"training.json")
            require({s["hash"] for s in log["snapshots"]}.isdisjoint(map(policy_hash,panel)),
                    "Validation actor overlap")
            folder = root/"evaluation"/name
            commit(folder,lambda out:evaluate(out,env,validation,path,panel,log["snapshots"]))
            info = dict(labels,run=name,init=log["init"])
            rows.extend(dict(info,**r) for r in read(folder/"scores.json"))
            curves.extend(dict(info,**r) for r in log["curve"])
        commit(root/"report",lambda out:report(out,rows,curves,cfg))
