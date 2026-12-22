"""Role-balanced empirical games and independent test panels."""
from time import perf_counter

import numpy as np

from algorithms.deep_ppo import ActorCritic, learn, play, policy_hash, seed
from experiments.exp1 import save_csv, save_json
from experiments.exp1_artifacts import fingerprint
from experiments.exp2 import archive, read
from population.leduc_ood import require
from selection.exp1 import Solver
from selection.game_theoretic import nash


def save_actor(folder, name, policy):
    archive(folder/f"{name}.npz",**policy)
    return dict(file=f"{name}.npz",hash=policy_hash(policy))


def load_actor(folder, entry):
    with np.load(folder/entry["file"],allow_pickle=False) as data:
        policy = {k:data[k] for k in data.files}
    require(policy_hash(policy)==entry["hash"],"Changed frozen actor")
    for array in policy.values():
        array.flags.writeable = False
    return policy


def population(folder):
    entries = read(folder/"manifest.json")["entries"]
    return [load_actor(folder,e) for e in entries]


def matchup(env, a, b, root, count, deterministic):
    return [play(env,a,b,seed(root,i),role,deterministic) for i in range(count) for role in (0,1)]


def cell_key(env, left, right, root, count, deterministic):
    return fingerprint(dict(environment=env.metadata,left=left,right=right,root=root,
                            count=count,roles=[0,1],deterministic=deterministic))


def empirical(env, actors, cfg, root, cache):
    """Cache the two ordered role samples together. Never infer the reverse cell."""
    count = cfg["payoff_per_role"]
    mode = cfg["deterministic"]
    ids = [policy_hash(a) for a in actors]
    g = np.empty((len(actors),len(actors)))
    for i,left in enumerate(ids):
        for j,right in enumerate(ids):
            key = cell_key(env,left,right,root,count,mode)
            if key not in cache:
                started = perf_counter()
                raw = matchup(env,actors[i],actors[j],root,count,mode)
                cache[key] = dict(i=i,j=j,left=left,right=right,raw=raw,seconds=perf_counter()-started)
            cell = cache[key]
            require((cell["left"],cell["right"])==(left,right),"Invalid cell identity")
            g[i,j] = np.mean([r["payoff"] for r in cell["raw"]])
    return g


def build_pool(out, env, cfg, root, *, response_trainer=None):
    solver = Solver(cfg["solver_feasibility_tolerance"],cfg["solver_time_limit_seconds"])
    entries,actors,history,cache = [],[],[],{}
    def add(actor, origin, init):
        require(policy_hash(actor) not in {e["hash"] for e in entries},
                f"Duplicate PSRO actor from {origin}, seed {init}. Generation aborted.")
        entries.append(dict(save_actor(out,len(actors),actor),origin=origin,init=init))
        actors.append(actor)

    for i in range(cfg["initial_policies"]):
        init = seed(root,1,i)
        add(ActorCritic(env.features,env.actions,cfg["ppo"]["width"],init).frozen(),"initial",init)
    while len(actors)<cfg["population_size"]:
        g = empirical(env,actors,cfg,seed(root,2),cache)
        ne = nash(g,solver)
        step = dict(ids=[e["hash"] for e in entries],matrix=g.tolist(),nash=ne.diagnostics,
                    x=ne.x.tolist(),q=ne.q.tolist(),responses=[])
        pending = []
        # Both actors play both seats. A column response maximizes its own payoff vs x.
        for side,weights in enumerate((ne.q,ne.x)):
            init = seed(root,3,len(history),side)
            if response_trainer is None:
                actor,log = learn(env,actors,weights,cfg,init,cfg["psro_steps"])
            else:
                actor,log = response_trainer(actors,weights,init,len(history),side)
            pending.append((actor,("row","column")[side],init))
            step["responses"].append(dict(log,hash=policy_hash(actor)))
        require([policy_hash(a) for a in actors]==step["ids"],"Mutated parent")
        for item in pending:
            add(*item)
        history.append(step)
    save_json(out/"cache.json",cache)
    save_json(out/"manifest.json",dict(root=root,entries=entries,history=history,duplicate_rule="abort",
                                       duplicates=0,population_hash=fingerprint([e["hash"] for e in entries])))
    return dict(steps=sum(r["steps"] for c in cache.values() for r in c["raw"])+
                sum(r["learner_steps"] for h in history for r in h["responses"]),
                cell_steps=sum(r["steps"] for c in cache.values() for r in c["raw"]),
                cell_seconds=sum(c["seconds"] for c in cache.values()))


def payoff(out, env, cfg, pool):
    actors = population(pool)
    root = read(pool/"manifest.json")["root"]
    cache = read(pool/"cache.json")
    existing = set(cache)
    g = empirical(env,actors,cfg,seed(root,2),cache)
    require(len(cache)==g.size,"Payoff cache incompatible with final game")
    raw,stats = [],[]
    for key,cell in cache.items():
        i,j = cell["i"],cell["j"]
        raw.extend(dict(r,cell=key,i=i,j=j,left=cell["left"],right=cell["right"]) for r in cell["raw"])
        paired = np.array([r["payoff"] for r in cell["raw"]]).reshape(-1,2).mean(axis=1)
        n = len(paired)
        require(abs(paired.mean()-g[i,j])<1e-10,"Role averaging error")
        stats.append(dict(i=i,j=j,cell=key,count=2*n,seed_pairs=n,mean=g[i,j],
                          se=paired.std(ddof=1)/np.sqrt(n) if n>1 else None,
                          half_sample_mean=paired[:n//2].mean() if n>1 else None,
                          abs_half_change=abs(paired[:n//2].mean()-paired.mean()) if n>1 else None,
                          reused=key in existing,seconds=cell["seconds"]))
    save_csv(out/"raw.csv",raw)
    save_csv(out/"cells.csv",stats)
    archive(out/"game.npz",G=g,p=np.full(len(g),1/len(g)))
    return dict(steps=sum(r["steps"] for r in raw if r["cell"] not in existing),
                reused=len(existing),cells=g.size,episodes=len(raw))


def build_panel(out, env, cfg, panel, forbidden):
    settings = cfg["ood"]
    kind = "tracker" if cfg["game"]=="slimevolley" else "gait"
    families = [kind]*settings[kind+"s"]+["self_play"]*settings["self_play"]
    entries,duplicates = [],[]
    steps = 0
    for i,family in enumerate(families):
        for attempt in range(settings["retries"]+1):
            init = seed(settings["root"],panel,i,attempt)
            if family == "self_play":
                policy,training = learn(env,[],[1.],cfg,init,settings["self_play_steps"],self_play=True)
                steps += training["learner_steps"]
                details = dict(training=training)
            else:
                rng = np.random.default_rng(init)
                values = [rng.uniform(*bounds) for bounds in settings[kind+"_ranges"]]
                policy = {kind:np.array(values)}
                details = dict(parameters=values)
            h = policy_hash(policy)
            if h not in forbidden:
                entries.append(dict(save_actor(out,i,policy),init=init,family=family,attempt=attempt,**details))
                forbidden.add(h)
                break
            duplicates.append(dict(init=init,hash=h))
        else:
            raise ValueError(f"OOD duplicate limit reached {duplicates}")
    save_json(out/"manifest.json",dict(panel=panel,root=settings["root"],entries=entries,duplicates=duplicates,
                                      panel_hash=fingerprint([e["hash"] for e in entries])))
    return dict(steps=steps)
