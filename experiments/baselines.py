"""Opt-in stage driver shared by three independent baseline protocols."""
import csv
import fcntl
import gzip
from importlib.metadata import version
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from evaluation.leduc_ood import reference, seat_payoffs
from evaluation.payoff_holdout import matrix_pool, read_snapshot
from experiments import exp1, exp2, leduc_large as large
from experiments.baseline_fixed import fixed
from experiments.exp1 import save_json
from experiments.exp1_artifacts import fingerprint
from experiments.exp2 import archive, digest, parallel, read
from experiments.payoff_freeze import array_hash, check
from games.leduc import leduc
from population.leduc_ood import require, revision


def configuration(protocol, game, path):
    cfg = read(path)
    require((cfg["protocol"], cfg["game"]) == (protocol, game), "Mismatched protocol or game")
    require("baselines_v2" not in cfg or (cfg["baselines_v2"] is True and protocol=="baseline-fixed"),
            "Invalid fixed extension")
    d = read(Path(cfg["design"]))
    if cfg["mode"] == "smoke":
        require("archive" not in cfg, "Smoke must be independent")
        d.update(cfg["fixture"])
    elif cfg["mode"] == "full":
        require(protocol == "baseline-fixed" or cfg.get("production_approved") is True,
                "Production PPO and PSRO settings require approval")
    else:
        raise ValueError("Unknown baseline mode")
    if game == "leduc":
        d["panel"] = read(Path(d["ood_config"]))
    if protocol in ("baseline-fixed", "baseline-pfsp"):
        require(d["k_values"] and len(set(d["k_values"]))==len(d["k_values"]), "Invalid selection grid")
    if protocol == "baseline-pfsp":
        seeds = cfg["pfsp"]["learner_seeds"]
        require(game=="leduc" and seeds and len(set(seeds))==len(seeds), "Expected distinct PPO learner seeds")
    if protocol == "baseline-psro":
        budgets = cfg["psro"]["compression_budgets"]
        require(budgets and min(budgets)>0 and len(set(budgets))==len(budgets), "Invalid PSRO budgets")
    cfg["params"] = d
    return cfg


def instances(cfg):
    d = cfg["params"]
    if cfg["game"] == "leduc":
        return [dict(name=f"pool-{i}", pool=i) for i in range(d["pools"])]
    n = d["population_size"]
    return [dict(name=f"{f}-m{m}-n{n}-seed{s}", family=f, m=m, instance_seed=s)
            for f,m,s in product(d["families"], d["action_counts"], d["instance_seeds"])]


def compatible_archive_code(path, archived_hash):
    current = digest(Path(path))
    # Only this reviewed GEMV -> einsum change is compatible with the sealed
    # Leduc inputs. New study metadata still fingerprints the actual source.
    return current == archived_hash or (
        path == "selection/exp1.py"
        and archived_hash == "62f6492e89908cc50a07a5a3c1683982f80237905f291f7503408aa2621c62e0"
        and current == "b1a3d8e830ea45760ea8d426eb412bd4efe2544aa863adf7ba3c29279470af7a"
    )


def source(cfg, evaluate):
    if "archive" not in cfg:
        return {}
    root = Path(cfg["archive"])
    d = cfg["params"]
    if cfg["game"] == "matrix":
        require(digest(root/"frozen/metadata.json") == cfg["metadata_hash"], "Matrix snapshot changed")
        meta, stamp, snapshots = read_snapshot(root/"frozen")
        require(meta["game"] == "matrix" and {k:v for k,v in meta["config"].items() if k != "matrix_gp"} == d,
                "Unmatched Exp1 design")
        for src in meta["sources"]:
            base = Path(src["path"])
            require(digest(base/"metadata.json") == src["metadata"] and
                    digest(base/"raw/distributions.jsonl") == src["distributions"], "Changed Exp1 archive")
        if evaluate:
            file = root/"evaluation/primary/metadata.json"
            require(digest(file) == cfg["holdout_hash"] and read(file)["training_fingerprint"] == stamp
                    and read(file)["seed"] == cfg["id_seed"], "Unmatched matrix holdouts")
        return dict(training=stamp)
    require(digest(root/"metadata.json") == cfg["metadata_hash"], "Leduc metadata changed")
    meta = read(root/"metadata.json")["identity"]
    require(meta["config"] == d and all(compatible_archive_code(f,h) for f,h in meta["code"].items()),
            "Incompatible Leduc archive")
    stamps = {}
    for stage in (("pools","freeze","ood","evaluate") if evaluate else ("pools","freeze")):
        file = root/f"{stage}.json"
        require(read(file) == large.stage_files(root, d, stage), f"Changed {stage} seal")
        stamps[stage] = digest(file)
    return stamps


def inputs(root, cfg, instance):
    d, name = cfg["params"], instance["name"]
    if cfg["game"] == "matrix":
        data = exp1.generate_instance(instance["family"], instance["m"], instance["instance_seed"], d)
        if "archive" in cfg:
            frozen = Path(cfg["archive"])/"frozen"
            meta = read(frozen/"metadata.json")
            info = read(frozen/f"{name}.json")["training"]
            file = Path(meta["sources"][0]["path"])/f"raw/instances/{name}.npz"
            require(digest(file) == info["pool_hash"], "Training pool changed")
            with np.load(file) as old:
                require(all(np.array_equal(data[k],old[k]) for k in ("A","B","P","C","target_weights")),
                        "Exp1 inputs differ from archive")
        data["pool"] = data["P"].T
        return data
    folder = Path(cfg.get("archive", root))/"training"/name
    if "archive" not in cfg:
        large.verify(folder)
    pool, info = exp2.load_pool(folder)
    a, _ = exp2.load_matrix(folder, info["pool_hash"])
    return dict(pool=pool, A=a, target_weights=np.full(len(pool),1/len(pool)))


def train_job(job):
    root, cfg, inst = job
    def build(out):
        data = inputs(root, cfg, inst)
        if cfg["protocol"] == "baseline-fixed":
            generated = fixed(cfg, inst, data, out)
        elif cfg["protocol"] == "baseline-pfsp":
            from experiments.baseline_pfsp import train
            generated = train(cfg, inst, data, out)
        else:
            from experiments.baseline_psro import train
            generated = train(cfg, inst, data, out)
        records, policies = [], []
        for r, table in generated:
            if table is not None:
                r.update(policy_index=len(policies), policy_hash=array_hash(table), policy_path="policies.npz")
                policies.append(table)
            records.append(r)
        archive(out/"policies.npz", policies=np.array(policies))
        fields = ("A","target_weights","pool","B","C")
        arrays = {k:data[k] for k in fields if k in data}
        archive(out/"inputs.npz", **arrays)
        save_json(out/"manifest.json", dict(instance=inst, records=records,
                    protocol=cfg["protocol"],
                    input_hashes={k:array_hash(a) for k,a in arrays.items()},
                    opponent_hashes=list(map(array_hash,data["pool"])),
                    objective="expected_payoff" if cfg["game"] == "matrix" else "expected_chips"))
    large.commit(root/"frozen"/inst["name"], build)


def panel_data(root, cfg, inst):
    d, name = cfg["params"], inst["name"]
    base = Path(cfg.get("archive", root))
    if cfg["game"] == "matrix":
        seed = cfg["id_seed"]
        opponents = matrix_pool(d, inst, seed)
        if "archive" in cfg:
            folder = base/"evaluation/primary"
            meta = read(folder/"metadata.json")
            item = next(p for p in meta["pools"] if p["instance"] == name)
            with np.load(folder/f"{name}.npz") as old:
                require(item["holdout_hash"] == array_hash(opponents) and
                        np.array_equal(old["opponents"],opponents), "Unmatched matrix panel")
                check(old["weights"], np.full(len(opponents),1/len(opponents)))
        yield "id", inst["instance_seed"], seed, opponents
    else:
        for kind,j,seed in [("id", inst["pool"], d["id_seed"])]+[
                ("ood", j, s) for j,s in enumerate(d["ood_seeds"])]:
            folder = base/kind/(name if kind=="id" else str(j))
            large.verify(folder)
            with np.load(folder/"tables.npz") as data:
                opponents = data["tables"]
            require(len(opponents) == d[kind+"_size"] and list(map(array_hash,opponents)) ==
                    [r["policy_hash"] for r in read(folder/"entries.json")], "Unmatched panel")
            yield kind,j,seed,opponents


def score(cfg, policies, opponents, b):
    if cfg["game"] == "matrix":
        return np.einsum("ia,ab,jb->ij",policies,b,opponents)[:,:,None]
    game = leduc()
    reaches = np.stack([game.realization(t) for t in policies])
    _, coeff = game.coefficients(opponents)
    seats = seat_payoffs(game, reaches, coeff)
    check(seats.mean(axis=2), np.einsum("ij,jk->ik",reaches,coeff))
    check(seats[0,0], reference(game,policies[0],opponents[0]))
    return seats


def evaluate_job(job):
    root, cfg, inst = job
    name = inst["name"]
    frozen = root/"frozen"/name
    manifest = read(frozen/"manifest.json")
    with np.load(frozen/"policies.npz") as data:
        policies = data["policies"]
    with np.load(frozen/"inputs.npz") as data:
        b = data.get("B")
    records = [r for r in manifest["records"] if r["status"] == "ok"]
    require(list(map(array_hash,policies)) == [r["policy_hash"] for r in records], "Changed friendly policy")

    def build(out):
        results = []
        with gzip.open(out/"encounters.csv.gz","wt",newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["instance","run","policy_hash","split","panel","seed","opponent","weight",
                             "seat0","seat1","payoff"])
            for kind,j,seed,tables in panel_data(root,cfg,inst):
                require(not set(map(array_hash,tables)).intersection(manifest["opponent_hashes"]),
                        "Holdout overlaps training")
                start = perf_counter()
                seats = score(cfg,policies,tables,b) if records else []
                for r in records:
                    if r.get("output") == "mixture":
                        with np.load(frozen/r["population_path"]) as saved:
                            individual = score(cfg,saved["rows"],tables,b)
                        check(seats[r["policy_index"]],np.einsum("i,ijk->jk",r["post_x"],individual))
                elapsed = perf_counter()-start
                panel_hash = array_hash(tables)
                families = {}
                if cfg.get("baselines_v2") and kind=="ood":
                    folder = Path(cfg.get("archive",root))/"ood"/str(j)
                    for pos, entry in enumerate(read(folder/"entries.json")):
                        families.setdefault(entry["family"],[]).append(pos)
                for r, pairs in zip(records,seats,strict=True):
                    run = r["policy_index"]
                    values = pairs.mean(axis=1)
                    for a, (pair,value) in enumerate(zip(pairs,values)):
                        writer.writerow([name,run,r["policy_hash"],kind,j,seed,a,1/len(tables),
                                         pair[0] if len(pair)==2 else "",pair[1] if len(pair)==2 else "",value])
                    results.append(dict(run=run,split=kind,panel=j,seed=seed,panel_hash=panel_hash,
                                        opponents=len(tables),test_payoff=float(values.mean()),
                                        score_seconds=elapsed/len(records)))
                    if families:
                        results[-1]["families"] = {f:float(values[ix].mean()) for f,ix in families.items()}
        save_json(out/"scores.json", results)
    large.commit(root/"evaluation"/name,build)


def seal(root,cfg,stage):
    return {i["name"]:fingerprint(large.verify(root/stage/i["name"])) for i in instances(cfg)}


def finish(root, cfg, stage):
    value = seal(root,cfg,stage)
    file = root/f"{stage}.json"
    if file.exists():
        require(read(file) == value, "Modified stage")
    else:
        save_json(file,value)


def pipeline(stage, cfg, root, workers):
    evaluating = stage in ("evaluate","report")
    sources = source(cfg, evaluating)
    files = [Path("main.py"), *(p for folder in ("selection","experiments","evaluation","games","population","algorithms")
                                for p in Path(folder).glob("*.py"))]
    metadata = dict(config=cfg, inputs={k:v for k,v in sources.items() if k not in ("ood","evaluate")},
                    code={str(p):digest(p) for p in files},
                    versions={k:version(k) for k in ("numpy","scipy","torch","open-spiel","matplotlib")})
    path = root/"metadata.json"
    if path.exists():
        require(read(path)["identity"] == metadata,"Incompatible study configuration, source or dependency")
    else:
        require(not evaluating and not any(root.iterdir()), "Start training in an empty directory")
        save_json(path,dict(identity=metadata,revision=revision()))
    jobs = [(root,cfg,i) for i in instances(cfg)]
    d = cfg["params"]
    fresh_leduc = cfg["game"]=="leduc" and "archive" not in cfg
    pool_jobs = [(root,d,i) for i in range(d.get("pools",0))]
    if not evaluating:
        if fresh_leduc:
            parallel(large.pool_job,pool_jobs,workers)
        parallel(train_job,jobs,workers)
        finish(root,cfg,"frozen")
        return
    require(read(root/"frozen.json") == seal(root,cfg,"frozen"),"Unsealed training inputs")
    if stage == "evaluate":
        if fresh_leduc:
            parallel(large.id_job,pool_jobs,workers)
            large.panels(root,d,workers)
            large.validate_panels(root,d)
        parallel(evaluate_job,jobs,workers)
        finish(root,cfg,"evaluation")
        require(read(root/"frozen.json") == seal(root,cfg,"frozen"),"Training changed during testing")
        if not (root/"evaluation_sources.json").exists():
            save_json(root/"evaluation_sources.json",sources)
    require(read(root/"evaluation_sources.json")==sources and read(root/"evaluation.json")==seal(root,cfg,"evaluation"),
            "Evaluation source or seal mismatch")
    if stage == "report":
        from evaluation.baseline_report import report
        large.commit(root/"report",lambda out: report(root,cfg,out))


def run(protocol, stage, game, config, root, workers):
    require(workers > 0, "Positive worker count required")
    cfg = configuration(protocol,game,config)
    root.mkdir(parents=True,exist_ok=True)
    with (root.parent/f".{root.name}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            pipeline(stage,cfg,root,workers)
        except (Exception, KeyboardInterrupt) as exc:
            if (root/"metadata.json").exists() and read(root/"metadata.json")["identity"]["config"] == cfg:
                save_json(root/f"interruption-{stage}.json",dict(reason=repr(exc),revision=revision()))
            raise
