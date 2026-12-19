"""Stage-isolated, resumable Exact BR experiments for crossed Leduc panels."""
import csv
import fcntl
import gzip
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np

from evaluation.exp2_exact_br import distribution, optimal_policies, spiel_values
from evaluation.leduc_ood import reference, seat_payoffs
from evaluation.payoff_holdout import leduc_specs, read_snapshot
from experiments import exp2
from experiments.exp1 import save_csv, save_json
from experiments.exp1_artifacts import fingerprint
from experiments.exp2 import archive, digest, parallel, read
from experiments.payoff_freeze import array_hash, check
from games.leduc import leduc
from population.leduc import specifications, generate
from population.leduc_ood import FAMILIES, cfr, generate_one, load_panel, require, revision


def verify(path):
    info = read(path/"done.json")
    for file, stamp in info["files"].items():
        require(digest(path/file) == stamp, f"Changed checkpoint {path/file}")
    return info


def commit(path, build):
    if path.exists():
        verify(path)
        print("Verified", path, flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        folder = Path(tmp)
        build(folder)
        save_json(folder/"done.json", dict(files={p.name:digest(p) for p in folder.iterdir()}))
        folder.rename(path)
    print("Completed", path, flush=True)


def design(cfg):
    history, panel = cfg["historical"], cfg["panel"]
    require(cfg["optimizer"] == "exact_br" and cfg["objective"] == "expected_chips", "Expected chip BR")
    require(cfg["pools"] >= 2 and 0 <= history["pools"] <= cfg["pools"], "Invalid pool count")
    for key in ("seeds", "ood_seeds", "k_values"):
        values = cfg[key]
        require(len(set(values)) == len(values) > 0 and min(values) >= 0, f"Invalid {key}")
    require(len(cfg["ood_seeds"]) >= 2 and 0 < min(cfg["k_values"]) <= max(cfg["k_values"]) < cfg["training_size"],
            "Invalid crossed design")
    stats = cfg["stats"]
    require(0 < stats["alpha"] < 1 and stats["bootstrap"] >= 2 and stats["permutations"] >= 1
            and 0 <= stats["exact_limit"] <= 22 and stats["tie"] >= 0, "Invalid analysis settings")
    seeds = []
    for i in range(cfg["pools"]):
        train = list(specifications(i, cfg))
        holdout = leduc_specs(cfg, i, cfg["id_seed"])
        require(len(train) == cfg["training_size"] and len(holdout) == cfg["id_size"],
                "Sizes must match the original Leduc generators")
        seeds.extend(s["seed"] for s in train+holdout if s["seed"] is not None)
    require(set(panel["families"]) == set(FAMILIES) and all(
        panel["families"][f]["count"]*len(FAMILIES) == cfg["ood_size"] for f in FAMILIES),
        "Expected balanced OOD families")
    for f in FAMILIES[:2]:
        stages = [v for i in range(len(cfg["ood_seeds"])) for v in checkpoints(cfg, i, f)]
        require(len(set(stages)) == len(stages) and min(stages) >= 2, "Overlapping CFR checkpoints")
    for seed in cfg["ood_seeds"]:
        seeds.extend(task[2] for task in jobs(panel, seed))
    require(len(set(seeds)) == len(seeds), "Overlapping random streams")
    if history["ood"]:
        old_panel = read(Path(history["ood"])/"ood_population.json")
        require(old_panel["config"] == panel and old_panel["seed"] == cfg["ood_seeds"][0]
                and old_panel["replicate"] == 0, "Incompatible initial OOD panel")
    if history["pools"]:
        old = read(Path(history["frozen"])/"metadata.json")["config"]
        for key in ("pool_seed","iterations","epsilon","selection_seed","solver_time_limit_seconds"):
            require(old[key] == cfg[key], f"Historical configuration mismatch {key}")
        require(set(cfg["seeds"]) <= set(old["seeds"]) and set(cfg["k_values"]) <= set(old["k_values"]),
                "Missing historical selection configuration")


def tasks(cfg):
    yield "All", cfg["training_size"], None
    for k in cfg["k_values"]:
        for method in exp2.REDUCED:
            for seed in (cfg["seeds"] if method == "Random" else [None]):
                yield method, k, seed


def pool_job(job):
    root, cfg, i = job
    name = f"pool-{i}"
    hist = cfg["historical"]

    def build(folder):
        if i < hist["pools"]:
            source = Path(hist["base"])/name
            for file in ("pool.json","pool.npz","matrix.json","matrix.npz"):
                copyfile(source/file, folder/file)
            frozen = read(Path(hist["frozen"])/f"{name}.json")["training"]
            tables, info = exp2.load_pool(folder)
            _, matrix = exp2.load_matrix(folder, info["pool_hash"])
            require(info["pool_hash"] == frozen["pool_hash"] and matrix["matrix_hash"] == frozen["matrix_hash"]
                    and list(map(array_hash,tables)) == frozen["opponents"], "Incompatible historical pool")
        else:
            exp2.create_pool(folder, i, cfg, 1)
            tables, info = exp2.load_pool(folder)
            reaches, coeff = leduc().coefficients(tables)
            a = np.einsum("ij,jk->ik", reaches, coeff)
            archive(folder/"matrix.npz", A=a)
            save_json(folder/"matrix.json", dict(matrix_hash=digest(folder/"matrix.npz"),pool_hash=info["pool_hash"]))
        for entry, spec in zip(info["entries"], specifications(i,cfg), strict=True):
            require(all(entry[k] == v for k,v in spec.items()), "Wrong training specification")
        a, _ = exp2.load_matrix(folder, info["pool_hash"])
        reaches, coeff = leduc().coefficients(tables)
        check(a, np.einsum("ij,jk->ik", reaches, coeff))
        check(a, -a.T)
        save_json(folder/"hashes.json", list(map(array_hash,tables)))
    commit(root/"training"/name, build)


def freeze_job(job):
    root, cfg, i = job
    name = f"pool-{i}"
    folder = root/"training"/name
    target = root/"frozen"/name
    hist = cfg["historical"]
    if target.exists():
        verify(target)
        print("Verified", target, flush=True)
        return
    game = leduc()
    tables, info = exp2.load_pool(folder)
    a, matrix = exp2.load_matrix(folder, info["pool_hash"])
    reaches, coeff = game.coefficients(tables)
    prior = {}
    if i < hist["pools"]:
        old = Path(hist["frozen"])
        with np.load(old/f"{name}.npz") as data:
            require(data["keys"].tolist() == game.keys, "Historical key mismatch")
            for r, t in zip(read(old/f"{name}.json")["records"], data["policies"], strict=True):
                if r["optimizer"] == "exact_br":
                    prior[r["method"],r["K"],r["selection_seed"]] = (r,t)

    def build(out):
        records, policies = [], []
        for method,k,seed in tasks(cfg):
            file = f"selection-{method}-k{k}-s{seed}.json"
            cache = root/"selections"/name/file
            cache.parent.mkdir(parents=True, exist_ok=True)
            if prior:
                source = next(Path(hist[key])/name/file for key in ("base","additional")
                              if (Path(hist[key])/name/file).exists())
                saved, old_policy = prior[method,k,seed]
                require(digest(source) == saved["selection_hash"], "Changed source selection")
                selection = read(source)
                require(selection["weights"] == saved["weights"] and selection["selected_ids"] == saved["selected_ids"],
                        "Historical selection mismatch")
            elif cache.exists():
                cached = read(cache)
                selection = cached["selection"]
                require(cached["checksum"] == fingerprint(selection), "Damaged partial selection")
            else:
                selection = exp2.reduce_opponents(a,method,k,i,seed,cfg)
                selection.update(matrix_hash=matrix["matrix_hash"])
            require(selection["status"] == "ok", f"{name}/{file} failed: {selection.get('failure')}")
            p = distribution(selection,(i,method,k,seed),matrix["matrix_hash"])
            if not cache.exists():
                save_json(cache,dict(selection=selection,checksum=fingerprint(selection)))
            saved_selection = read(cache)
            require(saved_selection["checksum"] == fingerprint(selection) == fingerprint(saved_selection["selection"]),
                    "Changed selection cache")
            train = np.einsum("ij,j->i", coeff,p)
            policy = optimal_policies(game,train,train)[0]
            mixture = np.einsum("ij,i->j", reaches,p)
            reach = game.realization(policy)
            seats = game.outcomes(reach,mixture[None,:])[0,:,3]
            check(seats,spiel_values(game,mixture))
            check(seats.mean(),np.einsum("i,i->",reach,train))
            if prior:
                require(np.array_equal(policy,old_policy) and array_hash(policy) == saved["policy_hash"],
                        "Historical BR not reproduced")
                check(seats.mean(),saved["train_payoff"])
            records.append(dict(pool=i,method=method,K=k,selection_seed=seed,optimizer="exact_br",
                                policy_hash=array_hash(policy),selection_hash=digest(cache),selection_file=file,
                                train_payoff=float(seats.mean()),selected_ids=selection["selected_ids"],
                                weights=selection["weights"]))
            policies.append(policy)
            if len(policies) % 20 == 0:
                print(name, len(policies), "BRs verified", flush=True)
        archive(out/"policies.npz", keys=game.keys, policies=policies)
        save_json(out/"records.json", records)
    commit(target,build)


def id_job(job):
    root,cfg,i = job
    hist = cfg["historical"]
    name = f"pool-{i}"

    def build(out):
        specs = leduc_specs(cfg,i,cfg["id_seed"])
        if i < hist["pools"]:
            old = Path(hist["id"])
            meta = read(old/"metadata.json")
            entry = meta["pools"][i]
            require(meta["training_fingerprint"] == read(Path(hist["frozen"])/"metadata.json")["fingerprint"]
                    and meta["seed"] == cfg["id_seed"] and entry["specifications"] == specs
                    and entry["pool_hash"] == read(root/"training"/name/"pool.json")["pool_hash"],
                    "Wrong ID archive")
            with np.load(old/f"{name}.npz") as data:
                tables = data["opponents"]
                require(array_hash(tables) == entry["holdout_hash"], "Changed ID policies")
                check(data["weights"],np.full(len(specs),1/len(specs)))
        else:
            tables = np.stack([generate(s)[0] for s in specs])
        require(len(tables) == len(specs), "Wrong ID size")
        for t in tables:
            leduc().validate(t)
        archive(out/"tables.npz",tables=tables)
        save_json(out/"entries.json",[dict(s,policy_hash=array_hash(t)) for s,t in zip(specs,tables)])
    commit(root/"id"/name,build)


def checkpoints(cfg,i,family):
    panel = cfg["panel"]
    settings = panel["families"][family]
    require(len(settings["iterations"]) == settings["count"], "Wrong CFR schedule")
    return [v+i*panel["cfr_replicate_stride"] for v in settings["iterations"]]


def jobs(panel,seed):
    for j,f in enumerate(FAMILIES[2:],2):
        s = panel["families"][f]
        for i in range(s["count"]):
            yield f,i,int(np.random.SeedSequence([seed,j,i]).generate_state(1)[0]),s


def piece_job(job):
    path,task = job
    def build(folder):
        if task[0] in FAMILIES[:2]:
            items = cfr(leduc(),*task)
        else:
            items = [generate_one(task)]
        archive(folder/"data.npz",tables=[x[0] for x in items])
        save_json(folder/"entries.json",[x[1] for x in items])
    commit(path,build)


def panels(root,cfg,workers):
    panel = cfg["panel"]
    hist = cfg["historical"]
    pending, pieces = [], {}
    # Keep the imported pilot bound to its original source fingerprint. The
    # expanded training archive is separately checked for policy overlap.
    for i,seed in enumerate(cfg["ood_seeds"]):
        if (root/"ood"/str(i)).exists() or (i == 0 and hist["ood"]):
            continue
        work = [(f,checkpoints(cfg,i,f)) for f in FAMILIES[:2]] + list(jobs(panel,seed))
        pieces[i] = []
        for j,task in enumerate(work):
            path = root/"parts"/str(i)/str(j)
            pieces[i].append(path)
            if path.exists():
                verify(path)
            else:
                pending.append((path,task))
    print(len(pending), "OOD generation jobs pending", flush=True)
    parallel(piece_job,pending,workers)
    for i,seed in enumerate(cfg["ood_seeds"]):
        def build(out):
            if i == 0 and hist["ood"]:
                old = Path(hist["ood"])
                stamp = read(Path(hist["frozen"])/"metadata.json")["fingerprint"]
                meta,tables = load_panel(old,[],stamp)
                require(meta["config"] == panel and meta["seed"] == seed and meta["replicate"] == 0
                        and all(digest(Path("population")/p) == h for p,h in meta["code"].items()),
                        "Incompatible OOD archive")
                entries = meta["entries"]
                require([e["seed"] for e in entries if "seed" in e] ==
                        [t[2] for t in jobs(panel,seed)], "Unexpected archived OOD seeds")
                copyfile(old/"ood_population.json",out/"original.json")
            else:
                entries, arrays = [], []
                for path in pieces[i]:
                    entries.extend(read(path/"entries.json"))
                    with np.load(path/"data.npz") as part:
                        arrays.extend(part["tables"])
                tables = np.stack(arrays)
                entries = [dict(e,id=j,policy_hash=array_hash(t)) for j,(e,t) in enumerate(zip(entries,tables,strict=True))]
            require([e["family"] for e in entries] == [f for f in FAMILIES for _ in range(panel["families"][f]["count"])],
                    "Incomplete panel")
            archive(out/"tables.npz",tables=tables,keys=leduc().keys)
            save_json(out/"entries.json",entries)
            save_json(out/"population.json",dict(seed=seed,replicate=i,population_hash=fingerprint(entries)))
        commit(root/"ood"/str(i),build)


def validate_panels(root,cfg):
    from scipy.spatial import cKDTree

    tables, labels = [], []
    for i in range(cfg["pools"]):
        train,_ = exp2.load_pool(root/"training"/f"pool-{i}")
        tables.extend(train)
        labels.extend(("train",i,j) for j in range(len(train)))
    for i in range(len(cfg["ood_seeds"])):
        path = root/"ood"/str(i)
        verify(path)
        entries = read(path/"entries.json")
        with np.load(path/"tables.npz") as data:
            require(data["keys"].tolist() == leduc().keys,"OOD information sets")
            for j,(t,e) in enumerate(zip(data["tables"],entries,strict=True)):
                leduc().validate(t)
                require(array_hash(t) == e["policy_hash"],"Changed OOD policy")
                tables.append(t)
                labels.append(("ood",i,j))
    # A close pair must also be close in every projected coordinate.
    tol = cfg["panel"]["policy_tolerance"]
    projection = np.array([t[::29].ravel() for t in tables])
    duplicates = []
    for i,j in sorted(cKDTree(projection).query_pairs(tol,p=np.inf)):
        if labels[j][0] == "ood" and np.max(abs(tables[i]-tables[j])) <= tol:
            duplicates.append([labels[i],labels[j]])
    save_json(root/"duplicates.json",duplicates)
    require(not duplicates, f"OOD overlap, see {root/'duplicates.json'}: {duplicates[:3]}")


def score_job(job):
    root,cfg,i,kind,j = job
    name = f"pool-{i}"
    path = root/"frozen"/name
    panel = root/kind/(name if kind == "id" else str(j))

    def build(out):
        game = leduc()
        with np.load(path/"policies.npz") as data:
            require(data["keys"].tolist() == game.keys,"Policy information sets")
            policies = data["policies"]
        records = read(path/"records.json")
        with np.load(panel/"tables.npz") as data:
            opponents = data["tables"]
        entries = read(panel/"entries.json")
        require(len(opponents) == len(entries) == cfg[kind+"_size"],"Incorrect population size")
        reaches = np.stack([game.realization(t) for t in policies])
        _, coeff = game.coefficients(opponents)
        seats = seat_payoffs(game,reaches,coeff)
        values = seats.mean(axis=2)
        check(values,np.einsum("ij,jk->ik",reaches,coeff))
        families = [e["family"] if kind == "ood" else e["kind"] for e in entries]
        for f in dict.fromkeys(families):
            pos = families.index(f)
            check(seats[0,pos],reference(game,policies[0],opponents[pos]))
        panel_hash = fingerprint(entries)
        rows = []
        with gzip.open(out/"encounters.csv.gz","wt",newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["domain","pool","population","opponent","family","method","K","selection_seed",
                             "policy_hash","seat0","seat1","payoff","weight"])
            for n,(r,t) in enumerate(zip(records,policies,strict=True)):
                require(r["policy_hash"] == array_hash(t),"Wrong frozen policy")
                for b,pair in enumerate(seats[n]):
                    writer.writerow([kind,i,j,b,families[b],r["method"],r["K"],r["selection_seed"],
                                     r["policy_hash"],*pair,values[n,b],1/len(entries)])
                row = {k:v for k,v in r.items() if k not in ("weights","selected_ids","selection_file")}
                row.update(population=j,population_hash=panel_hash,payoff=values[n].mean())
                if kind == "ood":
                    row.update({f:values[n,np.array(families)==f].mean() for f in FAMILIES})
                    check(np.mean([row[f] for f in FAMILIES]),row["payoff"])
                rows.append(row)
        save_csv(out/"scores.csv",rows)
    commit(root/"scores"/kind/name/str(j),build)


def stage_files(root,cfg,stage):
    files = {}
    for i in range(cfg["pools"]):
        name = f"pool-{i}"
        if stage == "pools":
            paths = [root/"training"/name]
        elif stage == "freeze":
            paths = [root/"frozen"/name]
            records = read(paths[0]/"records.json")
            require([(r["method"],r["K"],r["selection_seed"]) for r in records] == list(tasks(cfg)),
                    "Incomplete selection grid")
            for r in records:
                require(digest(root/"selections"/name/r["selection_file"]) == r["selection_hash"],
                        "Selection checkpoint changed")
        elif stage == "evaluate":
            paths = [root/"id"/name,root/"scores"/"id"/name/str(i)]
            paths.extend(root/"scores"/"ood"/name/str(j) for j in range(len(cfg["ood_seeds"])))
        else:
            paths = [root/"ood"/str(j) for j in range(len(cfg["ood_seeds"]))]
        for path in paths:
            files[str(path.relative_to(root))] = fingerprint(verify(path))
        if stage == "ood":
            break
    return files


def pipeline(stage,root,cfg,workers):
    design(cfg)
    hist = cfg["historical"]
    if hist["pools"]:
        meta,stamp,_ = read_snapshot(Path(hist["frozen"]))
        require(meta["training_objective"] == "expected_chips","Historical objective mismatch")
    else:
        stamp = None
    files = ["experiments/leduc_large.py","experiments/exp2.py","games/leduc.py","population/leduc.py",
             "population/leduc_ood.py","population/leduc_nfsp.py","selection/exp1.py","selection/static.py",
             "evaluation/exp2_exact_br.py","evaluation/leduc_ood.py","evaluation/payoff_holdout.py"]
    identity = dict(config=cfg,original_fingerprint=stamp,code={f:digest(Path(f)) for f in files},
                    versions={k:version(k) for k in ("numpy","open-spiel","torch","scipy")})
    manifest = root/"metadata.json"
    if manifest.exists():
        require(read(manifest)["identity"] == identity,"Incompatible configuration, code or artifacts. Use a new output.")
    else:
        require(stage == "pools" and not any(root.iterdir()),"Start pools in an empty directory")
        save_json(manifest,dict(identity=identity,revision=revision(),diagnostic_mean_br_chips="disabled: unsafe native call"))
    stages = ("pools","freeze","ood","evaluate","report")
    for prior in stages[:stages.index(stage)]:
        require(read(root/f"{prior}.json") == stage_files(root,cfg,prior),f"Changed {prior} artifacts")
    if stage == "report":
        from evaluation.leduc_large_report import report
        commit(root/"report",lambda out: report(root,cfg,out,workers))
        require(read(root/"report"/"audit.json")["code"] == digest(Path("evaluation/leduc_large_report.py")),
                "Report code changed since this report was produced")
        return
    seal = root/f"{stage}.json"
    if seal.exists():
        require(read(seal) == stage_files(root,cfg,stage),f"Changed {stage} artifacts")
        print(stage,"already complete and verified")
        return
    pools = [(root,cfg,i) for i in range(cfg["pools"])]
    if stage == "pools":
        parallel(pool_job,pools,workers)
    elif stage == "freeze":
        parallel(freeze_job,pools,workers)
    elif stage == "ood":
        panels(root,cfg,workers)
        validate_panels(root,cfg)
    elif stage == "evaluate":
        parallel(id_job,pools,workers)
        used = {h for _,_,i in pools for h in read(root/"training"/f"pool-{i}"/"hashes.json")}
        for _,_,i in pools:
            path = root/"id"/f"pool-{i}"
            verify(path)
            hashes = {r["policy_hash"] for r in read(path/"entries.json")}
            require(len(hashes) == cfg["id_size"] and not used.intersection(hashes),"ID overlap")
            used.update(hashes)
        cells = [(root,cfg,i,"id",i) for _,_,i in pools]
        cells.extend((root,cfg,i,"ood",j) for _,_,i in pools for j in range(len(cfg["ood_seeds"])))
        parallel(score_job,cells,workers)
    save_json(seal,stage_files(root,cfg,stage))
    print(stage,"complete",flush=True)


def run(stage,config,root,workers):
    require(workers >= 1,"Expected positive workers")
    cfg = read(config)
    cfg["panel"] = read(Path(cfg["ood_config"]))
    root.mkdir(parents=True,exist_ok=True)
    with (root.parent/f".{root.name}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        pipeline(stage,root,cfg,workers)
