"""Run only disjoint reduced budgets in a separately fingerprinted Exp2 directory."""
import argparse
import csv
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
from time import perf_counter

from experiments.exp2 import (MATRIX_METHODS, REDUCED, digest, load_matrix, load_pool,
                              metadata, parallel, read, reduce_opponents, save_csv,
                              save_json, train, validate)
from gp.evolution import initialize

# Reviewed transition from the original evaluator to its terminal-outcome extension.
OUTCOME_CHANGE = {
    "main.py": ("6553746f97a119904874d03f1c1c9ef3005e82d11508a22d6ef6157fa68345ab",
                "0b7bb04134231c044055bc6a124a488f07becbd748055cbe70e5e26eac88de12"),
    "games/leduc.py": ("98e54105788f3395592cc53e493d9f18f9621ed4b446d8eeba060e4c0369dc3f",
                       "d2ff2af27cf0751d5946584114e38ead2fa0a8ef3fb96b7cc07d233b42f2b804"),
}


def validate_source(original, current):
    for key in ("python", "versions", "platform", "cpu_count"):
        if original[key] != current[key]:
            raise ValueError(f"Training environment mismatch: {key}")
    old, new = original["source_hashes"], current["source_hashes"]
    if old.keys() != new.keys():
        raise ValueError("Training source manifest mismatch")
    for key in old:
        if old[key] != new[key] and (old[key], new[key]) != OUTCOME_CHANGE.get(key):
            raise ValueError(f"Unapproved training source change: {key}")


def checked_rows(root, cfg, include_all):
    expected = {(i, method, k, seed) for i in range(cfg["pools"]) for seed in cfg["seeds"]
                for k in cfg["k_values"] for method in REDUCED}
    if include_all:
        expected.update((i, "All", 40, s) for i in range(cfg["pools"]) for s in cfg["seeds"])
    fingerprint = digest(root/"metadata.json")
    manifest = read(root/"pools.json")
    hashes = {}
    for i in range(cfg["pools"]):
        folder = root/f"pool-{i}"
        _, pool = load_pool(folder)
        _, matrix = load_matrix(folder, pool["pool_hash"])
        if (pool["pool"] != i or manifest[i]["pool"] != pool["pool_hash"]
                or manifest[i]["metadata"] != digest(folder/"pool.json")):
            raise ValueError("Pool manifest mismatch")
        hashes[i] = pool["pool_hash"], matrix["matrix_hash"]
    with (root/"runs.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    rows = []
    for record in records:
        i, method, k, seed = int(record["pool"]), record["method"], int(record["K"]), int(record["seed"])
        key = i, method, k, seed
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate run {key}")
        expected.remove(key)
        folder = root/f"pool-{i}"
        rnd = seed if method == "Random" else None
        selected = folder/f"selection-{method}-k{k}-s{rnd}.json"
        run = folder/"runs"/f"{method}-k{k}-s{seed}"
        row = read(run/"result.json")
        if (row["fingerprint"] != fingerprint or row["pool_hash"] != hashes[i][0]
                or row["selection_hash"] != digest(selected) or read(selected)["matrix_hash"] != hashes[i][1]
                or row["gp_seed"] != i*2**32+seed
                or any(str(v) != record[name] for name, v in row.items() if v is not None)):
            raise ValueError(f"Run identity mismatch {key}")
        if row["status"] == "ok" and (row["generation"] != cfg["generations"] or not (run/"champions.json").is_file()):
            raise ValueError(f"Incomplete run {key}")
        rows.append(row)
    if expected:
        raise ValueError(f"Missing {len(expected)} runs")
    return rows


def prepare_extension(base, output, cfg):
    original = read(base/"metadata.json")
    validate(cfg)
    old = original["config"]
    current = metadata(cfg)
    validate_source(original, current)
    if sha256(json.dumps(old, sort_keys=True).encode()).hexdigest() != original["config_hash"]:
        raise ValueError("Original configuration hash mismatch")
    if dict(cfg, k_values=old["k_values"]) != old or set(cfg["k_values"]) & {*old["k_values"], 40}:
        raise ValueError("Only disjoint reduced K values may change")
    rows = checked_rows(base, old, True)
    initial = {}
    for row in rows:
        s = row["gp_seed"]
        if s not in initial:
            initial[s] = sha256(repr(initialize(s, cfg)).encode()).hexdigest()
        if row["status"] != "ok" or initial[s] != row["initial_hash"]:
            raise ValueError("Original run unavailable or GP initialization mismatch")
    files = ["pools.json"] + [f"pool-{i}/{name}" for i in range(cfg["pools"])
                              for name in ("matrix.npz", "matrix.json", "pool.npz", "pool.json")]
    current.update(extension_source=digest(Path(__file__)), base_fingerprint=digest(base/"metadata.json"),
                   base_runs=digest(base/"runs.csv"), reused_hashes={f: digest(base/f) for f in files},
                   methods=list(REDUCED))
    meta = output/"metadata.json"
    if meta.exists():
        if read(meta) != current:
            raise ValueError("Extension configuration, source, environment or provenance mismatch")
    elif any(output.glob("pool-*")):
        raise ValueError("Missing extension metadata")
    else:
        save_json(meta, current)
    for name, expected in current["reused_hashes"].items():
        dest = output/name
        if not dest.exists():
            dest.parent.mkdir(exist_ok=True)
            tmp = dest.with_suffix(".tmp")
            copyfile(base/name, tmp)
            tmp.replace(dest)
        if digest(dest) != expected:
            raise ValueError(f"Reused artifact mismatch {name}")
    return initial


def jobs_for(output, cfg):
    fingerprint = digest(output/"metadata.json")
    jobs = []
    for i in range(cfg["pools"]):
        folder = output/f"pool-{i}"
        pool = read(folder/"pool.json")
        a, info = load_matrix(folder, pool["pool_hash"])
        for k in cfg["k_values"]:
            for method in REDUCED:
                for seed in cfg["seeds"]:
                    rnd = seed if method == "Random" else None
                    path = folder/f"selection-{method}-k{k}-s{rnd}.json"
                    if not path.exists():
                        result = reduce_opponents(a, method, k, i, rnd, cfg)
                        result.update(matrix_hash=info["matrix_hash"], uses=1 if rnd is not None else len(cfg["seeds"]))
                        save_json(path, result)
                    selection = read(path)
                    if (selection["matrix_hash"], selection["method"], selection["pool"], selection["K"],
                            selection["selection_seed"]) != (info["matrix_hash"], method, i, k, rnd):
                        raise ValueError(f"Selection mismatch {path}")
                    needs = method in MATRIX_METHODS
                    identity = dict(pool=i, method=method, K=k, seed=seed, gp_seed=i*2**32+seed,
                                    fingerprint=fingerprint, pool_hash=pool["pool_hash"], selection_hash=digest(path),
                                    matrix_seconds=info["matrix_seconds"] if needs else 0.,
                                    matrix_payoff_evals=info["matrix_payoff_evals"] if needs else 0)
                    jobs.append((folder, selection, identity, cfg, info["optimum"]))
            print(f"Selections ready for pool {i}, K={k}", flush=True)
    return jobs


def extend(base, output, cfg, workers):
    if workers < 1 or base.resolve() == output.resolve():
        raise ValueError("Use a positive worker count and a separate output directory")
    output.mkdir(parents=True, exist_ok=True)
    with (output/".exp2-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        started = perf_counter()
        initial = prepare_extension(base, output, cfg)
        jobs = jobs_for(output, cfg)
        print(f"Checking or training {len(jobs)} additional runs", flush=True)
        rows = parallel(train, jobs, workers)
        for row in rows:
            if row["status"] == "ok" and row["initial_hash"] != initial[row["gp_seed"]]:
                raise ValueError("Initial population mismatch")
        save_csv(output/"runs.csv", rows)
        print("Successful", sum(r["status"] == "ok" for r in rows), "of", len(jobs),
              "elapsed", perf_counter()-started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    extend(args.base, args.output, read(args.config), args.workers)
