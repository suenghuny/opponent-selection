"""Recover missing selections in a temporary read-only view of historical GP inputs."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from experiments.exp1 import save_json
from experiments.exp2 import REDUCED, digest, load_matrix, read, reduce_opponents, validate


def recover(root, dest, cfg, pool, method, k, rnd, archive):
    folder = root/f"pool-{pool}"
    seed = rnd if rnd is not None else cfg["seeds"][0]
    run = read(folder/"runs"/f"{method}-k{k}-s{seed}"/"result.json")
    if run["fingerprint"] != digest(root/"metadata.json") or run["status"] != "ok":
        raise ValueError("Unverified selection source")
    expected = run["selection_hash"]
    if archive:
        # Read only a named file with a matching digest. Never extract arbitrary paths.
        with ZipFile(archive) as saved:
            suffix = f"pool-{pool}/{dest.name}"
            for name in saved.namelist():
                if name == suffix or name.endswith("/"+suffix):
                    data = saved.read(name)
                    if sha256(data).hexdigest() == expected:
                        dest.write_bytes(data)
                        return
    matrix, meta = load_matrix(folder, run["pool_hash"])
    selection = reduce_opponents(matrix, method, k, pool, rnd, cfg)
    # Retain the historical elapsed time from the matching result. Some methods
    # also hashed individual solver call timings, which require a verified backup.
    selection.update(selection_seconds=run["selection_seconds"], matrix_hash=meta["matrix_hash"],
                     uses=1 if rnd is not None else len(cfg["seeds"]))
    save_json(dest, selection)
    if digest(dest) != expected:
        raise ValueError(f"Cannot verify regenerated {dest.name}. Supply --selection-archive with the original file.")


@contextmanager
def frozen_root(root, include_all, archive=None):
    if root is None:
        yield None
        return
    meta = read(root/"metadata.json")
    cfg = meta["config"]
    validate(cfg)
    if sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest() != meta["config_hash"]:
        raise ValueError("Invalid configuration hash")
    conditions = [(m, k) for k in cfg["k_values"] for m in REDUCED]
    if include_all:
        conditions.append(("All", 40))
    missing = {}
    for i in range(cfg["pools"]):
        for method, k in conditions:
            for seed in cfg["seeds"] if method == "Random" else [None]:
                path = Path(f"pool-{i}")/f"selection-{method}-k{k}-s{seed}.json"
                if not (root/path).exists():
                    missing[path] = i, method, k, seed
    if not missing:
        yield root
        return
    with TemporaryDirectory() as tmp:
        mirror = Path(tmp)
        for name in ("metadata.json", "pools.json", "runs.csv"):
            (mirror/name).symlink_to((root/name).resolve())
        for i in range(cfg["pools"]):
            folder = root/f"pool-{i}"
            (mirror/folder.name).mkdir()
            for source in folder.iterdir():
                if source.relative_to(root) not in missing:
                    (mirror/folder.name/source.name).symlink_to(source.resolve())
        for relative, identity in missing.items():
            recover(root, mirror/relative, cfg, *identity, archive)
            print(f"Verified recovered selection {relative}")
        yield mirror
