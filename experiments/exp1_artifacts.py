"""Validate archived Exp1 designs and selections without running any solver."""
from collections import defaultdict
from hashlib import sha256
import json

import numpy as np

from experiments.exp2 import digest, read


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def checked_sources(roots):
    sources, configs, indexed, failures = [], [], defaultdict(dict), []
    for root in roots:
        meta = read(root/"metadata.json")
        cfg = meta["config"]
        design = {k: v for k, v in cfg.items() if k != "methods"}
        if fingerprint(cfg) != meta["config_hash"] or (configs and design != configs[0]):
            raise ValueError("Incompatible Exp1 configuration")
        configs.append(design)
        path = root/"raw/distributions.jsonl"
        sources.append(dict(path=str(root), metadata=digest(root/"metadata.json"), distributions=digest(path)))
        seen = set()
        with path.open() as stream:
            for line in stream:
                d = json.loads(line)
                name, method, k, seed = (d[key] for key in ("instance_id", "method", "K", "selection_seed"))
                suffix = "All" if method == "All" else f"k{k}-{method}"
                if seed is not None:
                    suffix += f"-{seed}"
                checkpoint = root/f"raw/checkpoints/{name}-{suffix}.json"
                if checkpoint in seen:
                    raise ValueError(f"Duplicate selection {checkpoint}")
                seen.add(checkpoint)
                saved = read(checkpoint)
                if (fingerprint(d) != fingerprint(saved["distribution"]) or d["config_hash"] != meta["config_hash"]
                        or any(saved["row"][key] != d[key] for key in
                               ("instance_id", "family", "m", "N", "instance_seed", "method", "K",
                                "selection_seed", "config_hash"))):
                    raise ValueError(f"Selection checkpoint mismatch {checkpoint}")
                if saved["row"]["solver_status"] != "ok":
                    failures.append(dict(instance_id=name, method=method, K=k, status=saved["row"]["solver_status"]))
                    continue
                key = method, k, seed
                if key in indexed[name]:
                    previous = indexed[name][key][0]
                    if not np.allclose(previous["weights"], d["weights"], rtol=0, atol=1e-9):
                        raise ValueError("Conflicting selections across sources")
                    continue
                indexed[name][key] = (d, digest(checkpoint))
        if seen != set((root/"raw/checkpoints").glob("*.json")):
            raise ValueError("Index and saved selection files disagree")
    return configs[0], sources, indexed, failures


def seed_list(cfg, family, m, seed, k):
    stream = np.random.SeedSequence([cfg["selection_seed"], cfg["families"].index(family), m, seed, k])
    return [int(child.generate_state(1, dtype=np.uint64)[0]) for child in stream.spawn(cfg["random_replicates"])]
