"""Recover training-only best responses and payoff GP champions, without test inputs."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from evaluation.exp2_exact_br import distribution, inputs, optimal_policies, spiel_values
from evaluation.exp2_winrate import final_champion
from experiments.exp1 import generate_instance, save_json, validate_probabilities
from experiments.exp1_artifacts import checked_sources, fingerprint, seed_list
from experiments.exp2 import REDUCED, archive, digest, load_matrix, load_pool, read
from games.leduc import leduc
from gp import matrix as matrix_gp
from gp.policy import probabilities

OBJECTIVES = {"matrix": "expected_payoff", "leduc": "expected_chips"}


@contextmanager
def fresh(output, sources):
    if any(output.resolve().is_relative_to(path.resolve()) for path in sources) or (
            output.exists() and any(output.iterdir())):
        raise ValueError("Use a fresh output directory outside the input directories")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        yield Path(tmp)
        Path(tmp).rename(output)


def array_hash(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def check(a, b):
    if not np.allclose(a, b, atol=1e-9, rtol=0):
        raise ValueError("Historical training payoff or policy mismatch")


def save_instance(folder, name, records, policies, training, **arrays):
    data = folder/f"{name}.npz"
    archive(data, policies=np.stack(policies), **arrays)
    for row, policy in zip(records, policies, strict=True):
        row["policy_hash"] = array_hash(policy)
    path = folder/f"{name}.json"
    save_json(path, dict(records=records, training=training))
    return dict(name=name, data=digest(data), manifest=digest(path), count=len(records))


def matrix_instances(base, additional, folder):
    roots = [base]+([additional] if additional else [])
    cfg, sources, index, _ = checked_sources(roots)
    instances = []
    n = cfg["population_size"]
    for family in cfg["families"]:
        for m in cfg["action_counts"]:
            for seed in cfg["instance_seeds"]:
                name = f"{family}-m{m}-n{n}-seed{seed}"
                source = base/f"raw/instances/{name}.npz"
                data = generate_instance(family, m, seed, cfg)
                for root in roots:
                    with np.load(root/f"raw/instances/{name}.npz") as inputs:
                        if any(not np.array_equal(inputs[key], data[key]) for key in ("B", "P", "C", "A", "target_weights")):
                            raise ValueError(f"Matrix training instance mismatch: {name}")
                pool_hash = digest(source)
                records, actions = [], []
                selected = index.pop(name)
                for method, k in [("All", None)]+[(method, k) for k in cfg["k_values"] for method in REDUCED]:
                    seeds = seed_list(cfg, family, m, seed, k) if method == "Random" else [None]
                    for rnd in seeds:
                        key = method, k, rnd
                        if key not in selected:
                            raise ValueError(f"Missing saved payoff selection {name} {key}")
                        d, selection_hash = selected[key]
                        p = np.asarray(d["weights"])
                        validate_probabilities(p, cfg["payoff_tolerance"])
                        if (p.shape != (n,) or len(d["selected_ids"]) != (k or n)
                                or not set(np.flatnonzero(p)) <= set(d["selected_ids"])
                                or (method == "All" and not np.array_equal(p, data["target_weights"]))):
                            raise ValueError(f"Invalid saved selection {name} {key}")
                        check(np.einsum("ij,j->i", data["A"], p), d["training_scores"])
                        scores = np.einsum("ij,j->i", data["C"], p)
                        action = d["ordinary_action"]
                        if action != int(np.flatnonzero(scores.max()-scores <= cfg["payoff_tolerance"])[0]):
                            raise ValueError("Expected a payoff-trained BR")
                        actions.append(np.int64(action))
                        records.append(dict(method=method, K=k or n, selection_seed=rnd, optimizer="exact_br",
                                            selected_ids=d["selected_ids"], weights=d["weights"],
                                            selection_hash=selection_hash, train_payoff=float(scores[action])))
                # Each row gets the same objective for BR and GP, including All.
                weights = np.array([row["weights"] for row in records])
                values = np.einsum("rn,an->ra", weights, data["C"])
                check(values[np.arange(len(actions)), actions], [r["train_payoff"] for r in records])
                trees = matrix_gp.evolve(values, seed)
                mixed = matrix_gp.policies(trees)
                policies = list(np.eye(m)[actions])
                for row, policy, scores in zip(records.copy(), mixed, values, strict=True):
                    payoff = float(policy @ scores)
                    if payoff > scores.max()+1e-9:
                        raise ValueError("Matrix GP exceeds the exact optimum")
                    records.append(dict(row, optimizer="gp_soft", gp_seed=seed, train_payoff=payoff))
                    policies.append(policy)
                training = dict(pool_hash=pool_hash, family=family, m=m, instance_seed=seed,
                                opponents=[array_hash(col) for col in data["P"].T])
                instances.append(save_instance(folder, name, records, policies, training, B=data["B"], gp_trees=trees))
    return dict(cfg, matrix_gp=matrix_gp.CONFIG), sources, instances


def leduc_instances(base, additional, folder):
    cfg, groups = inputs(base, additional)
    game = leduc()
    instances = []
    for pool in range(cfg["pools"]):
        name = f"pool-{pool}"
        tables, info = load_pool(base/name)
        _, matrix = load_matrix(base/name, info["pool_hash"])
        reaches, coeff = game.coefficients(tables)
        records, policies = [], []
        for (root, i, method, k, rnd), runs in groups.items():
            if i != pool:
                continue
            file = root/name/f"selection-{method}-k{k}-s{rnd}.json"
            selected = read(file)
            p = distribution(selected, (pool, method, k, rnd), matrix["matrix_hash"])
            common = dict(method=method, K=k, selection_seed=rnd, selected_ids=selected["selected_ids"],
                          weights=p.tolist(), selection_hash=digest(file), fingerprint=runs[0]["fingerprint"])
            # No secondary target criterion, including in tie decisions.
            train = np.einsum("ij,j->i", coeff, p)
            br = optimal_policies(game, train, train)[0]
            mixture = np.einsum("ij,i->j", reaches, p)
            seats = game.outcomes(game.realization(br), mixture[None, :])[0, :, 3]
            check(seats, spiel_values(game, mixture))
            check(seats.mean(), game.realization(br) @ train)
            records.append(dict(common, optimizer="exact_br", train_payoff=float(seats.mean())))
            policies.append(br)
            for run in runs:
                if run["selection_hash"] != common["selection_hash"]:
                    raise ValueError("Selection changed during freeze")
                directory = root/name/"runs"/f"{method}-k{k}-s{run['seed']}"
                champion, champion_hash = final_champion(directory, run, cfg["generations"])
                # Soft execution is the policy optimized by the original GP.
                policy = probabilities(champion, game)
                value = float(game.realization(policy) @ train)
                check(value, run["train_fitness"])
                if value > seats.mean()+1e-9:
                    raise ValueError("GP exceeds the exact training optimum")
                records.append(dict(common, optimizer="gp_soft", seed=run["seed"], gp_seed=run["gp_seed"],
                                    champion_hash=champion_hash, train_payoff=value))
                policies.append(policy)
        training = dict(pool=pool, pool_hash=info["pool_hash"], matrix_hash=matrix["matrix_hash"],
                        opponents=[array_hash(t) for t in tables],
                        seeds=[r["seed"] for r in info["entries"] if r["seed"] is not None])
        instances.append(save_instance(folder, name, records, policies, training, keys=game.keys))
    sources = [dict(metadata=digest(root/"metadata.json"), runs=digest(root/"runs.csv"))
               for root in (base, additional) if root]
    return cfg, sources, instances


def freeze(game, base, additional, output):
    with fresh(output, [x for x in (base, additional) if x]) as folder:
        builder = {"matrix": matrix_instances, "leduc": leduc_instances}[game]
        cfg, sources, instances = builder(base, additional, folder)
        manifest = dict(game=game, training_objective=OBJECTIVES[game], config=cfg, sources=sources,
                        instances=instances, code=digest(Path(__file__)))
        save_json(folder/"metadata.json", dict(manifest, fingerprint=fingerprint(manifest)))
    print(f"Frozen {sum(i['count'] for i in instances)} policies across {len(instances)} instances")
