"""Run or resume Phase 0 pilots without choosing final training settings."""

from contextlib import contextmanager
from copy import deepcopy
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
from math import isfinite
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import torch

from algorithms.ppo import ActorCritic, PPOConfig, Step, update
from games.spiel import SpielGame
from policies.initial import INITIAL_IDS, InitialPolicy


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


@contextmanager
def output_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def validate(config):
    def positive_int(value):
        return type(value) is int and value > 0

    if not config["games"] or set(config["games"]) - INITIAL_IDS.keys():
        raise ValueError("Configure at least one supported game")
    for key in ("iterations", "evaluate_every", "rollout_episodes",
                "validation_episodes_per_opponent"):
        if not positive_int(config[key]):
            raise ValueError(f"{key} must be a positive integer")
    for key in ("rollout_episodes", "validation_episodes_per_opponent"):
        if config[key] % 2:
            raise ValueError(f"{key} must be even for balanced player roles")
    seeds = config["seeds"]
    if (len(seeds) != 3 or len(set(seeds)) != 3
            or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
            or type(config["validation_seed"]) is not int
            or not 0 <= config["validation_seed"] < 2**32
            or config["validation_seed"] in seeds):
        raise ValueError("Supply three distinct training seeds and a separate validation seed")
    intervals = config["snapshot_intervals"]
    if (not intervals or len(set(intervals)) != len(intervals)
            or any(not positive_int(interval) or interval >= config["iterations"]
                   for interval in intervals)):
        raise ValueError("Provide distinct positive snapshot intervals below the pilot length")
    if len(config["plateau"]) < 2:
        raise ValueError("Provide at least two plateau rules for sensitivity analysis")
    for rule in config["plateau"]:
        if (not positive_int(rule["window"]) or not positive_int(rule["patience"])
                or not isfinite(rule["min_improvement"]) or rule["min_improvement"] <= 0):
            raise ValueError("Invalid plateau rule")
    ppo = PPOConfig(**config["ppo"])
    if (len(ppo.widths) != 2
            or not all(map(positive_int, (*ppo.widths, ppo.optimizer_epochs, ppo.minibatch_size)))
            or not all(isfinite(value) and value > 0 for value in
                       (ppo.learning_rate, ppo.clip_ratio, ppo.max_grad_norm))
            or not all(isfinite(value) and value >= 0 for value in (ppo.entropy_coef, ppo.value_coef))
            or not (0 <= ppo.gamma <= 1 and 0 <= ppo.gae_lambda <= 1)):
        raise ValueError("Invalid PPO hyperparameters")
    return ppo


def summarize(records):
    raw = np.asarray([record["raw"] for record in records])
    normalized = np.asarray([record["normalized"] for record in records])
    return dict(episodes=len(records), mean_raw=float(raw.mean()),
                mean_payoff=float(normalized.mean()), win=float((raw > 0).mean()),
                draw=float((raw == 0).mean()), loss=float((raw < 0).mean()),
                interactions=sum(record["interactions"] for record in records),
                decision_steps=sum(record["decision_steps"] for record in records),
                learner_decisions=sum(record["learner_decisions"] for record in records))


def play_batch(game, learner, opponent, count, seed, *, collect=False):
    records, trajectories = [], []
    for index, scenario in enumerate(seed.spawn(count)):
        role = index % 2
        rngs = tuple(np.random.default_rng(child) for child in scenario.spawn(3))
        trajectory = []

        def record_action(decision, rng):
            action, log_prob, value = learner.sample(decision, rng)
            trajectory.append(Step(decision, action, log_prob, value))
            return action

        actors = [opponent, opponent]
        actors[role] = record_action if collect else learner.act
        episode = game.play(tuple(actors), rngs[0], rngs[1:])
        payoff = episode.normalized[role]
        records.append(dict(role=role, scenario=index, raw=episode.raw[role], normalized=payoff,
                            interactions=episode.transitions, decision_steps=sum(episode.decision_steps),
                            learner_decisions=episode.decision_steps[role]))
        if collect:
            trajectories.append((trajectory, payoff))
    return records, trajectories


def evaluate(game, learner, opponents, config):
    batches = {}
    for index, (policy_id, opponent) in enumerate(opponents.items()):
        seed = np.random.SeedSequence([config["validation_seed"], index, 1])
        records, _ = play_batch(game, learner, opponent,
                                config["validation_episodes_per_opponent"], seed)
        batches[policy_id] = dict(metrics=summarize(records), episodes=records)
    return dict(metrics=summarize([row for batch in batches.values() for row in batch["episodes"]]),
                opponents=batches)


def train_run(game, fixed, interval, seed, config, ppo, run_dir, identity):
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    learner = ActorCritic(game.feature_count, game.action_count, ppo.widths)
    optimizer = torch.optim.Adam(learner.parameters(), lr=ppo.learning_rate)
    snapshot = deepcopy(learner).eval().requires_grad_(False) if interval else None
    counters = dict(interactions=0, decision_steps=0, learner_decisions=0, episodes=0)
    checkpoint_path = run_dir / "checkpoint.pt"
    start, elapsed = 0, 0.0
    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint["identity"] != identity:
            raise ValueError(f"Checkpoint does not match run configuration: {run_dir}")
        learner.load_state_dict(checkpoint["learner"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if snapshot is not None:
            snapshot.load_state_dict(checkpoint["snapshot"])
        start, counters, elapsed = (checkpoint["iteration"], checkpoint["counters"],
                                    checkpoint["seconds"])
    opponents = {policy_id: InitialPolicy(game.name, policy_id) for policy_id in INITIAL_IDS[game.name]}

    if start == 0:
        initial = evaluate(game, learner, opponents, config)
        write_json(run_dir / "iteration-000000.json",
                   dict(iteration=0, counters=counters, validation=initial))
    for iteration in range(start + 1, config["iterations"] + 1):
        started = perf_counter()
        opponent = snapshot.act if snapshot is not None else opponents[fixed]
        batch_seed, update_seed = np.random.SeedSequence([seed, iteration, 0]).spawn(2)
        records, trajectories = play_batch(game, learner, opponent, config["rollout_episodes"],
                                            batch_seed, collect=True)
        training = summarize(records)
        for counter in counters:
            counters[counter] += training[counter]
        update(learner, optimizer, trajectories, ppo, np.random.default_rng(update_seed))
        elapsed += perf_counter() - started
        row = dict(iteration=iteration, counters=counters, training=training,
                   training_episodes=records, training_seconds=elapsed,
                   opponent_snapshot_iteration=((iteration - 1) // interval * interval
                                                if interval else None))
        if iteration % config["evaluate_every"] == 0 or iteration == config["iterations"]:
            row["validation"] = evaluate(game, learner, opponents, config)
        if snapshot is not None and iteration % interval == 0:
            snapshot.load_state_dict(learner.state_dict())
        write_json(run_dir / f"iteration-{iteration:06d}.json", row)
        torch.save(dict(identity=identity, iteration=iteration, learner=learner.state_dict(),
                        optimizer=optimizer.state_dict(),
                        snapshot=snapshot.state_dict() if snapshot is not None else None,
                        counters=counters, seconds=elapsed), run_dir / "checkpoint.tmp")
        (run_dir / "checkpoint.tmp").replace(checkpoint_path)
    write_json(run_dir / "complete.json", dict(identity=identity, iterations=config["iterations"]))



def run_pilot(config, root: Path, *, game_filter=None, mode="both"):
    ppo = validate(config)
    if game_filter is not None and game_filter not in config["games"]:
        raise ValueError(f"{game_filter} is missing from the configuration")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    games = {}
    for name, settings in config["games"].items():
        if name == "goofspiel" and set(settings) != {"num_cards", "points_order", "imp_info"}:
            raise ValueError("Explicitly configure Goofspiel num_cards, points_order and imp_info")
        if name == "leduc_poker" and settings:
            raise ValueError("Leduc uses the fixed standard two-player parameters")
        games[name] = SpielGame(name, **settings)
    config_hash = sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    manifest = dict(config=config, config_hash=config_hash, python=platform.python_version(),
                    platform=platform.platform(), torch_threads=1,
                    dependencies={name: version(name) for name in
                                  ("open-spiel", "numpy", "torch", "matplotlib")},
                    games={name: dict(parameters=game.parameters, payoff_bound=game.payoff_bound,
                                      features=game.feature_count, actions=game.action_count,
                                      initial_policy_ids=INITIAL_IDS[name])
                           for name, game in games.items()})
    # Canonicalize tuples in the manifest before comparing with a JSON round-trip.
    manifest = json.loads(json.dumps(manifest))
    with output_lock(root):
        path = root / "manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Output already belongs to a different configuration or environment")
        write_json(path, manifest)
        for name, game in games.items():
            if game_filter is not None and name != game_filter:
                continue
            conditions = []
            if mode in ("fixed", "both"):
                conditions.extend((f"fixed-{policy_id}", policy_id, None)
                                  for policy_id in INITIAL_IDS[name])
            if mode in ("self-play", "both"):
                conditions.extend((f"self-play-T{interval}", None, interval)
                                  for interval in config["snapshot_intervals"])
            for condition, fixed, interval in conditions:
                for seed in config["seeds"]:
                    identity = dict(config_hash=config_hash, game=name, condition=condition, seed=seed)
                    run_dir = root / name / condition / f"seed-{seed}"
                    print(f"{name} {condition} seed={seed}", flush=True)
                    train_run(game, fixed, interval, seed, config, ppo, run_dir, identity)
