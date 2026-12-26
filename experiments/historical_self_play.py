"""One explicitly requested SlimeVolley seed per invocation."""
import csv
import fcntl
import json
import platform
import subprocess
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from algorithms import historical_self_play as training
from algorithms.deep_ppo import policy_hash
from evaluation import historical_self_play as evaluation

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


@contextmanager
def atomic(path):
    tmp = path.with_name("." + path.name + ".tmp")
    yield tmp
    tmp.replace(path)


def save(path, data):
    with atomic(path) as tmp:
        tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def table(path, rows):
    with atomic(path) as tmp, tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def identity(cfg, run):
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    sources = ["main.py", "games/deep_rl.py", "algorithms/deep_ppo.py",
               "algorithms/historical_self_play.py", "evaluation/historical_self_play.py",
               "experiments/historical_self_play.py"]
    packages = ("torch", "numpy", "gym", "slimevolleygym", "opencv-python", "matplotlib",
                "scipy", "open-spiel")
    # Training game seeds are uint32. Keep the independent panels outside that range.
    seeds = {phase: list(range(start, start + cfg[phase + "_games"]))
             for phase, start in (("monitor", 1 << 33), ("final", 1 << 34))}
    return dict(config=cfg, seed=run, git=git.stdout.strip() or "unavailable",
                sources={p: digest(ROOT / p) for p in sources}, python=platform.python_version(),
                versions={p: version(p) for p in packages}, evaluation_seeds=seeds)


def progress(m):
    step = m["step"]
    elapsed = m["learner_seconds"]
    speed = step / elapsed if elapsed else 0
    eta = (m["config"]["steps"] - step) / speed if speed else None
    print(json.dumps(dict(seed=m["seed"], status=m["status"], step=step,
                          seconds=elapsed + m["evaluation_seconds"] + m["video_seconds"],
                          steps_per_second=speed, learner_eta_seconds=eta,
                          archive=len(m["archive"]), latest=m["latest"])), flush=True)


def checkpoint(root, m, learner, history):
    step = learner.step
    actor = training.freeze(learner.model.frozen())
    path = root / "checkpoints" / f"step-{step:07d}.npz"
    with atomic(path) as tmp, tmp.open("wb") as stream:
        np.savez(stream, **actor)
    learner.archive.append(actor)
    m["archive"].append(dict(step=step, seed=m["seed"], actor_hash=policy_hash(actor),
                             opponents=[r["step"] for r in m["archive"]] + [step]))
    state = root / "resume" / f"step-{step:07d}.pt"
    with atomic(state) as tmp:
        torch.save(dict(learner=learner.state(), history=history), tmp)
    m.update(step=step, resume_sha256=digest(state), status="checkpoint")
    # The manifest is the commit point. Only committed steps may be resumed.
    save(root / "manifest.json", m)
    if history:
        table(root / "training.csv", history)
    progress(m)


def restore(root, m, learner):
    expected = list(range(0, m["step"] + 1, m["config"]["archive_interval"]))
    if [r["step"] for r in m["archive"]] != expected:
        raise RuntimeError("Missing or reordered archive entries")
    for row in m["archive"]:
        with np.load(root / "checkpoints" / f"step-{row['step']:07d}.npz") as data:
            actor = training.freeze(data)
        if policy_hash(actor) != row["actor_hash"]:
            raise RuntimeError(f"Archive hash mismatch at {row['step']}")
        learner.archive.append(actor)
    state = root / "resume" / f"step-{m['step']:07d}.pt"
    if digest(state) != m["resume_sha256"]:
        raise RuntimeError("Damaged resume file")
    data = torch.load(state, map_location="cpu", weights_only=True)
    learner.restore(data["learner"], m["step"])
    if data["history"]:
        table(root / "training.csv", data["history"])
    return data["history"]


def reports(root, m, groups):
    folder = root / "evaluations"
    summary = [evaluation.summarize(rows) for rows in groups]
    table(folder / "episodes.csv", [row for rows in groups for row in rows])
    table(folder / "summary.csv", summary)
    with atomic(folder / "learning_curve.png") as tmp:
        evaluation.plot(tmp, summary)
    final = {(r["learner_step"], r["opponent"]): r for r in summary if r["phase"] == "final"}
    if not final:
        return
    limits = m["config"]["proposed_thresholds"]
    candidates = []
    for row in m["archive"][-m["config"]["candidate_count"]:]:
        step = row["step"]
        rnd, rnn = final[step, "random"], final[step, "rnn"]
        gain = rnn["payoff"] - final[0, "rnn"]["payoff"]
        values = dict(random_payoff=rnd["payoff"], random_win=rnd["win"],
                      rnn_payoff=rnn["payoff"], rnn_gain=gain)
        failed = [k for k, v in values.items() if v < limits[k]]
        candidates.append(dict(seed=m["seed"], step=step, actor_hash=row["actor_hash"],
                               metrics=values, failed=failed,
                               proposed_status="below_threshold" if failed else "meets_numeric_thresholds"))
    save(root / "population_candidates.json", dict(requires_researcher_review=True,
                                                   proposed_thresholds=limits, candidates=candidates))


def schedule(m, final):
    cfg = m["config"]
    for i, entry in enumerate(m["archive"]):
        if entry["step"] % cfg["monitor_interval"]:
            continue
        for name in evaluation.OPPONENTS:
            yield i, "monitor", "evaluation", name
        if entry["step"]:
            for name in evaluation.OPPONENTS:
                yield i, "monitor", "video", name
    if final:
        yield 0, "final", "evaluation", "rnn"
        size = len(m["archive"])
        for i in range(size - cfg["candidate_count"], size):
            for name in evaluation.OPPONENTS:
                yield i, "final", "evaluation", name


def monitor(root, m, archive, final=False):
    cfg = m["config"]
    env = evaluation.simulator()
    groups = []
    for i, phase, kind, name in schedule(m, final):
        step = m["archive"][i]["step"]
        key = f"{phase}-{step:07d}-{kind}-{name}"
        video = kind == "video"
        path = (root / "videos" / f"step-{step:07d}" / f"vs_{name}.mp4" if video
                else root / "evaluations" / (key + ".json"))
        if key in m["artifacts"]:
            if digest(path) != m["artifacts"][key]:
                raise RuntimeError(f"Changed artifact: {path}")
            if not video:
                groups.append(json.loads(path.read_text()))
            continue
        if phase == "final" and step == 0:
            reports(root, m, groups)
        start = perf_counter()
        args = (env, archive[i], archive[0], m["seed"], step, name)
        if video:
            path.parent.mkdir(exist_ok=True)
            with evaluation.movie(path) as write:
                row = evaluation.play(*args, cfg["video_seeds"][name], 0, "video", write)
            cost = row["length"]
        else:
            rows = [evaluation.play(*args, s, j % 2, phase)
                    for j, s in enumerate(m["evaluation_seeds"][phase])]
            cost = sum(r["length"] for r in rows)
            save(path, rows)
            groups.append(rows)
            m["latest"][name] = dict(step=step, phase=phase, payoff=evaluation.summarize(rows)["payoff"])
        m[kind + "_steps"] += cost
        m[kind + "_seconds"] += perf_counter() - start
        m["artifacts"][key] = digest(path)
        m["status"] = key
        save(root / "manifest.json", m)
        progress(m)
    reports(root, m, groups)


def execute(args):
    if args.stage == "status":
        paths = sorted(args.output.glob("seed-*/manifest.json"))
        if not paths:
            print("No historical runs")
        for path in paths:
            progress(json.loads(path.read_text()))
        return
    cfg = json.loads(args.config.read_text())
    run = args.seed
    if run not in cfg["approved_seeds"]:
        raise ValueError("Seed not approved")
    total, interval = cfg["steps"], cfg["archive_interval"]
    stop = args.stop_at if args.stage == "train" and args.stop_at is not None else total
    if (cfg["ppo"]["rollout"] <= 0 or not 0 < stop <= total or interval <= 0 or stop % interval or total % interval
            or cfg["monitor_interval"] <= 0 or cfg["monitor_interval"] % interval
            or total % cfg["monitor_interval"] or interval % cfg["ppo"]["rollout"]
            or not 0 < cfg["candidate_count"] <= total // interval
            or any(n <= 0 or n % 2 for n in (cfg["monitor_games"], cfg["final_games"]))):
        raise ValueError("Invalid checkpoint, rollout, candidate or evaluation schedule")
    torch.set_num_threads(1)
    root = args.output / f"seed-{run:03d}"
    resume = args.stage == "evaluate" or args.resume
    metadata = identity(cfg, run)
    archive = []
    learner = training.Learner(run, cfg["ppo"], archive)
    if not resume:
        root.mkdir(parents=True, exist_ok=False)
        for folder in ("checkpoints", "resume", "evaluations", "videos"):
            (root / folder).mkdir()
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "manifest.json"
        if resume:
            m = json.loads(path.read_text())
            if any(m[k] != v for k, v in metadata.items()):
                raise ValueError("Run config, code or runtime changed")
            if stop < m["step"] or (args.stage == "evaluate" and m["step"] != total):
                raise ValueError("Final evaluation requires completed training, cannot rewind")
            history = restore(root, m, learner)
        else:
            m = dict(metadata, archive=[], artifacts={}, latest={}, learner_seconds=0.,
                     evaluation_seconds=0., video_seconds=0., evaluation_steps=0, video_steps=0)
            history = []
            checkpoint(root, m, learner, history)
        while True:
            if learner.step % cfg["monitor_interval"] == 0:
                monitor(root, m, archive, learner.step == total)
            if learner.step == stop:
                m["status"] = "complete" if stop == total else "paused"
                save(path, m)
                progress(m)
                return
            start = perf_counter()
            for _ in range(interval // cfg["ppo"]["rollout"]):
                history.append(learner.rollout())
            m["learner_seconds"] += perf_counter() - start
            checkpoint(root, m, learner, history)
