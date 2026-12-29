"""Separate SlimeVolley CLI. No command starts more than one training run."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

from algorithms.sb3_ppo import TOTAL
from evaluation.multi_slime import assess, benchmark, digest, save
from experiments.multi_run import progress, read, train
from experiments.sb3_ppo import identity
from policies.multi_slime import METHODS, load_policy

ROOT = Path(__file__).resolve().parents[1]
SLIME = "8ac22434fc5a587a3395311f7854aeda17d10303"
ESTOOL = "b0954523e906d852287c6f515f34756c550ccf42"
RAINBOW_BUDGET = 2_000_000
ALL_METHODS = (*METHODS, "rainbow")
PILOT = dict(zip(METHODS, (5000000, 10, 1500, 1, 5000000)))
SMOKE = dict(zip(METHODS, (9000, 3, 12, 3, 9000)))


PILOT["rainbow"] = RAINBOW_BUDGET
SMOKE["rainbow"] = 100


def markers(budget):
    return {str((budget*n + 9)//10): n*10 for n in (7, 8, 9, 10)}


def provenance():
    data = identity()
    files = ["algorithms/multi_evolution.py", "algorithms/multi_ppo.py", "experiments/multi_run.py",
             "experiments/multi_algorithm.py", "evaluation/multi_slime.py", "policies/multi_slime.py"]
    data["sources"].update({p: digest(ROOT / p) for p in files})
    data["versions"].update({p: version(p) for p in ("cma", "opencv-python")})
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return dict(slime=SLIME, estool=ESTOOL, python=platform.python_version(),
                git=git.stdout.strip() or "unavailable", versions=data["versions"], sources=data["sources"])


def config(method, seed, phase, budget, source=None):
    smoke = phase == "smoke"
    if method not in ALL_METHODS or seed == 721 or not 0 < seed < 2**31 or budget < 1:
        raise ValueError("Invalid method, seed or budget")
    c = dict(method=method, seed=seed, phase=phase, budget=budget,
             markers=markers(budget) if phase == "population" else {},
             interval=9000 if smoke else 500000, pairs=1 if smoke else 10,
             source=source or provenance())
    if method == "rainbow":
        if budget != (SMOKE if smoke else PILOT)[method]:
            raise ValueError("Rainbow uses a fixed budget. Use --stop-at to pause.")
        from algorithms.multi_rainbow import REVISION, settings
        if source is None:
            c["source"]["versions"]["pfrl"] = version("pfrl")
            c["source"]["pfrl_revision"] = REVISION
            name = "algorithms/multi_rainbow.py"
            c["source"]["sources"][name] = digest(ROOT / name)
        c.update(unit="steps", rainbow=settings(smoke), markers=markers(budget),
                 interval=budget if smoke else 500000)
    elif method.startswith("ppo"):
        horizon = TOTAL if method == "ppo" else 10**9
        if budget > horizon or (phase == "pilot" and budget > 5000000):
            raise ValueError("Budget exceeds schedule or pilot limit")
        c.update(unit="steps", horizon=horizon, promotion_interval=4500 if smoke else 100000,
                 promotion_games=2 if smoke else 100, ppo=dict(rollout=4096, batch=64, epochs=10,
                 gamma=.99, gae_lambda=.95, lr=.0003, clip=.2, schedule="linear", entropy=0,
                 value_coef=1, hidden=[64,64], optimizer="SingleWorkerAdam"))
    elif method.startswith("cma"):
        size, repeats = (32, 8) if method == "cma" else (384, 16)
        c.update(unit="generations", evolution=dict(size=4 if smoke else size,
                 repeats=1 if smoke else repeats, sigma=.5, period=1 if smoke else 25,
                 decay=.01, objective="0.01*length"))
        if method == "cma":
            c["evolution"].update(objective="payoff+0.01*length", survival_bonus=.01)
    else:
        c.update(unit="tournaments", population_size=128, init=.5, mutation=.1, save_interval=1000)
    return c


def plan(index, budgets, rainbow=False):
    if not 0 <= index < 1000000:
        raise ValueError("Invalid population index")
    runs = []
    for j, method in enumerate(METHODS):
        for i, machine in enumerate(("A", "B")):
            runs.append(dict(machine=machine, method=method, budget=budgets.get(method),
                             seed=1000000 + index*10 + 2*j+i))
    if rainbow:
        if budgets.get("rainbow", RAINBOW_BUDGET) != RAINBOW_BUDGET:
            raise ValueError("Rainbow budget must be 2000000")
        # Separate namespace from every legacy population's ten seeds.
        for i, machine in enumerate(("A", "B")):
            runs.append(dict(machine=machine, method="rainbow", budget=RAINBOW_BUDGET,
                             seed=20_000_000 + 2*index + i))
    return dict(index=index, runs=runs, min_random_payoff=2., min_random_win=.70,
                quality_pairs=50, matrix_pairs=20)


def validate(p):
    expected = plan(p["index"], {}, rainbow=len(p["runs"]) == 12)["runs"]
    if len(p["runs"]) != len(expected):
        raise ValueError("Expected ten legacy runs or twelve with Rainbow")
    budgets = {}
    for row, design in zip(p["runs"], expected):
        method, b = row["method"], row["budget"]
        if dict(row, budget=None) != dict(design, budget=None) or type(b) is not int or b < 10:
            raise ValueError("Invalid run design or missing approved budget")
        if method == "rainbow" and b != RAINBOW_BUDGET:
            raise ValueError("Invalid Rainbow budget")
        if method.startswith("cma") and min(map(int, markers(b))) < 25:
            raise ValueError("The first CMA candidate must have a record")
        if method.startswith("ppo") and (b < 40960 or b > (TOTAL if method == "ppo" else 10**9)):
            raise ValueError("Invalid PPO budget")
        if budgets.setdefault(method, b) != b:
            raise ValueError("Budget mismatch")
    if (type(p["quality_pairs"]) is not int or p["quality_pairs"] < 50
            or type(p["matrix_pairs"]) is not int or p["matrix_pairs"] < 2
            or not -5 <= p["min_random_payoff"] <= 5 or not 0 <= p["min_random_win"] <= 1):
        raise ValueError("Invalid quality or matrix settings")


def approved(folder):
    path = folder / "plan.json"
    if (folder / "approved.sha256").read_text().strip() != digest(path):
        raise ValueError("Plan changed after approval")
    p = read(path)
    validate(p)
    return p


def run_path(folder, method, seed):
    return folder / method / f"seed-{seed}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/slimevolley-multi-algorithm"))
    subs = parser.add_subparsers(dest="stage", required=True)
    subs.add_parser("status")
    quality = subs.add_parser("quality")
    quality.add_argument("--run", type=Path, required=True)
    quality.add_argument("--upstream", type=Path, required=True)
    for stage in ("pilot", "smoke", "train", "plan", "approve", "export", "matrix", "benchmark"):
        sub = subs.add_parser(stage)
        if stage in ("train", "plan", "approve", "export", "matrix"):
            sub.add_argument("--index", type=int, default=0)
        if stage in ("pilot", "smoke", "train", "benchmark"):
            sub.add_argument("method", choices=METHODS if stage == "benchmark" else ALL_METHODS)
        if stage in ("pilot", "smoke", "train"):
            sub.add_argument("--resume", action="store_true")
            sub.add_argument("--stop-at", type=int)
            sub.add_argument("--device", help="Rainbow only: cpu (default), cuda, cuda:N or auto")
            sub.add_argument("--log-every", type=int, help="Rainbow training log interval in steps")
            sub.add_argument("--profile-memory", action="store_true", help="Inspect live Rainbow tensors and environments")
        if stage in ("pilot", "smoke"):
            sub.add_argument("--seed", type=int)
        if stage == "pilot":
            sub.add_argument("--budget", type=int)
        if stage == "train":
            sub.add_argument("--machine", choices=["A","B"], required=True)
        if stage == "plan":
            sub.add_argument("--rainbow", action="store_true")
            sub.add_argument("--budgets", type=Path)
        if stage in ("approve", "export", "matrix"):
            sub.add_argument("--confirmed", action="store_true", required=True)
        if stage in ("benchmark", "export"):
            sub.add_argument("--upstream", required=True, type=Path)
    args = parser.parse_args()
    stage, root = args.stage, args.output
    if stage == "quality":
        run = args.run
        cfg, state = read(run / "run.json"), read(run / "status.json")
        if cfg["phase"] != "pilot" or not state["policies"]:
            raise ValueError("Expected a pilot with a committed policy")
        row = state["policies"][-1]
        actor = load_policy(run / row["path"], cfg["method"], row)
        dest = run / "quality" / str(row["unit"])
        dest.mkdir(parents=True, exist_ok=False)
        print(assess(dest, actor, 50, 40000000000, args.upstream))
        return
    if stage == "status":
        for path in sorted(root.glob("*/*/seed-*/run.json")):
            state = path.parent / "status.json"
            if state.exists():
                progress(path.parent, read(state), read(path))
            else:
                print(path.parent, "no committed checkpoint")
        return
    if stage == "benchmark":
        return benchmark(args.upstream, args.method, root / "benchmark")
    if stage in ("pilot", "smoke"):
        offset = 10000 if stage == "pilot" else 20000
        seed = args.seed if args.seed is not None else offset+ALL_METHODS.index(args.method)
        if not offset <= seed < offset+10000:
            raise ValueError(f"Seed must be in [{offset}, {offset+9999}]")
        budget = SMOKE[args.method] if stage == "smoke" else (
            PILOT[args.method] if args.budget is None else args.budget)
        folder = root / stage
        cfg = config(args.method, seed, stage, budget)
    else:
        folder = root / f"population-{args.index:03d}"
        if stage == "plan":
            p = plan(args.index, read(args.budgets) if args.budgets else {}, args.rainbow)
            folder.mkdir(parents=True, exist_ok=False)
            save(folder / "plan.json", p)
            print(json.dumps(p, indent=2))
            return
        if stage == "approve":
            validate(read(folder / "plan.json"))
            with (folder / "approved.sha256").open("x") as f:
                f.write(digest(folder / "plan.json"))
            return
        p = approved(folder)
        if p["index"] != args.index:
            raise ValueError("Wrong plan index")
        if stage in ("export", "matrix"):
            from evaluation.multi_population import export, matrix
            if stage == "export":
                return export(folder, p, args.upstream)
            return matrix(folder, p)
        row = next((r for r in p["runs"] if r["method"] == args.method and r["machine"] == args.machine), None)
        if row is None:
            parser.error("Method absent from approved plan. Create a new index with plan --rainbow.")
        seed = row["seed"]
        cfg = config(args.method, seed, "population", row["budget"])
        cfg["plan_sha256"] = digest(folder / "plan.json")
    options = {}
    if args.method == "rainbow":
        from algorithms.multi_rainbow import device_for
        if args.log_every is not None and args.log_every < 1:
            parser.error("--log-every must be positive")
        options = dict(device=device_for(args.device or "cpu"), log_every=args.log_every or 5000,
                       profile=args.profile_memory)
    elif args.device is not None or args.log_every is not None or args.profile_memory:
        parser.error("Device and memory options require Rainbow")
    train(run_path(folder, args.method, seed), cfg, args.resume, args.stop_at, **options)


if __name__ == "__main__":
    main()
