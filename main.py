"""Command-line entry point for the opponent-selection pilots."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    history = commands.add_parser("historical-self-play")
    stages = history.add_subparsers(dest="stage", required=True)
    for name in ("train", "status", "evaluate"):
        stage = stages.add_parser(name)
        stage.add_argument("--output", type=Path, required=True)
        if name != "status":
            stage.add_argument("--config", type=Path, required=True)
            stage.add_argument("--seed", type=int, required=True)
        if name == "train":
            stage.add_argument("--game", choices=("slimevolley",), required=True)
            stage.add_argument("--resume", action="store_true")
            stage.add_argument("--stop-at", type=int, help="pause after this archive step")
    calibration = commands.add_parser("deep-rl-calibration", help="PPO budget curves on independent validation")
    calibration.add_argument("mode", choices=("smoke", "full"))
    calibration.add_argument("--game", choices=("slimevolley", "sumo-ants"), required=True)
    calibration.add_argument("--output", type=Path, default=Path("results/deep-rl-calibration"))
    deep = commands.add_parser("deep-rl", help="Optional native simulator study")
    deep.add_argument("stage", choices=("pools", "payoff", "singletons", "select", "train", "ood", "evaluate", "report"))
    deep.add_argument("--game", choices=("slimevolley", "sumo-ants"), required=True)
    deep.add_argument("--config", type=Path, required=True)
    smoke_rl = commands.add_parser("deep-rl-smoke", help="Verify both simulator studies")
    for command in (deep, smoke_rl):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--workers", type=int, default=1)
    for name in ("baseline-fixed", "baseline-pfsp", "baseline-psro", "baselines-smoke"):
        baseline = commands.add_parser(name)
        if name != "baselines-smoke":
            first = "freeze" if name == "baseline-fixed" else "train"
            baseline.add_argument("stage", choices=(first, "evaluate", "report"))
            baseline.add_argument("--config", type=Path, required=True)
            if name != "baseline-pfsp":
                baseline.add_argument("--game", choices=("matrix", "leduc"), required=True)
        baseline.add_argument("--output", type=Path, required=True)
        baseline.add_argument("--workers", type=int, default=1)
    large = commands.add_parser("leduc-large", help="resumable Exact BR crossed Leduc experiment")
    large.add_argument("stage", choices=("pools", "freeze", "ood", "evaluate", "report"))
    large.add_argument("--config", type=Path, default=Path("configs/leduc-large.json"))
    large.add_argument("--output", type=Path, required=True)
    large.add_argument("--workers", type=int, default=1)
    generate = commands.add_parser("leduc-ood-generate", help="freeze an independent Leduc OOD panel")
    evaluate = commands.add_parser("leduc-ood", help="score archived policies against a frozen OOD panel")
    for command in (generate, evaluate):
        command.add_argument("--frozen", type=Path, default=Path("results/payoff/frozen-leduc"))
        command.add_argument("--base", type=Path, default=Path("results/exp2-full"))
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--workers", type=int, default=1)
    generate.add_argument("--config", type=Path, default=Path("configs/leduc-ood.json"))
    generate.add_argument("--seed", type=int)
    generate.add_argument("--replicate", type=int, default=0, help="predefined CFR stage block for extensions")
    evaluate.add_argument("--population", type=Path, required=True)
    evaluate.add_argument("--additional", type=Path, default=Path("results/exp2-additional"))
    evaluate.add_argument("--id-results", type=Path, default=Path("results/payoff/leduc"))
    population = commands.add_parser("matrix-population", help="evaluate frozen matrix policies analytically")
    population.add_argument("--frozen", type=Path, required=True)
    population.add_argument("--output", type=Path, required=True)
    population.add_argument("--workers", type=int, default=1)
    payoff = commands.add_parser("payoff", help="primary native-payoff evaluation and isolation audit")
    payoff.add_argument("--frozen", type=Path, required=True)
    payoff.add_argument("--output", type=Path, required=True)
    payoff.add_argument("--seed", type=int, default=20261219)
    payoff.add_argument("--check-seed", type=int, default=20261220)
    payoff.add_argument("--workers", type=int, default=1)
    pilot = commands.add_parser("pilot", help="run or resume explicit Phase 0 pilot trials")
    pilot.add_argument("--config", type=Path, required=True)
    pilot.add_argument("--output", type=Path, required=True)
    pilot.add_argument("--game", choices=("leduc_poker", "goofspiel"))
    pilot.add_argument("--mode", choices=("fixed", "self-play", "both"), default="both")
    report = commands.add_parser("pilot-report", help="plot pilot curves and plateau sensitivity")
    report.add_argument("--output", type=Path, required=True)
    exp1 = commands.add_parser("exp1", help="run or resume synthetic matrix-game experiments")
    exp1.add_argument("--config", type=Path, required=True)
    exp1.add_argument("--output", type=Path, required=True)
    exp1.add_argument("--methods", nargs="+", action="extend", metavar="METHOD",
                      help="Exp1 method IDs separated by spaces or commas (default: all)")
    exp1.add_argument("--workers", type=int, default=1, help="number of independent instance processes")
    exp1.add_argument("--reuse-from", type=Path, help="import compatible completed trials from a prior run")
    exp1_report = commands.add_parser("exp1-report", help="report on saved Experiment 1 results")
    exp1_report.add_argument("--output", type=Path, required=True)

    for name in ("exp2-pool", "exp2-matrix", "exp2", "exp2-report"):
        stage = commands.add_parser(name, help=f"Leduc GP stage {name}")
        stage.add_argument("--output", type=Path, required=True)
        if name != "exp2-report":
            stage.add_argument("--config", type=Path, required=True)
            stage.add_argument("--workers", type=int, default=1)

    outcomes = commands.add_parser("exp2-winrate", help="evaluate saved Leduc champions without training")
    outcomes.add_argument("--output", type=Path, required=True)
    outcomes.add_argument("--workers", type=int, default=1)

    exact = commands.add_parser("exp2-exact-br", help="solve saved Exp2 opponent mixtures without GP")
    exact.add_argument("--base", type=Path, required=True)
    exact.add_argument("--additional", type=Path, help="matching Exp2 extension")
    exact.add_argument("--output", type=Path, required=True)

    freeze = commands.add_parser("payoff-freeze", help="freeze native-payoff policies from training artifacts")
    freeze.add_argument("--game", required=True, choices=("matrix", "leduc"))
    freeze.add_argument("--base", type=Path, required=True)
    freeze.add_argument("--additional", type=Path, help="matched Exp1 methods or additional Exp2 budgets")
    freeze.add_argument("--output", type=Path, required=True)
    test = commands.add_parser("payoff-test", help="score frozen policies on fresh independent opponents")
    test.add_argument("--frozen", type=Path, required=True)
    test.add_argument("--output", type=Path, required=True)
    test.add_argument("--seed", type=int, required=True)
    test.add_argument("--workers", type=int, default=1)

    matrix_win = commands.add_parser("exp1-win-br", help="win-rate response to frozen matrix selections")
    matrix_win.add_argument("--base", type=Path, required=True)
    matrix_win.add_argument("--output", type=Path, required=True)

    matrix_win.add_argument("--supplement", type=Path, help="additional methods on identical instances")
    matrix_win.add_argument("--complete-baselines", action="store_true",
                            help="construct missing Random and cluster-mass K-medoids from the saved design")
    matrix_win.add_argument("--workers", type=int, default=1)
    report_win = commands.add_parser("win-report", help="summarize matched win-rate runs")
    report_win.add_argument("--input", type=Path, required=True)
    report_win.add_argument("--control", type=Path, help="matched Exp2 chip-optimized runs.csv with win outcomes")

    report_win.add_argument("--verify-gp", type=Path, nargs="+", metavar="DIR",
                            help="verify GP wins by history traversal using base and optional extension")

    for name in ("exp2-win-br", "exp2-win-gp"):
        win = commands.add_parser(name, help="optimize win probability on frozen Exp2 selections")
        win.add_argument("--base", type=Path, required=True)
        win.add_argument("--additional", type=Path)
        win.add_argument("--selection-archive", type=Path, help="ZIP backup for missing hashed selections")
        win.add_argument("--output", type=Path, required=True)
        if name == "exp2-win-gp":
            win.add_argument("--reference", type=Path, required=True)
            win.add_argument("--workers", type=int, default=1)

    args = parser.parse_args(argv)

    if args.command == "historical-self-play":
        from experiments.historical_self_play import execute

        return execute(args)
    if args.command == "pilot":
        from population.pilot import run_pilot

        run_pilot(json.loads(args.config.read_text()), args.output, game_filter=args.game,
                  mode=args.mode)
    elif args.command == "pilot-report":
        from evaluation.pilot_report import create_report

        create_report(args.output)
    else:
        import os

        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                         "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
            os.environ[variable] = "1"
        if args.command == "deep-rl-calibration":
            from experiments.calibration import run
            run(args.output, args.game, args.mode)
        elif args.command in ("deep-rl", "deep-rl-smoke"):
            from experiments.deep_rl import run, smoke
            from games.deep_rl import Blocked

            try:
                if args.command == "deep-rl-smoke":
                    smoke(args.output, args.workers)
                else:
                    run(args.game, args.stage, args.config, args.output, args.workers)
            except Blocked as error:
                raise SystemExit(f"BLOCKED {error}") from error
        elif args.command == "baselines-smoke":
            from experiments.baseline_smoke import smoke

            smoke(args.output, args.workers)
        elif args.command.startswith("baseline-"):
            from experiments.baselines import run

            run(args.command, args.stage, getattr(args, "game", "leduc"), args.config, args.output, args.workers)
        elif args.command == "leduc-large":
            from experiments.leduc_large import run

            run(args.stage, args.config, args.output, args.workers)
        elif args.command == "leduc-ood-generate":
            from population.leduc_ood import generate

            seed = args.seed if args.seed is not None else json.loads(args.config.read_text())["seed"]
            generate(args.frozen, args.config, args.output, seed, args.workers, args.base, args.replicate)
        elif args.command == "leduc-ood":
            from evaluation.leduc_ood import evaluate

            evaluate(args.frozen, args.population, args.id_results, args.output,
                     args.workers, args.base, args.additional)
        elif args.command == "matrix-population":
            from evaluation.matrix_population import run

            run(args.frozen, args.output, args.workers)
        elif args.command == "payoff":
            from evaluation.payoff_audit import audit
            from evaluation.payoff_holdout import evaluate
            from experiments.payoff_freeze import fresh

            if args.seed == args.check_seed:
                parser.error("Choose distinct primary and audit seeds")
            with fresh(args.output, [args.frozen]) as folder:
                primary, alternate = folder/"primary", folder/"check"
                evaluate(args.frozen, primary, args.seed, args.workers)
                evaluate(args.frozen, alternate, args.check_seed, args.workers)
                report = audit(args.frozen, primary, alternate)
                (folder/"audit.json").write_text(json.dumps(report, indent=2))
            print(report)
        elif args.command == "payoff-freeze":
            from experiments.payoff_freeze import freeze

            freeze(args.game, args.base, args.additional, args.output)
        elif args.command == "payoff-test":
            from evaluation.payoff_holdout import evaluate

            evaluate(args.frozen, args.output, args.seed, args.workers)
        elif args.command == "exp1-win-br":
            from experiments.matrix_win import run

            run(args.base, args.output, args.supplement, args.complete_baselines, args.workers)
        elif args.command == "win-report":
            from evaluation.win_report import report

            report(args.input, args.control, args.verify_gp)
        elif args.command in ("exp2-win-br", "exp2-win-gp"):
            from experiments.leduc_win import run

            from experiments.win_inputs import frozen_root

            for root in (args.base, args.additional):
                if root and args.output.resolve().is_relative_to(root.resolve()):
                    parser.error("Choose an output directory outside the input experiments")
            with (frozen_root(args.base, True, args.selection_archive) as base,
                  frozen_root(args.additional, False, args.selection_archive) as additional):
                run(base, additional, args.output, getattr(args, "reference", None),
                    getattr(args, "workers", 1))
        elif args.command == "exp2-exact-br":
            from evaluation.exp2_exact_br import evaluate

            evaluate(args.base, args.additional, args.output)
        elif args.command == "exp2-winrate":
            from evaluation.exp2_winrate import evaluate

            result = evaluate(args.output, args.workers)
            if result["failed"]:
                parser.exit(1, "Outcome failures recorded in winrate/metadata.json\n")
        elif args.command == "exp2-report":
            from evaluation.exp2_report import report

            report(args.output)
        elif args.command.startswith("exp2"):
            from experiments.exp2 import execute

            execute(args.command, json.loads(args.config.read_text()), args.output, args.workers)
        elif args.command == "exp1":
            from experiments.exp1 import METHODS, run

            methods = None
            if args.methods is not None:
                methods = [name.strip() for value in args.methods for name in value.split(",")]
                if any(name not in METHODS for name in methods):
                    exp1.error("Invalid --methods. Choose from " + ", ".join(METHODS))

            run(json.loads(args.config.read_text()), args.output,
                workers=args.workers, reuse=args.reuse_from, methods=methods)
        else:
            from evaluation.exp1_report import report

            report(args.output)



if __name__ == "__main__":
    main()
