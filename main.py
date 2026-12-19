"""Command-line entry point for the opponent-selection pilots."""

import argparse
import json
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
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

    args = parser.parse_args(argv)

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
        if args.command == "exp2-report":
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
