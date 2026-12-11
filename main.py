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
    args = parser.parse_args(argv)

    if args.command == "pilot":
        from population.pilot import run_pilot

        run_pilot(json.loads(args.config.read_text()), args.output, game_filter=args.game,
                  mode=args.mode)
    else:
        from evaluation.pilot_report import create_report

        create_report(args.output)


if __name__ == "__main__":
    main()
