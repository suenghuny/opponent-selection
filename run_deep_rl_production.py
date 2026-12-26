"""Preflight both v2 studies, then optionally run each sealed stage in order."""
import argparse
import json
import os
from pathlib import Path
from subprocess import run as run_stage
import sys
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approve-production", action="store_true",
                        help="Run SlimeVolley followed by Sumo Ants. Default is validation only.")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"

    from experiments.baseline_fixed import plan
    from experiments.deep_rl import stages, validate, provenance
    from games.deep_rl import make
    from experiments.exp2 import read

    jobs = []
    for game, budget in (("slimevolley", 131072), ("sumo-ants", 1048576)):
        cfg = read(Path(f"configs/deep-rl-{game}-production-v2.json"))
        if (cfg["mode"] != "production" or cfg.get("baselines_v2") is not True
                or cfg.get("security_baselines") is not False
                or cfg["psro_steps"] != 1048576 or cfg["learner_steps"] != budget
                or len(cfg["pool_seeds"]) < cfg["stats"]["minimum_pools"]):
            raise ValueError(f"Incompatible production design for {game}")
        # Check the exact runtime configuration without changing the source template.
        runtime = dict(cfg, approved=True)
        validate(runtime, game)
        root = Path(f"results/deep-rl-{game}-production-v2")
        identity = provenance(runtime, make(game))
        if root.exists() and any(root.iterdir()):
            if read(root/"metadata.json")["identity"] != identity:
                raise ValueError(f"Incompatible results at {root}")
        registry = dict(game=game,params=runtime,baselines_v2=True)
        selections = list(plan(registry,dict(pool=0)))
        # The adaptive PFSP run is added separately by select_rows.
        count = (len(selections)+1)*len(cfg["learner_seeds"])*len(cfg["pool_seeds"])
        print(f"{game}: {count} planned learners, {budget} steps each, output {root}",flush=True)
        jobs.append((game,runtime,root))

    if not args.approve_production:
        print("Preflight only. No experiments started.")
        return
    with TemporaryDirectory() as tmp:
        for game,cfg,root in jobs:
            path = Path(tmp)/f"{game}.json"
            path.write_text(json.dumps(cfg))
            for stage in stages(cfg):
                print(f"=== {game} : {stage} ===",flush=True)
                run_stage([sys.executable,"-u","main.py","deep-rl",stage,"--game",game,
                                "--config",str(path),"--output",str(root),"--workers","1"],check=True)
            print("Completed",root/"report/tables",flush=True)


if __name__ == "__main__":
    main()
