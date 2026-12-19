"""Check two holdout evaluations against the same sealed training artifacts."""
import argparse
import csv
from pathlib import Path

import numpy as np

from evaluation.payoff_holdout import read_snapshot
from experiments.exp2 import read
from experiments.payoff_freeze import array_hash, check


def audit(frozen, primary, alternate):
    meta, stamp, instances = read_snapshot(frozen)
    objective = meta["training_objective"]
    previous = set()
    for folder in (primary, alternate):
        test = read(folder/"metadata.json")
        if (test["training_fingerprint"] != stamp or test["training_objective"] != objective
                or test["evaluation_objective"] != objective):
            raise ValueError("Different snapshot or payoff objective")
        with (folder/"runs.csv").open(newline="") as runs, (folder/"opponents.csv").open(newline="") as details:
            rows = csv.DictReader(runs)
            encounters = csv.DictReader(details)
            run = count = 0
            for (name, item, _), pool in zip(instances, test["pools"], strict=True):
                with np.load(folder/f"{name}.npz") as data:
                    holdout = array_hash(data["opponents"])
                    n = len(data["opponents"])
                    if (holdout in previous or holdout != pool["holdout_hash"] or pool["instance"] != name
                            or n != len(item["training"]["opponents"]) or n != pool["size"]
                            or not np.array_equal(data["weights"], np.full(n, 1/n))):
                        raise ValueError("Wrong or repeated holdout")
                    previous.add(holdout)
                for record in item["records"]:
                    row = next(rows)
                    if (row["instance"] != name or row["holdout_hash"] != holdout or int(row["run"]) != run
                            or row["training_objective"] != objective or row["evaluation_objective"] != objective
                            or row["pool_hash"] != item["training"]["pool_hash"]
                            or any(row[k] != ("" if v is None else str(v)) for k, v in record.items()
                                   if k not in ("weights", "selected_ids"))):
                        raise ValueError("Unexpected selection, policy, payoff or pool")
                    values = []
                    for opponent in range(n):
                        detail = next(encounters)
                        if (int(detail["run"]) != run or int(detail["opponent"]) != opponent
                                or float(detail["weight"]) != 1/n):
                            raise ValueError("Invalid uniform holdout observations")
                        values.append(float(detail["payoff"]))
                    check(np.mean(values), float(row["test_payoff"]))
                    run += 1
                    count += n
            if next(rows, None) or next(encounters, None) or run != test["runs"] or count != test["encounters"]:
                raise ValueError("Unexpected observation count")
    return dict(training_fingerprint=stamp, instances=len(instances), policies=run, encounters_per_seed=count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("frozen", "primary", "alternate"):
        parser.add_argument(arg, type=Path)
    print(audit(**vars(parser.parse_args())))
