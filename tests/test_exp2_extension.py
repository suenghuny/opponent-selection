import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from evaluation.exp2_combined import attach_outcomes, check_lineage, estimates, METRICS, versus_all
from experiments.exp2 import REDUCED, PGDM, PB_GREEDY, digest, metadata, save_json
from experiments.exp2_extend import jobs_for, prepare_extension, validate_source


CONFIG = Path(__file__).resolve().parents[1]/"configs"


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.original = json.loads((CONFIG/"exp2.json").read_text())
        self.extra = json.loads((CONFIG/"exp2-additional.json").read_text())
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)/"base"
        self.out = Path(temp.name)/"extra"
        self.base.mkdir()
        self.out.mkdir()
        save_json(self.base/"metadata.json", metadata(self.original))

    def test_only_new_budgets_and_no_all(self):
        self.assertEqual(dict(self.extra, k_values=self.original["k_values"]), self.original)
        self.assertEqual(self.extra["k_values"], [15, 20, 25, 30, 35])
        save_json(self.out/"metadata.json", metadata(self.extra))
        for pool in range(self.extra["pools"]):
            folder = self.out/f"pool-{pool}"
            folder.mkdir()
            save_json(folder/"pool.json", dict(pool_hash="original"))
        matrix = dict(matrix_hash="frozen", optimum=1., matrix_payoff_evals=1600, matrix_seconds=1.)

        def select(a, method, k, pool, seed, cfg):
            return dict(method=method, K=k, pool=pool, selection_seed=seed)

        with (patch("experiments.exp2_extend.load_matrix", return_value=(np.zeros((40, 40)), matrix)),
              patch("experiments.exp2_extend.reduce_opponents", side_effect=select) as selector):
            jobs = jobs_for(self.out, self.extra)
            self.assertEqual(selector.call_count, 3*5*(10+3))
            self.assertEqual(jobs, jobs_for(self.out, self.extra))
            self.assertEqual(selector.call_count, 195)
        actual = {(r["method"], r["K"], r["seed"], r["pool"]) for _, _, r, _, _ in jobs}
        expected = {(method, k, seed, pool) for method in REDUCED for k in self.extra["k_values"]
                    for seed in self.original["seeds"] for pool in range(3)}
        self.assertEqual(actual, expected)
        self.assertEqual(len(jobs), 600)
        for _, _, row, _, _ in jobs:
            self.assertEqual(row["gp_seed"], row["pool"]*2**32 + row["seed"])

    def test_configuration_and_source_guards(self):
        for cfg in (dict(self.extra, population=99), dict(self.extra, seeds=[12]),
                    dict(self.extra, k_values=[3, 35]), dict(self.extra, k_values=[40])):
            with self.assertRaisesRegex(ValueError, "disjoint"):
                prepare_extension(self.base, self.out, cfg)
        old = metadata(self.original)
        for field in ("gp/trees.py", "main.py", "games/leduc.py"):
            value = dict(old, source_hashes={**old["source_hashes"], field: "modified"})
            with self.assertRaisesRegex(ValueError, "source change"):
                validate_source(old, value)
        with self.assertRaisesRegex(ValueError, "environment"):
            validate_source(old, dict(old, python="other"))

    def test_reject_changed_input_and_mismatched_outcomes(self):
        for path in (self.base, self.out):
            (path/"example").write_bytes(b"original")
        (self.base/"runs.csv").write_bytes(b"unchanged")
        save_json(self.out/"metadata.json", dict(metadata(self.extra),
                  methods=list(REDUCED), base_fingerprint=digest(self.base/"metadata.json"),
                  base_runs=digest(self.base/"runs.csv"), reused_hashes={"example": digest(self.base/"example")}))
        self.assertEqual(check_lineage(self.base, self.out)["k_values"], [3, 5, 10, 15, 20, 25, 30, 35])
        (self.out/"example").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "input changed"):
            check_lineage(self.base, self.out)
        (self.out/"winrate").mkdir()
        save_json(self.out/"winrate/metadata.json", dict(original_fingerprint="wrong"))
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            attach_outcomes(self.out, [])

    def test_pool_pairing_and_single_all_reference(self):
        cfg = dict(pools=1, k_values=[3, 15])
        rows = []
        for method, k, value in (("All", 40, 5), (PB_GREEDY, 3, 2), (PB_GREEDY, 15, 3),
                                 (PGDM, 3, 3), (PGDM, 15, 7)):
            rows.append(dict(pool=0, seed=11, method=method, K=k, status="ok",
                             **{metric: value for metric in METRICS}))
        summary, paired = estimates(rows, cfg)
        contrasts = versus_all(rows, cfg["k_values"])
        self.assertEqual({(r["method"], r["K"]): r["mean"] for r in contrasts
                          if r["metric"] == "target_payoff_soft" and r["n"]},
                         {(PGDM, 3): -2, (PGDM, 15): 2, (PB_GREEDY, 3): -3, (PB_GREEDY, 15): -2})

        def keep(r):
            return r["pool"] == "aggregate" and r["metric"] == "target_payoff_soft"
        self.assertEqual(sum(keep(r) and r["method"] == "All" for r in summary), 1)
        self.assertEqual({(r["method"], r["K"]): r["mean"] for r in paired if keep(r)},
                         {("All", 3): -2, ("All", 15): 2, (PB_GREEDY, 3): 1, (PB_GREEDY, 15): 4})
