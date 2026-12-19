import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.exp1 import METHODS, trial
from main import main
from selection.exp1 import PB_GREEDY, PGDM, Solver


class Exp1MethodsTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cfg = json.loads((Path(__file__).resolve().parents[1]/"configs/exp1-smoke.json").read_text())
        cfg.update(instance_seeds=[11], k_values=[3], random_replicates=1)
        self.config = self.root / "config.json"
        self.config.write_text(json.dumps(cfg))

    def execute(self, folder, *methods):
        output = self.root / folder
        args = ["exp1", "--config", str(self.config), "--output", str(output)]
        if methods:
            args.extend(["--methods", *methods])
        main(args)
        with (output/"raw/runs.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        return json.loads((output/"metadata.json").read_text()), rows

    def test_greedy_only_never_calls_milp(self):
        with (patch.object(Solver, "mip", side_effect=AssertionError("unexpected MILP")) as mip,
              patch("selection.exp1.milp", side_effect=AssertionError("unexpected HiGHS MILP")) as milp,
              patch("experiments.exp1.trial", wraps=trial) as trials):
            meta, rows = self.execute("pair", PB_GREEDY, PGDM)
            self.assertEqual([call.args[1] for call in trials.call_args_list], [PGDM, PB_GREEDY])
            self.assertEqual(meta["config"]["methods"], [PGDM, PB_GREEDY])
            self.assertEqual(meta["methods"], [PGDM, PB_GREEDY])
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["solver_status"], "ok")
                self.assertEqual(row["milp_calls"], "0")
                self.assertEqual(row["config_hash"], meta["config_hash"])
            same, _ = self.execute("pair", PGDM + "," + PB_GREEDY, PGDM)
            self.assertEqual(same["config_hash"], meta["config_hash"])
            self.assertEqual(trials.call_count, 2)
            with self.assertRaisesRegex(ValueError, "different configuration"):
                self.execute("pair", PGDM)
            single, _ = self.execute("single", PGDM)
            self.assertNotEqual(single["config_hash"], meta["config_hash"])
            mip.assert_not_called()
            milp.assert_not_called()

    def test_default_and_independent_cluster_methods(self):
        meta, rows = self.execute("default_methods")
        self.assertEqual(meta["methods"], list(METHODS))
        self.assertEqual({r["method"] for r in rows}, set(METHODS))
        for name in ("Proposed", "K-medoids-cluster-mass", "All"):
            with patch("experiments.exp1.trial", wraps=trial) as trials:
                _, subset = self.execute(name, name)
                self.assertEqual(trials.call_count, 1)
                self.assertEqual(subset[0]["method"], name)
                original = next(row for row in rows if row["method"] == name)
                for key in ("radius", "w1", "max_gap_error", "target_regret"):
                    self.assertAlmostEqual(float(original[key]), float(subset[0][key]))

    def test_report_only_selected_methods(self):
        from matplotlib import pyplot as plt
        for folder, methods in (("single", [PB_GREEDY]), ("pair", [PGDM, PB_GREEDY]), ("all_only", ["All"])):
            self.execute(folder, *methods)
            out = self.root / folder
            with patch("evaluation.exp1_report.save_figure", side_effect=lambda fig, path: plt.close(fig)):
                main(["exp1-report", "--output", str(out)])
            self.assertNotIn("Exact benchmark", (out/"report.md").read_text())
            self.assertFalse((out/"statistics/distance_ablation.csv").exists())
            with (out/"statistics/summary.csv").open() as stream:
                self.assertEqual({r["method"] for r in csv.DictReader(stream)}, set(methods))
            paired = out/"statistics/paired_comparisons.csv"
            if len(methods) == 1:
                self.assertFalse(paired.exists())
            else:
                with paired.open() as stream:
                    self.assertEqual({(r["method"], r["reference"]) for r in csv.DictReader(stream)},
                                     {(PGDM, PB_GREEDY)})

    def test_invalid_method_does_not_start_run(self):
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            self.execute("bad", "unknown-method")
        self.assertFalse((self.root/"bad").exists())
