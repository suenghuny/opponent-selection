import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

import run_deep_rl_production as runner
from experiments.baseline_fixed import plan


class ProductionDesign(unittest.TestCase):
    def test_security_contrasts(self):
        from evaluation.extended import contrasts
        args = ({}, [5,10,20], {"alpha": .05}, "ood", [])
        original = contrasts(*args)
        reduced = contrasts(*args, security=False)
        self.assertEqual(len(original)-len(reduced),9)
        self.assertEqual(reduced,[r for r in original if r["family"]!="security"])

    def test_sequence_without_training(self):
        calls = []

        def record(cmd, check):
            self.assertTrue(check)
            game = cmd[cmd.index("--game")+1]
            cfg = json.loads(Path(cmd[cmd.index("--config")+1]).read_text())
            pilot = json.loads(Path(f"configs/deep-rl-{game}-pilot-v2.json").read_text())
            self.assertTrue(cfg["approved"])
            self.assertEqual(cfg["learner_steps"],131072 if game=="slimevolley" else 1048576)
            self.assertEqual(cfg["psro_steps"],1048576)
            self.assertEqual(cfg["stats"],pilot["stats"])
            self.assertNotEqual(cfg["ood"]["root"],pilot["ood"]["root"])
            self.assertNotEqual(cfg["evaluation"]["seed"],pilot["evaluation"]["seed"])
            self.assertTrue(set(cfg["pool_seeds"]).isdisjoint(pilot["pool_seeds"]))
            rows = list(plan(dict(game=game,params=cfg,baselines_v2=True),dict(pool=0)))
            self.assertEqual(len(rows),31)
            self.assertEqual({m for m,k,s in rows}, {
                "All", "Random", "K-medoids-cluster-mass", "Problem-based-Greedy",
                "PGDM-Greedy", "Energy-Distance-Greedy", "BR-Diversity-Greedy",
                "PGDM-Uniform", "Random-PGDM"})
            for k in cfg["k_values"]:
                for method in ("Random","Random-PGDM"):
                    self.assertEqual([s for m,b,s in rows if m==method and b==k],cfg["seeds"])
            calls.append((game,cmd[4]))

        with TemporaryDirectory() as tmp, patch.object(runner,"Path",side_effect=lambda name: (
                Path(tmp)/name if str(name).startswith("results/") else Path(name))), \
                patch.object(runner,"run_stage",side_effect=record), patch("games.deep_rl.make"), \
                patch("experiments.deep_rl.provenance"), patch("sys.argv",["runner"]) as argv:
            runner.main()
            self.assertFalse(calls)
            argv.append("--approve-production")
            runner.main()
        self.assertEqual(calls,[(g,s) for g in ("slimevolley","sumo-ants")
                               for s in "pools payoff singletons select train ood evaluate report".split()])
