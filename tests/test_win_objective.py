import unittest
import numpy as np

from experiments.leduc_win import solve, outcomes
from games.leduc import leduc
from games.win_tree import WinTree
from gp.evolution import evolve
from gp.policy import probabilities


class WinObjectiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        g = cls.game = leduc()
        cls.tree = WinTree(g)
        cls.tables = np.stack([g.uniform, np.eye(3)[g.mask.argmax(axis=1)],
                               probabilities(("pair", "raises", "to_call"), g)])
        cls.reaches, cls.coeff = g.win_coefficients(cls.tables)

    def test_both_seats_and_mixtures(self):
        g = self.game
        for policy in self.tables:
            reach = g.realization(policy)
            values = g.outcomes(reach, self.reaches)
            np.testing.assert_allclose(values[:, :, :3].sum(axis=2), 1)
            np.testing.assert_allclose(reach @ self.coeff, values[:, :, 0].mean(axis=1), atol=1e-12)
            q = np.array([.4, .5, .1])
            for seat in (0, 1):
                self.assertAlmostEqual(q @ values[:, seat, 0], self.tree.value(self.tables, q, seat, policy))
        self.assertGreater(values[2, 0, 1], 0)

    def test_training_optimal_and_target_independent(self):
        p = np.array([0., 1., 0.])
        q = np.full(3, 1/3)
        def br(target):
            return solve(self.game, self.tree, self.tables, self.reaches, self.coeff, p, target)
        first, second = br(p), br(q)
        self.assertEqual(first["actions"], second["actions"])
        self.assertLess(second["tree_error"], 1e-10)
        self.assertGreaterEqual(second["target_optimistic"], second["target_pessimistic"])
        self.assertAlmostEqual(first["target_win"], second["train_win"])

    def test_gp_fitness(self):
        cfg = dict(population=6, generations=2, tournament=2, elites=1, max_depth=4,
                   crossover=.8, diagnostic_interval=1)
        p = np.array([.75, 0., .25])
        result, state = evolve(self.game, self.coeff, p, 11, cfg, 1.)
        for mode in ("soft", "hard"):
            policy = probabilities(state["champion"], self.game, mode == "hard")
            row = outcomes(self.game, self.reaches, policy, p, np.full(3, 1/3))
            if mode == "soft":
                self.assertAlmostEqual(row["train_win"], result["train_fitness"])
            self.assertAlmostEqual(row["target_win"], result["target_payoff_"+mode])


class MatrixWinTests(unittest.TestCase):
    def test_positive_pair_and_expected_payoff_disagree(self):
        from experiments.matrix_win import win_response
        b = np.array([[0., 1., 0.], [-1., 0., .1], [0., -.1, 0.]])
        policies = np.eye(3)
        q = np.array([0., .2, .8])
        self.assertEqual(int((b @ q).argmax()), 0)
        row = win_response(b, policies, q, q)
        self.assertEqual(row["action"], 1)
        self.assertAlmostEqual(row["target_win"], .8)
        self.assertAlmostEqual(row["target_draw"], .2)
        self.assertAlmostEqual(row["target_loss"], 0.)
        # A stochastic column still represents a draw of a pure action.
        mixed = win_response(b, q[:, None], np.ones(1), np.ones(1))
        self.assertAlmostEqual(mixed["target_win"], .8)
        self.assertNotEqual(mixed["target_win"], float((b @ q)[1] > 0))

    def test_ties_dont_use_target(self):
        from experiments.matrix_win import win_response
        b = np.array([[0., 1., 0.], [-1., 0., .1], [0., -.1, 0.]])
        row = win_response(b, np.eye(3), np.array([1., 0., 0.]), np.array([0., 0., 1.]))
        self.assertEqual(row["action"], 0)
        self.assertEqual(row["ties"], 3)
        self.assertEqual((row["target_pessimistic"], row["target_optimistic"]), (0., 1.))
        self.assertEqual(row["target_win"], 0.)

    def test_match_by_pool_and_seed(self):
        from evaluation.win_report import matched
        single = {("a", None): .5, ("b", None): .25}
        random = {("a", "1"): .25, ("a", "2"): .75, ("c", "3"): .5}
        self.assertEqual(matched(single, random), {("a", "1"): .25, ("a", "2"): -.25})
        self.assertEqual(matched(random, {("a", "1"): .5}), {("a", "1"): -.25})


class FrozenArtifactsTests(unittest.TestCase):
    def test_reject_changed_results_and_objective(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from experiments.exp1 import save_json
        from experiments.exp2 import digest
        from evaluation.win_report import report
        from experiments.leduc_win import win_data

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            index = root/"runs.csv"
            index.write_text("original")
            meta = dict(training_objective="win_probability", selection_objective="expected_payoff",
                        optimizer="matrix_br", runs_hash=digest(index))
            save_json(root/"metadata.json", dict(meta, training_objective="expected_payoff"))
            with self.assertRaisesRegex(ValueError, "native win-rate"):
                report(root)
            save_json(root/"metadata.json", meta)
            index.write_text("changed")
            with self.assertRaisesRegex(ValueError, "Changed"):
                report(root)
            from unittest.mock import patch
            with patch("experiments.leduc_win.load_pool", return_value=([], {"pool_hash": "p"})):
                with self.assertRaisesRegex(ValueError, "Objective"):
                    win_data(root, "p", "expected_payoff")

    def test_matrix_saved_only_and_checkpoint_integrity(self):
        import csv
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from experiments.exp1 import run as baseline
        from experiments.exp2 import read, save_json
        from experiments.matrix_win import run

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            old = root/"old"
            cfg = read(Path(__file__).parents[1]/"configs/exp1-expanded.json")
            cfg.update(families=["random"], action_counts=[4], population_size=8, policy_counts=[2]*4,
                       k_values=[3], instance_seeds=[11], random_replicates=2,
                       scatter=dict(action_count=4, k=3))
            baseline(cfg, old, methods=["Random", "All"])
            with patch("experiments.matrix_win.kmedoids", side_effect=AssertionError):
                run(old, root/"new")
            with (root/"new/runs.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 3)
            self.assertEqual({r["selection_source"] for r in rows}, {"saved"})
            from selection.exp1 import SolverFailure
            with patch("experiments.matrix_win.kmedoids", side_effect=SolverFailure("test", 1, "limit")):
                run(old, root/"optional", complete=True)
            failures = read(root/"optional/metadata.json")["failures"]
            self.assertEqual(failures[0]["method"], "K-medoids-cluster-mass")
            file = next((old/"raw/checkpoints").glob("*Random*"))
            doc = read(file)
            doc["distribution"]["weights"] = [1/8]*8
            save_json(file, doc)
            with self.assertRaisesRegex(ValueError, "checkpoint mismatch"):
                run(old, root/"bad")

    def test_recovery_requires_exact_historical_hash(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from zipfile import ZipFile
        from experiments.exp2 import digest, reduce_opponents, save_json
        from experiments.win_inputs import recover

        cfg = dict(seeds=[11], selection_seed=519, solver_time_limit_seconds=1)
        a = np.zeros((40, 40))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root/"pool-0/runs/Random-k3-s11"
            folder.mkdir(parents=True)
            file = root/"selection-Random-k3-s11.json"
            save_json(root/"metadata.json", dict(config=cfg))
            selected = reduce_opponents(a, "Random", 3, 0, 11, cfg)
            selected.update(matrix_hash="m", uses=1)
            save_json(file, selected)
            expected = digest(file)
            save_json(folder/"result.json", dict(fingerprint=digest(root/"metadata.json"), status="ok",
                      pool_hash="p", selection_hash=expected, selection_seconds=selected["selection_seconds"]))
            with ZipFile(root/"backup.zip", "w") as archive:
                archive.write(file, "pool-0/"+file.name)
            with patch("experiments.win_inputs.load_matrix", return_value=(a, dict(matrix_hash="m"))):
                recover(root, file, cfg, 0, "Random", 3, 11, None)
                self.assertEqual(digest(file), expected)
                with self.assertRaisesRegex(ValueError, "Cannot verify"):
                    recover(root, file, dict(cfg, selection_seed=51), 0, "Random", 3, 11, None)
            recover(root, file, cfg, 0, "Random", 3, 11, root/"backup.zip")
            self.assertEqual(digest(file), expected)

    def test_check_gp_reference_and_champion(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from evaluation.win_report import check_champions
        from experiments.exp1 import save_json
        from experiments.exp2 import digest, archive
        from experiments.leduc_win import train
        from gp.evolution import initialize
        from hashlib import sha256

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"pool-0").mkdir()
            game = leduc()
            archive(root/"pool-0/pool.npz", tables=np.stack([game.uniform]*40), keys=game.keys)
            pool_hash = digest(root/"pool-0/pool.npz")
            save_json(root/"pool-0/pool.json", dict(pool_hash=pool_hash))
            cfg = dict(pools=1, population=6, generations=1, tournament=2, elites=1, max_depth=4,
                       crossover=.8, diagnostic_interval=1)
            save_json(root/"metadata.json", cfg)
            (root/"runs.csv").write_text("prior")
            meta = dict(optimizer="gp", fingerprints=[digest(root/"metadata.json")],
                        indices=[digest(root/"runs.csv")])
            identity = dict(pool=0, method="All", K=40, seed=11, gp_seed=11, pool_hash=pool_hash,
                            selection_hash="s", training_objective="win_probability")
            p = np.full(40, 1/40)
            initial = sha256(repr(initialize(11, cfg)).encode()).hexdigest()
            job = (root, root, cfg, identity, p, 1., initial)
            row = train(job)
            with patch("experiments.leduc_win.evolve", side_effect=AssertionError):
                self.assertEqual(train(job), row)
            with (patch("evaluation.exp2_exact_br.inputs", return_value=(cfg, {})),
                  patch("experiments.leduc_win.selections", return_value=[
                      (identity, p, [dict(seed=11, initial_hash=initial)])])):
                result = check_champions(root, meta, [row], [root])
                self.assertEqual(result["seat_checks"], 8)
                row["train_seat0_soft"] += .01
                with self.assertRaisesRegex(ValueError, "validation failed"):
                    check_champions(root, meta, [row], [root])
