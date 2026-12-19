import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pyspiel

from experiments.exp2 import (MEDOIDS, PB_GREEDY, PGDM, execute, read, reduce_opponents, restore)
from games.leduc import leduc
from gp.evolution import breed, evolve, initialize
from gp.policy import probabilities
from gp.trees import depth, score
from population.leduc import generate, matrix, specifications
from selection.exp1 import Solver, SolverFailure, pgdm_greedy, problem_based_greedy


CFG = json.loads((Path(__file__).resolve().parents[1]/"configs/exp2-pilot.json").read_text())


def recursive(game, tables):
    def visit(state):
        if state.is_terminal():
            return state.returns()[0]
        if state.is_chance_node():
            return sum(p*visit(state.child(a)) for a, p in state.chance_outcomes())
        i = indices[state.information_state_string()]
        probs = tables[state.current_player()][i]
        return sum(probs[a]*visit(state.child(a)) for a in state.legal_actions())
    indices = {key: i for i, key in enumerate(game.keys)}
    return visit(game.game.new_initial_state())


class Exp2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = leduc()
        cls.specs = list(specifications(0, dict(CFG, iterations=[4]*4)))
        cls.tables = np.stack([generate(s)[0] for s in cls.specs[:7]])
        cls.a, _, cls.info = matrix(cls.tables)
        cls.coeff = cls.game.coefficients(cls.tables)[1]

    def test_pool_independence_and_reproduction(self):
        specs = [s for pool in range(3) for s in specifications(pool, CFG)]
        self.assertEqual(len(specs), 120)
        self.assertEqual(len({s["seed"] for s in specs if s["iterations"]}), 105)
        np.testing.assert_array_equal(generate(self.specs[5])[0], self.tables[5])
        perturbed = self.specs[-1]
        base = generate(dict(perturbed, epsilon=0))[0]
        np.testing.assert_allclose(generate(perturbed)[0], .6*base+.4*self.game.uniform)
        self.assertEqual(len(set(self.game.keys)), 936)
        for table in self.tables:
            self.game.validate(table)

    def test_exact_evaluator_reference_and_roles(self):
        left, right = self.tables[0], self.tables[5]
        ab = recursive(self.game, [left, right])
        ba = recursive(self.game, [right, left])
        self.assertAlmostEqual(self.a[0, 5], (ab-ba)/2)
        np.testing.assert_allclose(self.a, -self.a.T, atol=1e-10)
        self.assertLess(max(abs(self.a.diagonal())), 1e-10)
        self.assertEqual(self.info["matrix_payoff_evals"], 49)
        self.assertEqual(len(self.game.reward), 5520)

    def test_hidden_mixture_best_response(self):
        game = self.game
        q = np.array([.7, .3])
        tables = self.tables[[1, 3]]
        br = game.best_response(tables, q)
        naive = game.policy(.7*tables[0]+.3*tables[1])
        wrong = [pyspiel.TabularBestResponse(game.game, r, naive).value("") for r in (0, 1)]
        self.assertGreater(max(abs(br-wrong)), 1e-5)
        np.testing.assert_allclose(game.best_response([game.uniform], np.ones(1)), [2.0875, 2.65972222222])
        self.assertTrue(np.all(self.a.mean(axis=1) <= self.info["optimum"]+1e-9))

    def test_features_and_masking(self):
        # The adapter checks every occurrence of every information state at construction.
        game = self.game
        from games.leduc import features
        root = game.game.new_initial_state().child(1)
        self.assertEqual(features(root.child(2)), features(root.child(5)))
        np.testing.assert_allclose(probabilities((100., 100., 100.), game), game.uniform)
        hard = probabilities((0., 0., 0.), game, True)
        np.testing.assert_array_equal(hard.argmax(axis=1), game.mask.argmax(axis=1))
        game.validate(probabilities((100., -100., 0.), game))
        self.assertEqual(score(("/", 2., 1e-10), game.x), 2.)
        self.assertEqual(score(("*", 99., 99.), game.x), 100.)
        with self.assertRaises(ValueError):
            score(float("nan"), game.x)

    def test_reduction_and_failure(self):
        for method, selector in ((PGDM, pgdm_greedy), (PB_GREEDY, problem_based_greedy)):
            row = reduce_opponents(self.a, method, 3, 0, None, CFG)
            expected = selector(self.a, np.ones(7)/7, 3, Solver(1e-9, 30))
            np.testing.assert_allclose(row["weights"], expected.probabilities)
            self.assertAlmostEqual(row["objective"], expected.objective)
        for method in ("Random", MEDOIDS, PB_GREEDY, PGDM, "All"):
            row = reduce_opponents(self.a, method, 7, 0, 11, CFG)
            np.testing.assert_allclose(row["weights"], np.ones(7)/7)
        with patch("experiments.exp2.kmedoids", side_effect=SolverFailure("test", 1, "timeout")):
            failed = reduce_opponents(self.a, MEDOIDS, 3, 0, None, CFG)
            self.assertEqual(failed["status"], "1")
            self.assertNotIn("weights", failed)

    def test_depth_elites_and_seed(self):
        pop = initialize(11, CFG)
        self.assertEqual(pop, initialize(11, CFG))
        self.assertNotEqual(pop, initialize(12, CFG))
        for i in range(20):
            children = breed(pop, np.zeros(len(pop)), CFG, random.Random(i))
            self.assertEqual(children[:2], pop[:2])
            self.assertLessEqual(max(depth(t) for individual in children for t in individual), 8)
            pop = children

    def test_resume_rng_costs_and_same_champion(self):
        p = np.array([.8, 0, .2, 0, 0, 0, 0])
        def run(cfg, **kwargs):
            return evolve(self.game, self.coeff, p, 11, cfg, self.info["optimum"], **kwargs)
        result, state = run(CFG)
        sparse, sparse_state = run(dict(CFG, diagnostic_interval=4))
        self.assertEqual(state["champions"], sparse_state["champions"])
        self.assertEqual(result["initial_hash"], sparse["initial_hash"])
        _, partial = run(dict(CFG, generations=2))
        serialized = json.loads(json.dumps(dict(partial, cache=list(partial["cache"].items()))))
        resumed, continued = run(CFG, state=restore(serialized))
        self.assertEqual(continued["champion"], state["champion"])
        self.assertEqual(continued["cache"], state["cache"])
        self.assertEqual(result["training_payoff_evals"], 2*len(state["cache"]))
        self.assertEqual(result["diagnostic_payoff_evals"], 6*20*7)
        for mode in ("soft", "hard"):
            table = probabilities(state["champion"], self.game, mode == "hard")
            values = np.einsum("i,ij->j", self.game.realization(table), self.coeff)
            self.assertAlmostEqual(values.mean(), result["target_payoff_"+mode])
            self.assertAlmostEqual(resumed["target_payoff_"+mode], values.mean())
            self.assertGreaterEqual(result["target_regret_"+mode], 0)
            if mode == "soft":
                self.assertAlmostEqual(result["train_fitness"], .8*values[0]+.2*values[2])

    def test_stage_guards(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            cfg = dict(CFG, iterations=[1]*4)
            execute("exp2-pool", cfg, path, 1)
            original = read(path/"pool-0/pool.json")
            execute("exp2-pool", cfg, path, 1)
            self.assertEqual(original, read(path/"pool-0/pool.json"))
            with self.assertRaises(ValueError):
                execute("exp2-pool", CFG, path, 1)
            (path/"pool-0/pool.npz").write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                execute("exp2-matrix", cfg, path, 1)
