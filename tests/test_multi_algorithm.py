import json
import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from importlib.util import find_spec

import numpy as np
import torch


@unittest.skipUnless(find_spec("cma") and find_spec("stable_baselines3") and find_spec("slimevolleygym"),
                     "optional multi-algorithm dependencies")
class Multi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments import multi_algorithm, multi_run
        cls.cli, cls.runner = multi_algorithm, multi_run
        torch.set_num_threads(1)

    def test_design(self):
        c = self.cli
        p = c.plan(0, {})
        with self.assertRaises(ValueError):
            c.validate(p)
        p = c.plan(0, dict.fromkeys(c.METHODS, 50000))
        c.validate(p)
        seeds = {r["seed"] for r in p["runs"]}
        self.assertEqual(len(seeds), 10)
        self.assertTrue(seeds.isdisjoint({721, *range(10000,30000)}))
        self.assertTrue(seeds.isdisjoint(r["seed"] for r in c.plan(1,{})["runs"]))
        self.assertEqual(c.markers(5000000), {"3500000":70,"4000000":80,"4500000":90,"5000000":100})
        p["runs"][1]["seed"] = p["runs"][0]["seed"]
        with self.assertRaises(ValueError):
            c.validate(p)

    def test_frozen_champion(self):
        from algorithms.multi_ppo import ChampionEnv, create, frozen, promote
        env = ChampionEnv()
        obs, _ = env.reset(seed=19)
        model = create(dict(method="ppo-selfplay", seed=19))
        old = env.active
        self.assertFalse(promote(env, model, .5))
        self.assertTrue(promote(env, model, .51))
        self.assertIs(old, env.active)
        env.reset()
        self.assertIs(env.active, env.champion)
        actor = frozen(model)
        for obs in np.random.default_rng(1).normal(size=(50,12)).astype("float32"):
            probs = model.policy.get_distribution(torch.tensor(obs[None])).distribution.probs
            np.testing.assert_allclose(actor.output(obs), probs.detach().numpy()[0], atol=1e-6)
            np.testing.assert_equal(actor.act(obs), model.predict(obs, deterministic=True)[0])
        with self.assertRaises(ValueError):
            actor.layers[0][0][0,0] = 1
        with torch.no_grad():
            model.policy.action_net.bias.add_(1.)
        self.assertEqual(actor.policy_hash, env.champion.policy_hash)
        self.assertNotEqual(actor.policy_hash, frozen(model).policy_hash)

    def test_ga_and_roles(self):
        from algorithms.multi_evolution import Tournament
        from evaluation.multi_slime import Actor, match
        g = Tournament(dict(seed=1))
        old = g.population.copy()
        g.update(0,1,0)
        self.assertFalse(np.array_equal(old[0], g.population[0]))
        np.testing.assert_equal(old[1:], g.population[1:])
        g.update(0,1,1)
        self.assertEqual(g.streak[:2].tolist(), [0,1])
        g.update(1,0,-1)
        self.assertEqual(g.streak[:2].tolist(), [1,2])
        a,b = Actor("rnn"), Actor("bits")
        x, y = match(a,b,13), match(b,a,13,1)
        self.assertEqual(x["payoff"], -y["payoff"])
        self.assertEqual(x["scored"], y["conceded"])
        self.assertEqual(x["length"], y["length"])

    @unittest.skipUnless(os.getenv("SLIME_UPSTREAM"), "upstream checkout")
    def test_original(self):
        from slimevolleygym import mlp
        from policies.multi_slime import public, ZOO
        root = Path(os.environ["SLIME_UPSTREAM"])
        with patch.object(np, "product", np.prod, create=True):
            for method in ("cma","cma-selfplay","ga-selfplay"):
                actor = public(root,method)
                original = mlp.Model(mlp.games["slimevolleylite" if method=="ga-selfplay" else "slimevolley"])
                original.set_model_params(json.loads((root/"zoo"/ZOO[method]).read_text())[0])
                for obs in np.random.default_rng(1).normal(size=(100,12)):
                    np.testing.assert_equal(actor.act(obs), original.predict(obs)>0)

    def test_resume(self):
        from experiments.multi_run import Run, train, read
        c = self.cli
        with TemporaryDirectory() as tmp, patch.object(Run,"monitor"):
            for idx, method in enumerate(c.METHODS):
                cfg = c.config(method, 20000+idx,"smoke",c.SMOKE[method])
                a,b = [Path(tmp)/method/name for name in ("straight","split")]
                train(a,cfg,False)
                train(b,cfg,False,4600 if method.startswith("ppo") else 1)
                train(b,cfg,True)
                x,y = [read(root/"status.json") for root in (a,b)]
                for key in ("unit","steps","games","promotion_steps"):
                    self.assertEqual(x[key],y[key])
                self.assertEqual(x["policies"][-1]["policy_hash"],y["policies"][-1]["policy_hash"])
                if method.startswith("ppo"):
                    self.assertNotEqual(x["policies"][0]["policy_hash"],x["policies"][-1]["policy_hash"])
                    if method == "ppo-selfplay":
                        self.assertTrue(x["promotions"][0]["promoted"])
                else:
                    def state(root, entry):
                        return pickle.loads((root/"resume"/entry["restart"]).read_bytes())[0]
                    ga = method.startswith("ga")
                    def params(obj):
                        return obj.population if ga else obj.es.mean
                    initial = (self.runner.Tournament if ga else self.runner.Evolution)(cfg)
                    np.testing.assert_equal(params(state(a,x)),params(state(b,y)))
                    self.assertFalse(np.array_equal(params(initial),params(state(a,x))))
                with self.assertRaises(FileExistsError):
                    train(b,cfg,False)

    def test_rejection_and_paired_errors(self):
        from evaluation.multi_population import quality_status, diversity
        plan = self.cli.plan(0,{})
        self.assertEqual(quality_status(dict(duplicate=True,eligible=False),
                         {"random":dict(payoff=1,win=.4)},plan),
                         ["duplicate","no_record","random_payoff","random_win"])
        with TemporaryDirectory() as tmp:
            cycle = np.array([[0.,1,-1],[-1,0,1],[1,-1,0]])
            entries = [dict(id=str(i),method=m) for i,m in enumerate(("a","b","b"))]
            payoff, se = diversity(np.stack([cycle,3*cycle],axis=2), entries, Path(tmp))
            np.testing.assert_equal(payoff,2*cycle)
            np.testing.assert_equal(se,abs(cycle))
            result = json.loads(Path(tmp,"diversity_summary.json").read_text())
            self.assertEqual(result["cycle_count"],1)
            self.assertEqual(result["within"]["count"],1)

    def test_cma_bonus_only_in_training(self):
        from algorithms.multi_evolution import Evolution
        from policies.multi_slime import Actor, mlp
        from evaluation.multi_slime import match, panel, summary
        from evaluation.multi_population import ordered
        cfg = self.cli.config("cma", 20001, "smoke", 3)
        engine = Evolution(cfg)
        params = np.zeros(743)
        actor, other = mlp(params, "cma"), Actor("rnn")
        game = match(actor, other, 7)
        fitness, steps = engine.fitness(params, 7)
        self.assertEqual(steps, game["length"])
        self.assertAlmostEqual(fitness, game["scored"] - game["conceded"] + .01 * steps)
        games = panel(actor, other, 2, 50000000000)
        native = np.mean([r["scored"] - r["conceded"] for r in games])
        self.assertEqual(summary(games)["payoff"], native)
        with TemporaryDirectory() as tmp:
            entries = [dict(id=name,method=name) for name in ("cma","rnn")]
            ordered(Path(tmp), entries, [actor, other], 2)
            with np.load(Path(tmp,"payoff/game.npz")) as data:
                self.assertEqual(data["payoff"][0,1], native)
