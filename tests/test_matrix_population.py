import tempfile
from pathlib import Path
import unittest

import numpy as np

from evaluation import matrix_population as pop


class PopulationTests(unittest.TestCase):
    def test_generator_guard(self):
        meta = {"source_hashes": {"experiments/exp1.py": next(iter(pop.SYMMETRIC))}}
        cfg = dict(policy_counts=[3], population_size=3, concentrations=[.5])
        pop.verify_generator(cfg, meta)
        with self.assertRaisesRegex(ValueError, "symmetric"):
            pop.verify_generator(dict(cfg, concentrations=[[1, 2]]), meta)
        with self.assertRaisesRegex(ValueError, "symmetric"):
            pop.verify_generator(cfg, {"source_hashes": {}})

    def test_mixed_payoffs(self):
        b = np.array([[0., 2.], [-2., 0.]])
        selected, mu = np.array([1., 0.]), np.full(2, .5)
        a = pop.policy_vector([.25, .75], 2, "gp_soft")
        r = pop.performance(a, b, selected, b @ mu, -1.5)
        self.assertEqual(r, dict(train_payoff=-1.5, population_payoff=-.5, oracle=1.,
                                 population_regret=1.5, gap=-1., absolute_gap=1.))
        diag = pop.errors(b, selected, np.array([.75, .25]), mu)
        np.testing.assert_allclose(list(diag.values()), [np.sqrt(.125), np.sqrt(.5), .5, 1.])
        np.testing.assert_array_equal(pop.policy_vector(1, 2, "exact_br"), [0, 1])
        for x in (2, -1, [.5, .4], [1.2, -.2], [np.nan, 1]):
            with self.assertRaises(ValueError):
                pop.policy_vector(x, 2, "exact_br")
        with self.assertRaises(ValueError):
            pop.performance(a, b, selected, b @ mu, 0.)

    def test_aggregation_and_pairing(self):
        rows = []
        for seed in range(3):
            for opt in pop.OPTIMIZERS:
                for method in pop.METHODS:
                    for k in ((35,) if method == "All" else pop.BUDGETS):
                        for rep in range(seed+1 if method == "Random" else 1):
                            value = seed+rep if method == "Random" else seed
                            rows.append(dict(instance=str(seed), family="random", m=4, instance_seed=seed,
                                             method=method, optimizer=opt, K=k, **dict.fromkeys(pop.METRICS, value)))
        tables = pop.summaries(rows)
        random = next(r for r in tables["summary"] if r["method"] == "Random")
        self.assertEqual(random["population_payoff"], 1.5)
        pairs = pop.paired(tables["instances"])
        self.assertEqual(len(pairs), 48)
        for row in pairs:
            self.assertGreaterEqual(row["p_holm"], row["p_two_sided"])
            if row["competitor"] == "Random":
                self.assertEqual(row["mean_difference"], -.5)
                self.assertEqual(row["losses"], 2)
            else:
                self.assertEqual(row["ties"], 3)
                self.assertEqual(row["p_two_sided"], 1.)
        with tempfile.TemporaryDirectory() as tmp:
            for name, data in dict(tables, runs=rows).items():
                pop.save_csv(Path(tmp)/f"{name}.csv", data)
            pop.verify_csv(Path(tmp))
            random["population_payoff"] = 5
            pop.save_csv(Path(tmp)/"summary.csv", tables["summary"])
            with self.assertRaisesRegex(ValueError, "Aggregation"):
                pop.verify_csv(Path(tmp))

    def test_validation_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp)/"test.npz"
            np.savez(file, B=np.array([[0., 1.], [-1., 0.]]), policies=np.array([[1., 0.], [.3, .7]]))
            item = dict(records=[dict(optimizer=x) for x in pop.OPTIMIZERS], training=dict(family="random"))
            cfg = dict(policy_counts=[1, 2], population_size=3, concentrations=[.1, 5.])
            result = pop.monte_carlo(("test", item, file), cfg, [.5, -.2])
            self.assertEqual(result["policies"], 2)
