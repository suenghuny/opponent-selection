from pathlib import Path
import unittest
import numpy as np

from evaluation import leduc_ood as ev
from population import leduc_ood as gen
from population.leduc_nfsp import train


class OODTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = gen.leduc()
        cls.cfg = gen.read(Path(__file__).parents[1]/"configs/leduc-ood.json")["families"]

    def test_all_generators_small(self):
        game = self.game
        tables = [gen.cfr(game, f, [2])[0][0] for f in gen.FAMILIES[:2]]
        for f in gen.FAMILIES[3:]:
            tables.append(gen.generate_one((f, 0, 55, self.cfg[f]))[0])
        mini = dict(self.cfg["NFSP"], batch=4, warmup=4, anticipatory=.5, replay=32, reservoir=16,
                    target_every_updates=5)
        table, updates = train(game, mini, 123, 60)
        self.assertTrue(all(x["average_updates"] > 0 for x in updates))
        tables.append(table)
        gen.distinct(np.stack(tables), np.stack([game.uniform]), 1e-10)
        with self.assertRaisesRegex(ValueError, "duplicates"):
            gen.distinct(np.stack(tables), np.stack([table]), 1e-10)
        with self.assertRaisesRegex(ValueError, "duplicates"):
            gen.distinct(np.stack(tables+[table]), [], 1e-10)

    def test_seats(self):
        game = self.game
        a,b = [gen.random_table(game, seed, .4) for seed in (1,2)]
        _, coeff = game.coefficients([b])
        pair = ev.seat_payoffs(game, game.realization(a)[None,:], coeff)[0,0]
        np.testing.assert_allclose(pair, ev.reference(game, a, b), atol=1e-10, rtol=0)

    def test_pool_weight_and_sign(self):
        rows = []
        for i in range(3):
            for opt in ev.OPTIMIZERS:
                for method in ev.METHODS:
                    for _ in range(i+1 if method == "Random" else 1):
                        values = np.arange(120.) + i + (method == ev.PGDM)
                        rows.append(dict(instance=str(i), optimizer=opt, method=method,
                                         K=40 if method == "All" else 3, **ev.metrics(values, 1.)))
        tables = ev.reports(rows, [3], 1e-9)
        for row in tables["paired_comparisons"]:
            self.assertEqual(row["mean_difference"], 1.)
            self.assertEqual(row["wins"], 3)
        r = next(r for r in tables["summary"] if r["method"] == "Random")
        self.assertEqual(r["minimum_family"], 10.5)
        self.assertEqual(r["id_minus_ood"], -59.5)
