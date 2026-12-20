import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.baseline_fixed import selections, plan
from experiments.baselines import configuration
from selection.exp1 import Solver, SolverFailure, pgdm_fixed_support, PGDM
from selection.extended import (geometry, energy, simplex, greedy_energy, diversity, diagnostics,
                                ablate, ED, DIV, UNIFORM, RANDOM_LP)


class Extended(unittest.TestCase):
    def setUp(self):
        self.solver = Solver(1e-9,30)
        self.g = np.array([[0.,3,3,0],[0.,0,4,4]])
        self.p = np.array([.1,.2,.3,.4])

    def test_leduc_size_random_pgdm_strict_arithmetic(self):
        from selection.exp1 import pgdm_greedy, problem_based_greedy

        rng = np.random.default_rng(11)
        a = rng.uniform(-1, 1, (40, 40))
        g = a - a.T
        p = np.full(40, 1/40)
        ids = [23, 38, 1]
        uniform = np.zeros(40)
        uniform[ids] = 1/3
        parent = dict(selected_ids=ids, weights=uniform.tolist(), selection_id="random")
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            selected, q, info = ablate(RANDOM_LP, parent, g, p, self.solver)
            for greedy in (pgdm_greedy, problem_based_greedy):
                result = greedy(g, p, 2, self.solver)
                self.assertTrue(np.isfinite(result.objective))
        self.assertEqual(selected, ids)
        self.assertTrue(np.isfinite(q).all() and q.min() >= 0)
        self.assertAlmostEqual(q.sum(), 1.)
        self.assertTrue(set(np.flatnonzero(q)) <= set(ids))
        gap = np.ptp(np.sum(g * (q-p), axis=1))
        self.assertAlmostEqual(info["objective"], gap, delta=1e-9)
        self.assertLessEqual(gap, np.ptp(np.sum(g * (uniform-p), axis=1))+1e-9)

    def test_archive_code_compatibility_is_pinned(self):
        from experiments.baselines import compatible_archive_code
        original = "62f6492e89908cc50a07a5a3c1683982f80237905f291f7503408aa2621c62e0"
        self.assertTrue(compatible_archive_code("selection/exp1.py", original))
        self.assertFalse(compatible_archive_code("selection/static.py", original))
        with patch("experiments.baselines.digest", return_value="unreviewed"):
            self.assertFalse(compatible_archive_code("selection/exp1.py", original))

    def test_energy(self):
        g,p = self.g,self.p
        ids,q,log = greedy_energy(g,p,3,self.solver)
        d,c = geometry(g)
        self.assertEqual(d[0,2],5)
        for r in range(4):
            _,anchor = geometry(g,r)
            self.assertAlmostEqual(energy(d,p,q),.5*(p-q) @ anchor @ (p-q))
        prefix = []
        last = np.inf
        for step in log["history"]:
            candidates = [(simplex(d,c,p,prefix+[j],self.solver)[1],j) for j in range(4) if j not in prefix]
            prefix.append(min(candidates)[1])
            self.assertEqual(step["selected_ids"],prefix)
            self.assertLessEqual(step["objective"],last+1e-9)
            self.assertAlmostEqual(sum(step["weights"]),1)
            last = step["objective"]
        self.assertEqual(ids,prefix)
        self.assertEqual(log["qp_calls"],5)
        self.assertEqual(greedy_energy(np.zeros_like(g),p,3,self.solver)[0],[0,1,2])
        np.testing.assert_array_equal(greedy_energy(g,p,4,self.solver)[1],p)

    def test_bad_kkt(self):
        with patch("selection.extended.minimize",return_value=SimpleNamespace(success=True,x=np.array([1.,0.]))):
            with self.assertRaises(SolverFailure):
                greedy_energy(self.g,self.p,2,self.solver)

    def test_rank(self):
        h = np.diag([1.,2.,0.,0.])
        h[2] = h[1]
        ids,q,log = diversity(h,4)
        self.assertEqual(ids,[1,0,2,3])
        self.assertEqual(log["zero_steps"],[3,4])
        np.testing.assert_array_equal(q,np.full(4,.25))
        self.assertEqual(diversity(h*0,3)[0],[0,1,2])
        self.assertIsNone(diagnostics(h*0,geometry(h*0)[0],self.p,q)["reversal_rate"])

    def test_dependencies(self):
        cfg = configuration("baseline-fixed","leduc",Path("configs/baselines-leduc-smoke-v2.json"))
        cfg["params"]["k_values"] = [1,2,4]
        p = np.full(4,.25)
        g = np.diag([1.,2.,3.,4.])
        data = dict(A=g,target_weights=p,pool=g,H=g,prep=dict(prep_seconds=1.))
        inst = dict(pool=0)
        rows = {(r["method"],r["K"],r["selection_seed"]):r for r,_ in selections(cfg,inst,data)}
        self.assertEqual(set(rows),set(plan(cfg,inst)))
        self.assertTrue(all(r["status"]=="ok" for r in rows.values()))
        for k in [1,2,4]:
            for seed in cfg["params"]["seeds"]:
                parent = rows["Random",k,seed]
                child = rows[RANDOM_LP,k,seed]
                self.assertEqual(child["parent_hash"],parent["selection_id"])
                self.assertEqual(child["selected_ids"],parent["selected_ids"])
                q,_ = pgdm_fixed_support(g,g @ p,parent["selected_ids"],self.solver)
                np.testing.assert_array_equal(child["weights"],q)
                self.assertLessEqual(child["B_G"],parent["B_G"]+1e-9)
            self.assertEqual(rows[UNIFORM,k,None]["selected_ids"],rows[PGDM,k,None]["selected_ids"])
        parent = dict(selected_ids=[2,0],weights=[0.,0.,1.,0.],selection_id="id")
        np.testing.assert_array_equal(ablate(UNIFORM,parent,g,p,self.solver)[1],[.5,0,.5,0])
        with patch("experiments.baseline_fixed.greedy_energy",side_effect=SolverFailure(ED,"bad","failed")):
            failed = [r["method"] for r,_ in selections(cfg,inst,data) if r["status"]!="ok"]
            self.assertEqual(failed,[ED]*3)

    def test_singleton_matrix(self):
        from tempfile import TemporaryDirectory
        from experiments.baseline_fixed import singleton_features
        from experiments.exp2 import read

        payoff = np.array([[1.,2.,0.],[0.,2.,4.]])
        data = dict(pool=np.eye(3), B=payoff, C=payoff)
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            singleton_features(dict(game="matrix",params={}),data,folder,None)
            np.testing.assert_array_equal(data["H"],payoff[[0,0,1]])
            self.assertEqual(read(folder/"singletons.json")["unique_brs"],2)
            self.assertGreater(data["prep"]["prep_seconds"],0)

    def test_pair_ties_and_reversals(self):
        g = np.array([[1.,0.],[0.,1.],[2.,1.]])
        r = diagnostics(g,geometry(g)[0],np.array([1.,0.]),np.array([0.,1.]))
        self.assertEqual((r["eligible"],r["induced_ties"],r["reversals"]),(3,1,1))
        self.assertAlmostEqual(r["retained_rate"],1/3)

    def test_matched_pools(self):
        from evaluation.extended import contrasts
        stats = dict(minimum_pools=2,alpha=.05,seed=1,bootstrap=100,tie=1e-9,exact_limit=4)
        cells = {(m,2):{i:np.array([v,v]) for i in range(3)}
                 for m,v in [(PGDM,5.),(UNIFORM,3.),("Random",1.),(RANDOM_LP,2.)]}
        del cells[RANDOM_LP,2][1]
        rows = contrasts(cells,[2],stats,"ood",range(3))
        interaction = [r for r in rows if r["family"]=="ablation"][-1]
        self.assertEqual(interaction["matched"],[0,2])
        self.assertEqual(interaction["mean_difference"],1.)
        self.assertGreaterEqual(interaction["holm_p"],interaction["raw_p"])
        self.assertIsNone(next(r["raw_p"] for r in rows if r["competitor"]==DIV))
