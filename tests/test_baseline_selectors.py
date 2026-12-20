import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linprog

from selection.exp1 import Solver, SolverFailure
from selection.game_theoretic import nash, nash_top_k, pe_greedy, pe_fixed_support


class Games(unittest.TestCase):
    def setUp(self):
        self.s = Solver(1e-9, 30)

    def test_security(self):
        cache = {}
        g = [[1,-1],[-1,1]]
        ne = nash(g,self.s,cache)
        self.assertIs(ne,nash(g,self.s,cache))
        np.testing.assert_allclose([ne.x,ne.q], .5)
        self.assertAlmostEqual(ne.upper,0)
        self.assertEqual(nash_top_k(ne.q,1)[0].tolist(),[0])
        neg = nash([[-3,-1,-2],[-2,-1,-3]],self.s)
        np.testing.assert_allclose([neg.lower,neg.upper], -2.5)

    def test_shapes(self):
        for g in (np.zeros((3,2)), [[-2]], [[2,1,1]], [[3],[4]], [[1,2],[1,2]]):
            n = len(g[0])
            ne = nash(g,self.s)
            ids,q,mass = nash_top_k(ne.q,n)
            self.assertEqual(len(ids),n)
            np.testing.assert_array_equal(q,ne.q)
            self.assertAlmostEqual(pe_greedy(g,n,self.s,ne).objective,0)
        ids,q,mass = nash_top_k([0,.2,.6,.2],2)
        self.assertEqual(ids.tolist(),[2,1])
        self.assertAlmostEqual(mass,.8)
        np.testing.assert_allclose(q,[0,.25,.75,0])
        for g in ([],[1],[[np.nan]],np.empty((1,0))):
            with self.assertRaises(ValueError):
                nash(g,self.s)
        for k in (0,True,1.5,3):
            with self.assertRaises(ValueError):
                nash_top_k([.5,.5],k)
        for q in ([0,0],[-1,2],[np.inf,0]):
            with self.assertRaises(ValueError):
                nash_top_k(q,1)

    def test_every_candidate(self):
        g = np.random.default_rng(3).normal(size=(3,5))
        ne = nash(g,self.s)
        result = pe_greedy(g,5,self.s,ne)
        ids = []
        for step in result.metadata["steps"]:
            values = {}
            for j in sorted(set(range(5))-set(ids)):
                cols = ids+[j]
                r = linprog([0]*5+[1], A_ub=np.c_[g,-np.ones(3)], b_ub=np.zeros(3),
                            A_eq=[[1]*5+[0]], b_eq=[1], method="highs",
                            bounds=[(0,int(i in cols)) for i in range(5)]+[(None,None)])
                self.assertTrue(r.success)
                self.assertAlmostEqual(pe_fixed_support(g,cols,self.s)[1],r.fun)
                values[j] = r.fun
            ids.append(next(j for j,v in values.items() if v <= min(values.values())+1e-9))
            self.assertEqual(ids,step["selected_ids"])
            self.assertAlmostEqual(step["pe"],(min(values.values())-ne.lower)/2)
        self.assertTrue((np.diff(result.history)<=1e-9).all())
        self.assertEqual(result.metadata["lp_calls"],10)

    def test_failure(self):
        g = np.eye(3)
        ne = nash(g,self.s)
        with patch("selection.game_theoretic.linprog",return_value=SimpleNamespace(status=1,message="timeout")):
            with self.assertRaises(SolverFailure) as caught:
                pe_greedy(g,3,self.s,ne)
            self.assertEqual(caught.exception.diagnostics["completed_iterations"],1)
            self.assertEqual(caught.exception.diagnostics["failed_candidate"],1)
        for x in ([1,1,1,0],[1,0,0,42]):
            with patch("selection.game_theoretic.linprog",return_value=SimpleNamespace(status=0,x=np.array(x),fun=0)):
                with self.assertRaises(SolverFailure):
                    nash(g,self.s)
