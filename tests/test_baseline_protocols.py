import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from evaluation.baseline_report import aggregate, compare
from evaluation.payoff_holdout import matrix_pool
from experiments import exp1, exp2
from experiments.baseline_fixed import response, selections
from experiments.baseline_pfsp import priorities, learn
from experiments.baseline_psro import expand, mixture
from experiments.baselines import configuration, instances, inputs, run
from experiments.payoff_freeze import array_hash
from games.leduc import leduc
from selection.exp1 import Solver
from selection.static import payoff_distance


def config(name, game):
    suffix = name if name=="pfsp" else game if name=="fixed" else f"psro-{game}"
    return configuration("baseline-"+name,game,Path(f"configs/baselines-{suffix}-smoke.json"))


class BaselineProtocols(unittest.TestCase):
    def test_fixed_controls_and_isolation(self):
        cfg = config("fixed","matrix")
        inst = instances(cfg)[0]
        data = inputs(None,cfg,inst)
        before = array_hash(data["A"])
        rows = [r for r,_ in selections(cfg,inst,data)]
        for r in rows:
            if r["method"] in (*exp2.REDUCED,"All"):
                _,old = exp1.trial(data,r["method"],r["K"],r["selection_seed"],cfg["params"],
                                   Solver(1e-9,30),None)
                self.assertEqual(old["selected_ids"],r["selected_ids"])
                np.testing.assert_array_equal(old["weights"],r["weights"])
        self.assertEqual(before,array_hash(data["A"]))
        self.assertEqual(payoff_distance(np.array([[1.,3.],[0.,3.]]))[0,1],3.)
        self.assertEqual(sum(r["K"] is None for r in rows),2)
        nash = next(r for r in rows if r["method"]=="Nash")
        full = next(r for r in rows if r["method"]=="Nash-TOP-K" and r["K"]==8)
        self.assertEqual(nash["weights"],full["weights"])
        self.assertFalse(np.array_equal(matrix_pool(cfg["params"],inst,5),matrix_pool(cfg["params"],inst,6)))
        self.assertEqual([(r["selected_ids"],r["weights"]) for r in rows],
                         [(r["selected_ids"],r["weights"]) for r,_ in selections(dict(cfg,id_seed=6),inst,data)])

    def test_native_br(self):
        p = np.array([[1.,0.],[.5,.5]])
        q = np.array([.7,.3])
        b = np.array([[0.,-3.],[3.,0.]])
        a,info = response("matrix",p,q,b)
        np.testing.assert_array_equal(a,[0.,1.])
        self.assertAlmostEqual(info["train_payoff"],a @ b @ p.T @ q)
        self.assertGreater(info["train_payoff"],max(p @ b @ p.T @ q))
        game = leduc()
        table,result = response("leduc",np.array([game.uniform]),np.ones(1))
        game.validate(table)
        np.testing.assert_allclose(result["seats"],result["verified"],atol=1e-9)

    def test_pfsp(self):
        np.testing.assert_allclose(priorities([0,.5,1],"hard",2)[1],[.8,.2,0])
        np.testing.assert_allclose(priorities([1,1],"hard",2)[1],[.5,.5])
        np.testing.assert_allclose(priorities([0,.5,1],"variance",2)[1],[0,1,0])
        game = leduc()
        cfg = config("pfsp","leduc")["pfsp"]
        pool = np.stack([game.uniform,game.uniform])
        reaches,coeff = game.coefficients(pool)
        row = dict(method="PFSP-Hard-Full",weights=[.5,.5])
        results = np.zeros((2,2,4))
        results[0,:,1] = 1  # all draws
        results[1,:,0] = 1  # all wins
        rewards = []
        def play(adapter,model,opponent,index,seat,*args):
            self.assertTrue(np.shares_memory(opponent,pool))
            return ([],3. if seat else -1.),1
        with tempfile.TemporaryDirectory() as tmp, patch.object(game,"outcomes",return_value=results), \
                patch("experiments.baseline_pfsp.episode",side_effect=play), \
                patch("experiments.baseline_pfsp.update",side_effect=lambda m,o,t,c,r:rewards.extend(x[1] for x in t)):
            learn(row,pool,cfg,117,0,coeff,reaches,Path(tmp)/"model.pt")
        self.assertEqual(rewards,[-1.,3.]*12)
        self.assertEqual([r["rollout"] for r in row["refreshes"]],[1,2])
        self.assertEqual(row["curve"][0]["weights"],[.5,.5])
        self.assertEqual(row["curve"][1]["opponents"],[0]*8)
        self.assertEqual(row["estimation_interactions"],0)

    def test_psro(self):
        cfg = config("psro","matrix")
        cfg["psro"].update(friendly_ids=[0],opponent_ids=[0],iterations=1)
        pool = np.eye(2)
        b = np.array([[0.,-1.],[1.,0.]])
        def solve(k):
            return expand(cfg,pool,b,k,Solver(1e-9,30),{},{},[])
        normal,rows,cols,x,br = solve(None)
        self.assertEqual(normal["history"][0]["matrix"],[[0.]])
        np.testing.assert_array_equal(normal["post_matrix"],b)
        np.testing.assert_array_equal(rows,pool)
        np.testing.assert_array_equal(cols,pool)
        compressed = solve(4)
        np.testing.assert_array_equal(compressed[3],x)
        np.testing.assert_array_equal(compressed[4],br)
        self.assertEqual(compressed[0]["history"][0]["compression"]["weights"],[1.])
        self.assertNotIn("row_compression",compressed[0]["history"][0])
        cfg["psro"].update(symmetric=True,iterations=3)
        result = solve(2)[0]
        self.assertIn("row_compression",result["history"][0])
        self.assertEqual(result["stop"],"both_duplicates")
        self.assertEqual(result["distinct_columns"],2)

    def test_mixture_and_opposing_sign(self):
        b = np.array([[0.,2.],[-1.,3.]])
        pool = np.eye(2)
        rho,_ = response("matrix",pool,[.25,.75],b,column=True)
        np.testing.assert_array_equal(rho,[1.,0.])
        x = mixture("matrix",pool,[.25,.75])
        self.assertAlmostEqual(x @ b @ rho,-.75)
        self.assertNotEqual(x @ b @ rho,pool[0] @ b @ rho)
        game = leduc()
        tables = [game.uniform,np.eye(3)[game.mask.argmax(axis=1)]]
        mixed = mixture("leduc",tables,[.2,.8])
        np.testing.assert_allclose(game.realization(mixed),.2*game.realization(tables[0])+.8*game.realization(tables[1]))

    def test_missing_pairs(self):
        cfg = config("fixed","matrix")
        runs,cells = [],[]
        for i,inst in enumerate(instances(cfg)):
            for method in (exp2.PGDM,"All","Random"):
                for rep in range(2 if method=="Random" else 1):
                    bad = method=="Random" and i==1 and rep==1
                    r = dict(instance=inst["name"],method=method,K=None if method=="All" else 1,
                             status="failed" if bad else "ok",selection_seconds=1.,support=1)
                    runs.append(r)
                    if not bad:
                        cells.append(dict(r,panel=i,split="id",test_payoff=rep))
        _,summary,paired = aggregate(runs,cells,"id")
        tests = compare(summary,paired,cfg,"id")
        self.assertEqual(len(tests),2)
        self.assertEqual(tests[1]["dropped"],1)
        self.assertAlmostEqual(tests[1]["mean_difference"],-.5)
        self.assertIsNone(tests[1]["raw_p"])

    def test_reject_wrong_config_and_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"study"
            args = ("baseline-fixed","freeze","matrix",Path("configs/baselines-matrix-smoke.json"),path,1)
            with patch("experiments.baselines.train_job"):
                with self.assertRaises(FileNotFoundError):
                    run(*args)
            with self.assertRaisesRegex(ValueError,"Incompatible"):
                run("baseline-psro","train","matrix",Path("configs/baselines-psro-matrix-smoke.json"),path,1)
            run(*args)
            file = next((path/"frozen").glob("*/policies.npz"))
            file.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError,"Changed checkpoint"):
                run(*args)
