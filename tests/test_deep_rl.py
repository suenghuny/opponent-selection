"""Serial mechanics checks. The deep-rl-smoke command treats skips as blockers."""
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from algorithms.deep_ppo import ActorCritic, advantages, draw, learn, policy_hash, priorities, seed
from evaluation.deep_rl import audited_mean, infer
from experiments import deep_rl as study
from experiments.exp1 import save_csv, save_json
from experiments.exp2 import read, PGDM, reduce_opponents
from games.deep_rl import ActionSpec, Blocked, Transition, make
from games.sumo_ants import XML
from population import deep_rl as pop


def config(game="slimevolley", mode="smoke"):
    return read(Path(f"configs/deep-rl-{game}-{mode}.json"))


class Simulator(unittest.TestCase):
    def roles(self, env):
        actions = (np.eye(env.actions.size)[0], np.eye(env.actions.size)[1])
        initial = env.reset(731)
        first = env.step(actions)
        np.testing.assert_array_equal(initial, env.reset(731, 1)[::-1])
        other = env.step(actions[::-1])
        np.testing.assert_array_equal(first.observations, other.observations[::-1])
        self.assertEqual(first.rewards, other.rewards[::-1])
        self.assertEqual(sum(first.rewards), 0)
        for i in range(2):
            env.reset(731)
            changed = list(actions)
            changed[i] = np.zeros(env.actions.size)
            self.assertFalse(np.array_equal(env.step(changed).observations[i], first.observations[i]))
        with self.assertRaises(ValueError):
            env.step((actions[0]*2, actions[1]))

    @unittest.skipUnless(find_spec("slimevolleygym"), "optional SlimeVolley")
    def test_slime(self):
        env = make("slimevolley")
        self.roles(env)
        actions = (np.zeros(3),)*2
        env.reset(45)
        env.native.t = 2999
        self.assertTrue(env.step(actions).truncated)
        env.reset(45)
        for i in range(5):
            ball = env.native.game.ball
            ball.x, ball.y = -5, 0
            step = env.step(actions)
            self.assertEqual(step.rewards, (1,-1))
            self.assertEqual(step.terminated, i == 4)

    @unittest.skipUnless(find_spec("mujoco") and (Path(sys.prefix)/"share/deep-rl"/XML).exists(),
                         "optional MuJoCo and OpenAI XML")
    def test_sumo(self):
        env = make("sumo-ants")
        self.roles(env)
        for role in range(2):
            for idx in range(2):
                for cause in ("fall", "exit"):
                    env.reset(46, role)
                    pos = env.data.qpos.reshape(2,15)
                    if cause == "exit":
                        pos[idx,0] = env.radius + .1
                    else:
                        pos[idx,2] = env.height + .3
                    self.assertFalse(env.contact)
                    score = -1 if idx == role else 1
                    self.assertEqual(env.outcome(), ((score,-score), True, False))
                    env.contact = True
                    self.assertEqual(env.outcome(), ((score,-score), True, False))
                    pos[1-idx,2] = 0
                    self.assertEqual(env.outcome(), ((0,0), True, False))
        env.reset(46)
        env.t = 499
        step = env.step((np.zeros(8),)*2)
        self.assertEqual((step.rewards,step.terminated,step.truncated), ((0,0),False,True))


class Tiny:
    features = 3
    actions = ActionSpec("binary", 2, 0, 1)
    metadata = {"test": True}

    def reset(self, game_seed, role):
        self.t = 0
        self.other = []
        return (np.ones(3),)*2

    def step(self, actions):
        self.t += 1
        self.other.append(tuple(actions[1]))
        assert len(set(self.other)) == 1
        return Transition((np.ones(3),)*2, (1,-1), self.t == 5, False)


def actors():
    tables = []
    for j in range(2):
        actor = ActorCritic(3,Tiny.actions,4,j).frozen()
        actor["actor.bias"].fill(100 if j else -100)
        tables.append(actor)
    return tables


class Mechanics(unittest.TestCase):
    def setUp(self):
        self.cfg = config()
        self.cfg["ppo"].update(rollout=4, minibatch=4)
        self.cfg["deterministic"] = True
        self.cfg["learner_steps"] = 12
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_log_density_and_bootstrap(self):
        for kind,low in [("binary",0), ("continuous",-1)]:
            model = ActorCritic(3,ActionSpec(kind,2,low,1),4,42)
            obs = torch.randn(20,3)
            action,lp,_,_ = model(obs)
            self.assertTrue(torch.isfinite(lp).all())
            torch.testing.assert_close(lp, model(obs,action)[1])
            for a in action:
                model.spec.validate(a.numpy())
            logits = model.actor(model.body(obs*model.scale))
            if low == -1:
                base = torch.distributions.Normal(logits,model.log_std.exp())
                dist = torch.distributions.TransformedDistribution(base,torch.distributions.TanhTransform())
                torch.testing.assert_close(lp,dist.log_prob(action).sum(-1))
        np.testing.assert_equal(advantages([1,1,1],[0,0,0],[0,0,4],[0,1,0],1,1), [2,1,5])

    def test_sampling_training_reload_and_test_independence(self):
        rng = np.random.default_rng(42)
        q = [.2,.8]
        self.assertAlmostEqual(np.mean([draw(q,rng) for _ in range(5000)]),.8,delta=.02)
        enemies = actors()
        before = list(map(policy_hash,enemies))
        with patch("algorithms.deep_ppo.draw", wraps=draw) as sample:
            policy,log = learn(Tiny(),enemies,q,self.cfg,123,12)
            self.assertEqual(sample.call_count,3)
        self.assertEqual([x["native_return"] for x in log["episodes"]],[5,5,2])
        self.assertEqual(log["learner_steps"],12)
        self.assertTrue(all(np.isfinite(r["loss"]) for r in log["curve"]))
        self.assertEqual(before,list(map(policy_hash,enemies)))
        key = pop.save_actor(self.root,"actor",policy)
        self.assertNotEqual(key["hash"],log["initial_hash"])
        self.assertEqual(key["hash"], policy_hash(pop.load_actor(self.root,key)))
        saved = study.training_config(self.cfg)
        self.cfg["ood"]["root"] += 1
        self.cfg["evaluation"]["seed"] += 1
        self.assertEqual(saved,study.training_config(self.cfg))
        self.assertEqual(key["hash"],policy_hash(learn(Tiny(),enemies,q,self.cfg,123,12)[0]))

    def test_pfsp(self):
        np.testing.assert_equal(priorities([1,1],"hard",2)[1],[.5,.5])
        np.testing.assert_equal(priorities([1,0,.5],"hard",2)[1],[0,.8,.2])
        with patch("games.deep_rl.make",return_value=Tiny()), patch("algorithms.deep_ppo.play",
                   side_effect=[dict(win=i%2,steps=5) for i in range(8)]):
            _,log = learn(Tiny(),actors(),[.5,.5],self.cfg,123,12,adaptive=True)
        self.assertEqual([r["rollout"] for r in log["refreshes"]],[1,2])
        self.assertEqual(log["match_steps"],40)
        self.assertEqual(log["total_steps"],52)
        self.assertEqual(len(log["episodes"]),3)

    def test_selection_registry(self):
        self.cfg["k_values"] = [1,2]
        g = np.array([[1.,-1.],[-1.,1.]])
        rows = study.select_rows(self.cfg,0,g,"pool")
        self.assertEqual(len(set(r["matrix_hash"] for r in rows)),1)
        for r in rows:
            self.assertEqual(r["population_hash"],"pool")
            self.assertEqual(r["status"],"ok")
            if r["K"] != 1:
                np.testing.assert_allclose(r["weights"],[.5,.5])
            if r.get("legacy") and r["K"]:
                old = reduce_opponents(g,r["method"],r["K"],0,r["selection_seed"],self.cfg)
                np.testing.assert_allclose(r["weights"],old["weights"])
        g = np.array([[3.,-2.],[2.,-3.]])
        for r in study.select_rows(self.cfg,0,g,"pool"):
            if r["method"] in ("Nash","Nash-TOP-K","PE-Greedy"):
                np.testing.assert_allclose(r["weights"],[0,1])

    def test_cache_and_psro(self):
        calls = []
        def response(env,parents,q,cfg,init,budget):
            calls.append(list(map(policy_hash,parents)))
            return {"index":np.array([init])},dict(learner_steps=budget)
        self.cfg["psro_steps"] = 8
        raw = [dict(payoff=2,steps=1),dict(payoff=0,steps=1)]
        with patch.object(pop,"matchup",return_value=raw) as matches, patch.object(pop,"learn",response):
            pop.build_pool(self.root,Tiny(),self.cfg,27)
            self.assertEqual(calls,[calls[0]]*2)
            self.assertEqual(len(calls[0]),2)
            self.assertEqual(matches.call_count,4)
            self.assertEqual(pop.payoff(self.root,Tiny(),self.cfg,self.root)["reused"],4)
            self.assertEqual(matches.call_count,16)
            with np.load(self.root/"game.npz") as saved:
                np.testing.assert_equal(saved["G"],np.ones((4,4)))
        with patch.object(pop,"learn",return_value=(actors()[0],{})), patch.object(pop,"matchup",return_value=raw):
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                pop.build_pool(self.root,Tiny(),self.cfg,27)

    def test_panel_retry_and_uniform_recomputation(self):
        with patch.object(pop,"learn",return_value=(actors()[0],dict(learner_steps=1))):
            pop.build_panel(self.root,Tiny(),self.cfg,0,set())
            manifest = read(self.root/"manifest.json")
            entries = manifest["entries"]
            self.assertEqual([e["family"] for e in entries],["tracker","self_play"])
            with self.assertRaisesRegex(ValueError,"duplicate limit"):
                pop.build_panel(self.root,Tiny(),self.cfg,0,{entries[-1]["hash"]})
        folder = self.root/"evaluate/test"
        folder.mkdir(parents=True)
        rows = [dict(panel=0,opponent=k,role=i,seed=seed(seed(self.cfg["evaluation"]["seed"],0,k),0),
                     policy_hash="a",opponent_hash=e["hash"],weight=.25,payoff=k,win=k,draw=1-k,loss=0)
                for k,e in enumerate(entries) for i in range(2)]
        save_csv(folder/"episodes.csv",rows)
        save_json(folder/"result.json",dict(mean=.5))
        self.assertEqual(audited_mean(self.root,self.cfg,"test","a",[entries]),[.5])
        rows[0]["weight"] = .4
        save_csv(folder/"episodes.csv",rows)
        with self.assertRaises(ValueError):
            audited_mean(self.root,self.cfg,"test","a",[entries])

    def test_pairing_and_failure_units(self):
        self.cfg["pool_seeds"] = list(range(6))
        rows = infer(self.cfg,{(PGDM,2):{i:np.ones(20) for i in range(6)},
                              ("Random",2):{i:np.zeros(20) for i in range(6)},
                              (study.PFSP,None):{}})
        self.assertEqual(rows[0]["training_pools"],6)
        self.assertEqual(rows[0]["raw_p"],2/64)
        self.assertEqual(rows[1]["dropped"],6)
        self.assertIsNone(rows[1]["raw_p"])

    def test_resume_and_incompatibility(self):
        for g in study.GAMES:
            study.validate(config(g,"pilot"),g)
            with self.assertRaises(Blocked):
                study.validate(config(g,"production"),g)
        path = self.root/"cfg.json"
        save_json(path,self.cfg)
        root = self.root/"results"
        def run():
            study.run("slimevolley","pools",path,root,1)
        with patch.object(study,"make",return_value=Tiny()), patch.object(study,"provenance",
                   side_effect=lambda cfg,env:cfg), patch.object(study,"build_pool") as build:
            build.side_effect = [KeyboardInterrupt(),dict(steps=1)]
            with self.assertRaises(KeyboardInterrupt):
                run()
            run()
            run()
            self.assertEqual(build.call_count,2)
            self.cfg["learner_steps"] += 1
            save_json(path,self.cfg)
            with self.assertRaisesRegex(ValueError,"Incompatible"):
                run()
            (root/"pools/0/cost.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"Changed"):
                study.check_stage(root,"pools")
