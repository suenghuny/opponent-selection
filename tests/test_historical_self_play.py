import csv
import io
import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import torch

from algorithms import historical_self_play as train
from algorithms.deep_ppo import act, advantages, policy_hash
from main import main

SMOKE = Path("configs/historical-self-play-smoke.json")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


@unittest.skipUnless(find_spec("slimevolleygym") and find_spec("cv2"), "optional SlimeVolley")
class Historical(unittest.TestCase):
    def setUp(self):
        from evaluation import historical_self_play
        self.ev = historical_self_play
        self.archive = []
        self.agent = train.Learner(1, read(SMOKE)["ppo"], self.archive)
        self.initial = train.freeze(self.agent.model.frozen())
        self.archive.append(self.initial)

    def test_archive_and_inference(self):
        rng = np.random.default_rng(123)
        counts = np.bincount([train.opponent_index(rng, 5) for _ in range(20000)])
        np.testing.assert_allclose(counts / 20000, .2, atol=.012)
        with self.assertRaises(ValueError):
            self.initial["scale"].setflags(write=True)
        before = policy_hash(self.initial)
        a = self.agent
        a.rollout()
        self.archive.append(train.freeze(a.model.frozen()))
        self.assertNotEqual(before, policy_hash(self.archive[1]))
        with patch.object(train, "opponent_index", side_effect=AssertionError):
            a.sample()
        self.assertEqual(a.index, 0)
        self.assertEqual(before, policy_hash(self.initial))
        obs = a.obs[0]
        x = torch.tensor(obs, dtype=torch.float32)
        probs = a.model.actor(a.model.body(x * a.model.scale)).sigmoid().detach().numpy()
        for _ in range(50):
            u = rng.random(3)
            fixed = Mock()
            fixed.random.return_value = u
            np.testing.assert_array_equal(act(self.archive[1], obs, fixed), u < probs)

    def test_roles_rewards_and_horizons(self):
        a = self.agent
        for role in (0, 1):
            a.episode = role
            a.obs = a.reset()
            a.index = 0
            game = a.env.native.game
            learner = (game.agent_right, game.agent_left)[role]
            np.testing.assert_array_equal(a.obs[0], learner.getObservation())
            for point in range(5):
                game.ball.x, game.ball.y = (-5 if role == 0 else 5), 0
                row = a.sample()
                self.assertEqual(row[4], 1)
                self.assertEqual(row[6], int(point == 4))
            self.assertEqual(row[5], 0)
        a.obs = a.reset()
        a.env.native.t = 2999
        self.assertEqual(a.sample()[5:], (0., 1))
        np.testing.assert_allclose(advantages([1, 0, 2], [0]*3, [0, 0, 3], [1, 1, 0], 1., .95),
                                   [1, 0, 5])

    def test_isolation_and_reproducibility(self):
        a = self.agent
        a.sample()
        rng = torch.get_rng_state()
        legacy = np.random.get_state()
        current = a.env.native.t
        env = self.ev.simulator()
        for name in self.ev.OPPONENTS:
            args = (env, self.initial, self.initial, 1, 0, name, 73, 1, "monitor")
            self.assertEqual(self.ev.play(*args), self.ev.play(*args))
        np.testing.assert_equal(legacy, np.random.get_state())
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertEqual(current, a.env.native.t)
        self.assertEqual(len(a.archive), 1)

    def test_production_schedule(self):
        from experiments.historical_self_play import schedule

        cfg = read(Path("configs/historical-self-play-slimevolley.json"))
        archive = [dict(step=s) for s in range(0, cfg["steps"] + 1, cfg["archive_interval"])]
        jobs = list(schedule(dict(config=cfg, archive=archive), True))
        self.assertEqual(len(archive), 21)
        self.assertEqual(cfg["approved_seeds"], [1, 11])
        self.assertEqual(sum(kind == "video" for _, _, kind, _ in jobs), 30)
        self.assertEqual(sum(phase == "final" for _, phase, _, _ in jobs), 31)
        self.assertEqual([archive[i]["step"] for i, phase, _, name in jobs
                          if phase == "final" and name == "random"], list(range(2750000, 5000001, 250000)))

    def test_scoreboard(self):
        import cv2
        self.agent.reset()
        with patch.object(cv2, "putText", wraps=cv2.putText) as draw:
            self.ev.frame(self.agent.env.native.game, 1, 200, "random", 5, 2, True)
        labels = {call.args[1]: call.args[2][0] for call in draw.call_args_list}
        self.assertLess(labels["RANDOM (LEFT)    2"], 336)
        self.assertGreater(labels["5    PPO (RIGHT)"], 336)
        self.assertIn("PPO WIN", labels)

    def test_cli(self):
        import cv2
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as stdout:
            output = Path(tmp)
            initial_rng = torch.get_rng_state()
            root = output / "seed-001"
            common = ["--output", tmp, "--config", str(SMOKE), "--seed", "1"]
            command = ["historical-self-play", "train", "--game", "slimevolley", *common]
            with self.assertRaisesRegex(ValueError, "approved"):
                main(command[:-1] + ["2"])
            main(command + ["--stop-at", "100"])
            self.assertEqual(read(root / "manifest.json")["status"], "paused")
            with self.assertRaises(FileExistsError):
                main(command)
            main(command + ["--resume"])
            main(["historical-self-play", "evaluate", *common])
            main(["historical-self-play", "status", "--output", tmp])
            self.assertEqual(json.loads(stdout.getvalue().splitlines()[-1])["status"], "complete")
            manifest = read(root / "manifest.json")
            self.assertEqual(manifest["archive"][-1]["opponents"], [0, 100, 200])
            self.assertEqual(len(list((root / "checkpoints").glob("*.npz"))), 3)
            self.assertEqual(len(rows(root / "training.csv")), 2)
            # Same updates without a stop, serialization, evaluation or video.
            torch.set_rng_state(initial_rng)
            for record in manifest["archive"][1:]:
                self.agent.rollout()
                actor = train.freeze(self.agent.model.frozen())
                self.archive.append(actor)
                self.assertEqual(policy_hash(actor), record["actor_hash"])
            state = torch.load(root / "resume/step-0000200.pt", weights_only=True)
            for p in state["learner"]["optimizer"]["state"].values():
                self.assertEqual(p["step"].item(), 8)
            folder = root / "evaluations"
            episodes = rows(folder / "episodes.csv")
            self.assertEqual(len(episodes), 26)
            self.assertEqual(len(rows(folder / "summary.csv")), 13)
            self.assertEqual(manifest["evaluation_steps"], sum(int(e["length"]) for e in episodes))
            self.assertEqual(sum(e["role"] == "left" for e in episodes), 13)
            self.assertIsNotNone(cv2.imread(str(folder / "learning_curve.png")))
            candidates = read(root / "population_candidates.json")["candidates"]
            self.assertEqual([c["step"] for c in candidates], [100, 200])
            self.assertTrue(candidates[-1]["failed"])
            videos = list((root / "videos").glob("*/*.mp4"))
            self.assertEqual(len(videos), 3)
            frames = 0
            for path in videos:
                reader = cv2.VideoCapture(str(path))
                ok, first = reader.read()
                self.assertTrue(ok)
                for x, color in [(168, self.ev.LEFT), (504, self.ev.RIGHT)]:
                    np.testing.assert_allclose(first[403, x], color, atol=15)
                count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
                frames += count - 30
                reader.set(cv2.CAP_PROP_POS_FRAMES, count - 1)
                ok, last = reader.read()
                reader.release()
                self.assertTrue(ok)
                name = path.stem[3:]
                env = self.ev.simulator()
                result = self.ev.play(env, self.archive[-1], self.initial, 1, 200, name,
                                      manifest["config"]["video_seeds"][name], 0, "video")
                self.assertEqual((result["scored"], result["conceded"]),
                                 (5 - env.lives[1], 5 - env.lives[0]))
                expected = self.ev.frame(env.native.game, 1, 200, name, 5-env.lives[1], 5-env.lives[0], True)
                self.assertLess(cv2.absdiff(last[32:60], expected[32:60]).mean(), 9)
            self.assertEqual(frames, manifest["video_steps"])
            (root / "checkpoints/step-0000100.npz").write_bytes(b"broken")
            with self.assertRaises(ValueError):
                main(command + ["--resume"])
