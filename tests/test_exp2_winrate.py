from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from evaluation.exp2_winrate import evaluate, final_champion, score_champion
from experiments.exp1 import save_csv, save_json
from experiments.exp2 import archive, digest
from games.leduc import leduc
from gp.policy import probabilities


CHAMPION = (("neg", "private"), ("+", "pot", .2), ("*", "role", .8))


def recursive(game, candidate, opponent, role):
    indices = {key: i for i, key in enumerate(game.keys)}

    def visit(state):
        if state.is_terminal():
            value = state.returns()[role]
            return np.array([value > 0, value == 0, value < 0, value], float)
        if state.is_chance_node():
            branches = state.chance_outcomes()
        else:
            table = candidate if state.current_player() == role else opponent
            row = table[indices[state.information_state_string()]]
            branches = [(a, row[a]) for a in state.legal_actions()]
        return sum(p*visit(state.child(a)) for a, p in branches)

    return visit(game.game.new_initial_state())


class OutcomeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.game = leduc()
        cls.tables = [cls.game.uniform, probabilities(("pair", "raises", "to_call"), cls.game)]
        cls.reaches, cls.coeff = cls.game.coefficients(cls.tables)

    def test_uniform_and_invalid(self):
        result = self.game.outcomes(self.reaches[0], self.reaches)
        w, d, loss, payoff = result[0].mean(axis=0)
        self.assertAlmostEqual(w, loss)
        self.assertAlmostEqual(w+d+loss, 1)
        self.assertAlmostEqual(payoff, 0)
        np.testing.assert_array_equal(self.game.chance*self.game.utility, self.game.reward)
        with self.assertRaises(ValueError):
            self.game.outcomes(self.reaches[0]*.8, self.reaches)

    def test_recursive_swaps_and_reconstruction(self):
        for hard in (False, True):
            candidate = probabilities(CHAMPION, self.game, hard)
            reach = self.game.realization(candidate)
            values = self.game.outcomes(reach, self.reaches)
            self.assertTrue((values[:, :, :3] >= 0).all())
            np.testing.assert_allclose(values[:, :, :3].sum(axis=2), 1, atol=1e-12)
            np.testing.assert_allclose(values[:, :, 3].mean(axis=1),
                                       np.einsum("i,ij->j", reach, self.coeff), atol=1e-12)
            for role in (0, 1):
                np.testing.assert_allclose(values[1, role], recursive(self.game, candidate, self.tables[1], role),
                                           atol=1e-12, rtol=0)
            reverse = self.game.outcomes(self.reaches[1], reach[None, :])[0].mean(axis=0)
            np.testing.assert_allclose(values[1].mean(axis=0), reverse[[2, 1, 0, 3]]*[1, 1, 1, -1], atol=1e-12)

    def test_target_and_mismatch(self):
        stored = {}
        for mode in ("soft", "hard"):
            r = self.game.realization(probabilities(CHAMPION, self.game, mode == "hard"))
            stored["target_payoff_"+mode] = float(np.einsum("i,ij->j", r, self.coeff).mean())
        row, details = score_champion(self.game, CHAMPION, self.reaches, {}, stored)
        self.assertEqual(len(details), 8)
        for mode in ("soft", "hard"):
            for metric in ("win", "draw", "loss", "payoff"):
                self.assertAlmostEqual(row[f"target_{metric}_{mode}"],
                                       np.mean([d[metric] for d in details if d["mode"] == mode]))
        stored["target_payoff_soft"] += .01
        with self.assertRaisesRegex(ValueError, "payoff mismatch"):
            score_champion(self.game, CHAMPION, self.reaches, {}, stored)

    def test_historical_artifacts_and_failures(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = dict(pools=1, seeds=[5, 6, 7, 8, 9], generations=1, k_values=[3])
            save_json(root/"metadata.json", dict(config=cfg, revision="earlier",
                      config_hash=sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
                      source_hashes={"games/leduc.py": "historical"}))
            pool = root/"pool-0"
            pool.mkdir()
            tables = np.stack(self.tables*20)
            archive(pool/"pool.npz", tables=tables, keys=self.game.keys)
            pool_hash = digest(pool/"pool.npz")
            save_json(pool/"pool.json", dict(pool=0, entries=[dict(id=i) for i in range(40)], pool_hash=pool_hash))
            save_json(root/"pools.json", [dict(pool=pool_hash, metadata=digest(pool/"pool.json"))])
            selection = pool/"selection-All-k40-sNone.json"
            save_json(selection, {})
            rows = []
            for seed in cfg["seeds"]:
                directory = pool/"runs"/f"All-k40-s{seed}"
                directory.mkdir(parents=True)
                row = dict(pool=0, seed=seed, gp_seed=seed, method="All", K=40, generation=1,
                           fingerprint=digest(root/"metadata.json"), selection_hash=digest(selection),
                           pool_hash="bad" if seed == 8 else pool_hash, status="ok" if seed != 9 else "failed")
                for mode in ("soft", "hard"):
                    reach = self.game.realization(probabilities(CHAMPION, self.game, mode == "hard"))
                    row["target_payoff_"+mode] = float(np.einsum("i,ij->j", reach, self.coeff).mean())
                save_json(directory/"result.json", row)
                save_json(directory/"generations.json", [dict(generation=0), dict(row, champion_target=row["target_payoff_soft"])])
                if seed == 5:
                    save_json(directory/"champions.json", [[1, 2, 3], CHAMPION])
                    self.assertEqual(final_champion(directory, row, 1)[0], CHAMPION)
                    with self.assertRaises(ValueError):
                        final_champion(directory, row, 2)
                if seed == 7:
                    (directory/"champions.json").write_text("{")
                rows.append(row)
            save_csv(root/"runs.csv", rows)
            hashes = {f: digest(f) for f in root.rglob("*") if f.is_file()}
            meta = evaluate(root, 2)
            self.assertEqual((meta["successful"], meta["failed"]), (1, 4))
            self.assertEqual(meta["opponent_mode_role_rows"], 160)
            self.assertEqual({r["seed"] for r in meta["failures"]}, {"6", "7", "8", "9"})
            for f, old in hashes.items():
                self.assertEqual(digest(f), old)
