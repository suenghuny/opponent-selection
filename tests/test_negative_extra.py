import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np


class Diagnostics(unittest.TestCase):
    def test_strict(self):
        from evaluation.leduc_negative import metrics
        a = np.array([[2., -4.], [0., 0.]])
        self.assertEqual(metrics(a, np.array([1., 0.]))["reversal"], 1)
        self.assertEqual(metrics(a, np.array([.5, .5]))["gap"], 0)

    def test_meta_audit_partial_and_corrupt(self):
        from evaluation import meta_diversity as audit
        from policies.multi_slime import mlp
        with tempfile.TemporaryDirectory() as tmp, patch.object(audit, "probes", return_value=[np.zeros(12)]):
            root = Path(tmp)
            folder = root/"cma"/"seed-7"
            folder.mkdir(parents=True)
            audit.save(root/"plan.json", {"runs": [{"method": "cma", "seed": 7}]})
            (root/"approved.sha256").write_text(audit.digest(root/"plan.json"))
            params = [0.] * 743
            path = folder/"candidate.json"
            audit.save(path, [params])
            row = dict(eligible=True, path=path.name, sha256=audit.digest(path),
                       policy_hash=mlp(params, "cma").policy_hash)
            audit.save(folder/"status.json", dict(policies=[dict(row, marker=k) for k in (70, 80)]))
            audit.analyze(root, root/"audit")
            result = json.loads((root/"audit"/"summary.json").read_text())
            self.assertEqual(result["missing"], ["cma-7-90", "cma-7-100"])
            self.assertEqual(result["identical_pairs"], 1)
            self.assertEqual(result["distinct"], 1)
            path.write_text("corrupt")
            with self.assertRaisesRegex(ValueError, "Invalid candidate"):
                audit.analyze(root, root/"invalid")

    def test_extra(self):
        from experiments import slime_extra as e
        from evaluation.multi_slime import match
        with tempfile.TemporaryDirectory() as tmp, patch.object(e, "assess", return_value={}):
            for seed, method in enumerate(("a2c","dqn","rule"), 91010):
                job = dict(method=method, seed=seed, budget=200, opponents=list(e.OPPONENTS))
                if method == "rule":
                    job = dict(method=method, seed=seed, budget=1, style="guard")
                root = Path(tmp)
                e.generate(root, job)
                path = root/method/f"seed-{seed}"
                state = json.loads((path/"status.json").read_text())
                rows = state["policies"]
                self.assertEqual([r["marker"] for r in rows], [100] if method == "rule" else [70,80,90,100])
                actor = e.load_policy(path/rows[-1]["path"], method, rows[-1])
                self.assertGreater(match(actor, e.Actor("random"), 3)["length"], 0)
                if method != "rule":
                    self.assertGreater(len({r["policy_hash"] for r in rows}), 1)
                with self.assertRaises(FileExistsError):
                    e.generate(root, job)

class QueueTests(unittest.TestCase):
    def test_conditions_and_dispatch(self):
        from experiments import mac_manager as mm
        from unittest.mock import Mock
        import re
        m = Mock(SAFE_ID=re.compile(r"[a-zA-Z0-9_-]+"))
        m.git.return_value = "abc"
        m.read.side_effect = lambda path, default: json.loads(path.read_text()) if path.exists() else default
        m.save.side_effect = lambda path, obj: path.write_text(json.dumps(obj))
        jobs = [dict(id="a2c1", stage="extra", seed=90001, method="a2c", budget=200, opponents=["rnn"])]
        with tempfile.TemporaryDirectory() as tmp, patch.object(mm, "STATE", Path(tmp)), \
                patch.object(mm, "QUEUE", Path(tmp)/"queue.json"), patch.object(mm.subprocess, "Popen") as launch:
            mm.QUEUE.write_text(json.dumps(jobs))
            ledger = {}
            self.assertEqual(mm.work(m, ledger, [], None)[1], "approval_required")
            key = mm.proposal(m, jobs)
            m.save(mm.STATE/"approval.json", {"digest": key})
            self.assertEqual(mm.work(m, ledger, ["cma"], None)[1], "waiting_for_training")
            for field, value in (("budget", 400), ("seed", 93214), ("opponents", ["random"])):
                self.assertFalse(mm.approved(m, [dict(jobs[0], **{field:value})]))
            with self.assertRaises(ValueError):
                mm.proposal(m, [dict(jobs[0], command="ignored")])
            with self.assertRaises(ValueError):
                mm.proposal(m, [*jobs, dict(jobs[0], id="other")])
            mm.QUEUE.write_text(json.dumps([dict(jobs[0], budget=400)]))
            self.assertEqual(mm.work(m, ledger, [], None)[1], "approval_required")
            mm.QUEUE.write_text(json.dumps(jobs))
            launch.assert_not_called()
            child, status = mm.work(m, ledger, [], None)
            self.assertEqual(status, "running")
            child[1].poll.return_value = 1
            child[1].returncode = 1
            self.assertEqual(mm.work(m, ledger, [], child)[1], "needs_review")
            self.assertEqual(mm.work(m, ledger, [], None)[1], "needs_review")
            launch.assert_called_once()
