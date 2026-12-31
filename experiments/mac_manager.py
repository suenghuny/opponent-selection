"""Mac extension of the installed Experiment Manager. One lock and one publisher."""
import argparse
import datetime as dt
import fcntl
import hashlib
import importlib.util
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT/".experiment-manager"
QUEUE = STATE/"queue.json"
MANAGER = Path.home()/"opponent-experiment-manager/experiment_manager.py"
EXTRA = ROOT/"results/slimevolley-extra-v1/population-extra"
AUDITS = ROOT/"results"
PIN = "314744c072792c34ad4c19683520d4c2fcd152b003e8c37761854fa500567d9a"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def backend():
    if sha(MANAGER) != PIN:
        raise ValueError("Review changed Experiment Manager before enabling")
    spec = importlib.util.spec_from_file_location("installed_manager", MANAGER)
    manager = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(manager)
    return manager


def source():
    paths = [p for folder in ("experiments", "policies", "evaluation", "games", "algorithms", "selection", "population", "gp")
             for p in sorted((ROOT/folder).rglob("*.py"))]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def proposal(m, jobs):
    from experiments.slime_extra import validate
    if not isinstance(jobs, list):
        raise ValueError("Expected job list")
    ids, seeds, plans = set(), set(), {}
    for job in jobs:
        jid = job["id"]
        if not isinstance(jid, str) or not m.SAFE_ID.fullmatch(jid) or jid in ids:
            raise ValueError("Invalid or repeated job")
        ids.add(jid)
        if job["stage"] == "extra":
            field = "style" if job["method"] == "rule" else "opponents"
            if set(job) != {"id", "stage", "method", "seed", "budget", field}:
                raise ValueError("Unexpected experiment conditions")
            validate(job)
            if job["seed"] in seeds:
                raise ValueError("Repeated seed")
            seeds.add(job["seed"])
        else:
            m.job_command(ROOT, job)
            if job["stage"] == "train":
                path = ROOT/job["output"]/f'population-{job["index"]:03d}'
                plans[jid] = sha(path/"plan.json")
                if plans[jid] != (path/"approved.sha256").read_text().strip():
                    raise ValueError("Changed plan")
    spec = dict(jobs=jobs, plans=plans, source=source(), manager=PIN,
                commit=m.git(ROOT, "rev-parse", "HEAD"), python=platform.python_version(),
                packages={k: version(k) for k in ("numpy", "torch", "stable-baselines3", "gymnasium",
                                                  "slimevolleygym", "cma", "gym")})
    return hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()


def approved(m, jobs):
    expected = proposal(m, jobs)
    return expected == m.read(STATE/"approval.json", {}).get("digest")


def analytics(m, refresh):
    import csv
    from evaluation.meta_diversity import candidates, POP
    count = sum(row is not None for *_, row in candidates(POP))
    path = AUDITS/f"meta-diversity-{count}"
    if refresh and not (path/"summary.json").exists():
        from evaluation.meta_diversity import analyze
        analyze(POP, path)
    meta = m.read(path/"summary.json", {"saved": count, "status": "pending"})
    pairs = AUDITS/"leduc-negative-v2/paired.csv"
    leduc = []
    if pairs.exists():
        with pairs.open() as stream:
            for row in csv.DictReader(stream):
                if row["competitor"] == "Random" and int(row["K"]) != 3:
                    leduc.append(dict(k=int(row["K"]), delta_random=round(float(row["ood_payoff"]), 6),
                                      holm_p=round(float(row["holm_p"]), 6)))
    return dict(meta=meta, leduc=leduc)


def work(m, ledger, live, child):
    if child and child[1].poll() is not None:
        jid, proc = child
        ledger[jid].update(status="needs_review" if proc.returncode else "exited_ok", exit_code=proc.returncode)
        m.save(STATE/"ledger.json", ledger)
        child = None
    if child or any(r["status"] in ("running", "needs_review") for r in ledger.values()):
        return child, "running" if child else "needs_review"
    jobs = json.loads(QUEUE.read_text()) if QUEUE.exists() else []
    if not jobs:
        return None, "awaiting_approval"
    if not approved(m, jobs):
        return None, "approval_required"
    if live:
        return None, "waiting_for_training"
    for job in jobs:
        jid = job["id"]
        if jid in ledger:
            if ledger[jid].get("conditions") != job:
                return None, "use_new_job_id"
            continue
        if job["stage"] == "extra":
            if any(EXTRA.glob(f'*/seed-{job["seed"]}')):
                return None, "seed_already_used"
            cmd = [sys.executable, "-u", "-m", "experiments.mac_manager", "--child", jid]
        else:
            cmd = m.job_command(ROOT, job)
        ledger[jid] = dict(status="running", method=job["method"], stage=job["stage"], conditions=job)
        m.save(STATE/"ledger.json", ledger)
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        try:
            with (STATE/(jid+".log")).open("ab") as log:
                proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                        env=env, start_new_session=True)
        except OSError:
            ledger[jid]["status"] = "needs_review"
            m.save(STATE/"ledger.json", ledger)
            raise
        return (jid, proc), "running"
    return None, "complete"


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--review", action="store_true")
    mode.add_argument("--approve")
    mode.add_argument("--child")
    mode.add_argument("--preview", action="store_true")
    p.add_argument("--publish", action="store_true")
    p.add_argument("--execute-approved", action="store_true")
    p.add_argument("--interval", type=int, default=300)
    args = p.parse_args()
    if args.interval < 60:
        p.error("Interval must be at least 60 seconds")
    m = backend()
    STATE.mkdir(exist_ok=True)
    if args.preview:
        print(json.dumps(dict(analytics=analytics(m, False), runs=len(m.snapshot(ROOT))), indent=2))
        return
    if args.child or args.review or args.approve:
        jobs = json.loads(QUEUE.read_text())
        key = proposal(m, jobs)
        if args.review:
            print(json.dumps(jobs, indent=2), key)
        elif args.approve:
            if key != args.approve:
                p.error("Changed conditions. Review again.")
            m.save(STATE/"approval.json", dict(digest=key))
        else:
            from experiments.slime_extra import generate
            job = next(j for j in jobs if j["id"] == args.child)
            record = m.read(STATE/"ledger.json", {})[args.child]
            if not approved(m, jobs) or record["status"] != "running" or job != record["conditions"]:
                p.error("Approval mismatch")
            generate(EXTRA, job)
        return
    with (STATE/"worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ledger_path = STATE/"ledger.json"
        ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
        child = None
        while True:
            report = dict(schema=2, host="mac", heartbeat_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                          mode="execute-approved" if args.execute_approved else "monitor-only", errors=[])
            try:
                report["commit"] = m.git(ROOT, "rev-parse", "HEAD")
                report["active"] = m.active(ROOT)
                report["runs"] = m.snapshot(ROOT)
                if args.execute_approved:
                    child, report["queue"] = work(m, ledger, report["active"], child)
                    if report["queue"] == "approval_required":
                        jobs = json.loads(QUEUE.read_text())
                        report["request"] = dict(digest=proposal(m, jobs), jobs=[
                            {key: j[key] for key in ("method", "stage", "budget", "seed", "opponents",
                                                     "style", "index", "machine", "stop_at") if key in j}
                            for j in jobs])
                        print("Approval required", report["request"], flush=True)
            except Exception as exc:
                report["errors"].append("queue_or_snapshot:"+type(exc).__name__)
                report["queue"] = "review_required"
                print(exc, file=sys.stderr)
            try:
                report["analytics"] = analytics(m, True)
            except Exception as exc:
                report["errors"].append("analytics:"+type(exc).__name__)
                print(exc, file=sys.stderr)
            report["jobs"] = {k: {field: v[field] for field in ("status","stage","method","exit_code") if field in v}
                              for k, v in ledger.items()}
            report["errors"].extend("job:"+k for k, v in ledger.items() if v["status"] == "needs_review")
            m.save(STATE/"status.json", report)
            if args.publish:
                try:
                    m.publish(ROOT, m.BRANCH, report)
                except Exception as exc:
                    report["errors"].append("publish:"+type(exc).__name__)
                    m.save(STATE/"status.json", report)
            print(report["heartbeat_utc"], report.get("queue"), report["errors"], flush=True)
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
