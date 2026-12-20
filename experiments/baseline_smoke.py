"""Serial by default. All fixtures are generated without historical archives."""
from pathlib import Path
import subprocess
import unittest

from experiments.baselines import run
from experiments.exp1 import save_json
from experiments.exp2 import digest, read
from population.leduc_ood import require, revision


STUDIES = (("fixed","matrix"),("fixed","leduc"),("pfsp","leduc"),("psro","matrix"),("psro","leduc"))


def smoke(root, workers):
    require(workers>=1,"Positive worker count required")
    root.mkdir(parents=True,exist_ok=True)
    file = root/"suite.json"
    suite = dict(studies=[list(x) for x in STUDIES], configs={
        str(p):digest(p) for p in Path("configs").glob("baselines-*-smoke.json")})
    if file.exists():
        require(read(file)==suite,"Incompatible verification directory")
    else:
        require(not any(root.iterdir()), "Use a fresh verification directory")
        save_json(file,suite)
    tests = unittest.defaultTestLoader.discover("tests",pattern="test_baseline*.py")
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    require(result.testsRun and result.wasSuccessful() and not result.skipped,"Baseline tests failed or skipped")
    reports = {}
    for protocol,game in STUDIES:
        name = protocol+"-"+game
        suffix = game if protocol=="fixed" else "pfsp" if protocol=="pfsp" else name
        config = Path(f"configs/baselines-{suffix}-smoke.json")
        output = root/name
        require(read(config)["mode"]=="smoke","Verification requires smoke configuration")
        print("Verifying",name,flush=True)
        for stage in ("freeze" if protocol=="fixed" else "train","evaluate","report"):
            print(name,stage,flush=True)
            run("baseline-"+protocol,stage,game,config,output,workers)
        audit = read(output/"report/audit.json")
        require(audit["runs"]>0 and not audit["failed"] and audit["encounters"]>0,
                f"{name}: incomplete runs, inspect the report")
        reports[name] = audit
    summary = dict(revision=revision(),branch=subprocess.check_output(["git","branch","--show-current"],
                   text=True).strip(),tests=result.testsRun,skipped=len(result.skipped),studies=reports)
    save_json(root/"verification.json",summary)
    print("Verified",len(reports),"studies and",result.testsRun,"unit tests",flush=True)
