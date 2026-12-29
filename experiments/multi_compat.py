"""Allow only the reviewed pre-Rainbow -> Rainbow source transition for old runs."""
from copy import deepcopy

# Exact SHA256 pairs. Never waive changes to training code, configuration,
# package versions, plan hashes or any other provenance fields.
BASE = "9b0797f9b0b6129d9b61c806f786272f48420bc1"
BRIDGE = {
    "experiments/multi_algorithm.py": (
        "2456b77bb01022daff14af5f5e6801ef2b8e040a04ef50731e3e757bb3b35b5b",
        "4385a7b3ca76f2b54971b52013e5586e620a40f1adbd92d48866eb82766335d5",
    ),
    "experiments/multi_run.py": (
        "2d7e8faa1d0b7b9e59e302660f636b235194cf943d2be51a4c08afb593df0326",
        "6371f31c3eaf35a618270a23f7e480be8a800a923bd00ae03826814c3be56247",
    ),
    "policies/multi_slime.py": (
        "cb8887558e85e579d37058076beb8616ad70a411274c85328a994fb72a0a2ddf",
        "024b6feba82ee9f908665dcae851355cc7c4a472d0475ceb146a0fa8652dadf6",
    ),
    "evaluation/multi_slime.py": (
        "a1746bc8145b3afe05af911f22e68da59d99925058564390dfcf61d807678931",
        "037e6eb3db18e2f8c732142062e4910c23c41aeace8c70e8fc0208940e7b2703",
    ),
}


def compatible(saved, current):
    if saved == current:
        return True
    if saved["method"] == "rainbow" or saved["source"]["git"] != BASE:
        return False
    expected = deepcopy(saved)
    expected["source"]["git"] = current["source"]["git"]
    hashes = expected["source"]["sources"]
    for name, (old, new) in BRIDGE.items():
        if hashes.get(name) != old:
            return False
        hashes[name] = new
    return expected == current
