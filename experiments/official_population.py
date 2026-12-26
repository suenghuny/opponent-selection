"""Review-gated export of the ten predeclared checkpoints, never a training callback."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil

CANDIDATES = tuple(range(2750000, 5000001, 250000))


def export(run, output, confirmed):
    if not confirmed:
        raise ValueError("Review the training results and videos before exporting")
    runtime = json.loads((run / "runtime.json").read_text())
    if runtime["stage"] != "train" or runtime["sb"] != "2.10.2":
        raise ValueError("Only production PPO1 training runs are eligible")
    if runtime["mode"] == "selfplay" and not any(run.glob("history_*.zip")):
        raise ValueError("No promoted self-play champion")
    for step in range(500000, 5000001, 500000):
        folder = run / f"step-{step:010d}"
        report = json.loads((folder / "report.json").read_text())
        if report["step"] != step or report["games"] != 100:
            raise ValueError(f"Incomplete evaluation at {step}")
        for name in ("rnn", "random", "initial"):
            if not (folder / f"vs_{name}.mp4").stat().st_size:
                raise ValueError(f"Missing match at {step}")
    sources = []
    for step in CANDIDATES:
        folder = run / f"step-{step:010d}"
        path = folder / "model.zip"
        data = json.loads((folder / "checkpoint.json").read_text())
        if data["step"] != step or data["model_sha256"] != sha256(path.read_bytes()).hexdigest():
            raise ValueError(f"Invalid checkpoint at {step}")
        sources.append((path, data))
    output.mkdir(parents=True, exist_ok=False)
    for path, data in sources:
        data["file"] = f"step-{data['step']:010d}.zip"
        shutil.copyfile(path, output / data["file"])
    manifest = dict(run=str(run.resolve()), runtime=runtime,
                    candidates=[data for _, data in sources])
    (output / "population_candidates.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--confirm-learning", action="store_true", required=True)
    args = parser.parse_args()
    export(args.run, args.output, args.confirm_learning)
