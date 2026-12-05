"""Compare neural readouts using the same frozen, observation-specific spatial fits."""
import argparse
from pathlib import Path
import subprocess
import sys

from ..neural10_data import REPO, ROOT, read_json, sha, verify
from ..simplified.report import CASES


def verified_inputs(case):
    lineage = read_json(Path(__file__).parents[1] / "simplified/results/lineage.json")[case]
    paths = [ROOT / entry for entry in lineage["jet_inputs"]]
    data = next(p.parent for p in paths if p.name == "manifest.json")
    parent = next(p for p in paths if p.name == "freeze.json")
    slope = parent.with_name("model.pt")
    baseline_jet = next(p for p in paths if p.name == "model.pt" and p != slope)
    previous = read_json(baseline_jet.with_name("freeze.json"))
    verify(baseline_jet, lineage["jet_sha256"])
    verify(slope, previous["source_sha256"])
    verify(slope, read_json(parent)["model_sha256"])
    verify(data / "manifest.json", lineage["observation_manifest_sha256"])
    if read_json(parent)["noisy_manifest_sha256"] != lineage["observation_manifest_sha256"]:
        raise ValueError("Spatial fit belongs to another observation realization")
    for name, expected in lineage["fields_sha256"].items():
        verify(data / name, expected)
    return data, slope


def series(root, cases):
    package = "examples.aorta_three_branch_pinn"
    root.mkdir(parents=True, exist_ok=True)
    recipe = read_json(Path(__file__).with_name("recipe.json"))
    options = recipe["stages"][-1][2][3:]
    for case in cases:
        run, score = root / case, root / (case + "_score")
        data, slope = verified_inputs(case)
        if not (run / "freeze.json").exists():
            with (root / (case + ".log")).open("x", encoding="utf8") as log:
                subprocess.run([sys.executable, "-u", "-m", package + ".single_physics.train",
                                data, slope, run, *options], stdout=log, stderr=subprocess.STDOUT,
                               cwd=REPO, check=True)
        freeze = read_json(run / "freeze.json")
        verify(run / "model.pt", freeze["model_sha256"])
        verify(run / "config.json", freeze["config_sha256"])
        config = read_json(run / "config.json")["options"]
        expected = dict(zip(options[::2], options[1::2]))
        if (freeze["manifest_sha256"] != sha(data / "manifest.json") or
                freeze["source_sha256"] != sha(slope) or config["steps"] != int(expected["--steps"]) or
                config["subdivisions"] != int(expected["--slabs"]) or
                config.get("frame_period", 0) != int(expected.get("--frame-period", 0))):
            raise ValueError(f"Stored training run differs from recipe for {case}")
        if not (score / "decision.json").exists():
            subprocess.run([sys.executable, "-u", "-m", package + ".simplified.evaluate",
                            run / "model.pt", score], cwd=REPO, check=True)
        if read_json(score / "freeze.json")["checkpoint"]["sha256"] != freeze["model_sha256"]:
            raise ValueError("Score belongs to a different checkpoint")
        print(case, read_json(score / "decision.json")["Direct"]["native_lumen"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--cases", nargs="+", choices=[c for c, _, _ in CASES], required=True)
    args = p.parse_args()
    series(args.root.resolve(), args.cases)
