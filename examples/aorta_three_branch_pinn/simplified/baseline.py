"""Replay the published noisy baseline with exactly the supplied paired observations."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from ..neural10_data import REPO, sha, write_json

PACKAGE = "examples.aorta_three_branch_pinn"
STENCIL = REPO / "artifacts/neural10_20261120/slopes_verified/collocation.npz"


def replay(data, out, through="score"):
    out.mkdir(parents=True, exist_ok=True)
    steps = [
        ("fit", "noisy_anchors.fit", ["--data", data, "--out", out/"fit", "--spacing", ".00057",
         "--neighbours", "120", "--u-penalty", ".06", "--p-penalty", "50", "--ridge", ".006",
         "--wall-weight", ".18", "--steps", "26", "--temporal-exponent", ".6", "--wall-profile",
         "--full-inlet", "--divergence", "4", "--divergence-points", "120000", "--seed", "20261127"]),
        ("pressure", "noisy_anchors.smooth_pressure", ["--data", data, "--start", out/"fit/anchors.pt",
         "--out", out/"pressure"]),
        ("slopes", "neural10_slopes", [out/"pressure/anchors.pt", out/"slopes", "--device", "cuda", "--stencil", STENCIL]),
        ("solenoidal", "noisy_anchors.solenoidal", [out/"slopes/model.pt", out/"solenoidal", "--steps", "95"]),
        ("jet", "noisy_anchors.train", ["jet", "--noisy-data", data, "--source", out/"solenoidal/model.pt",
         "--out", out/"jet", "--subdivisions", "12", "--no-midpoints", "--weak-radius-mm", "1.35",
         "--weak-centres", "8192", "--curl-weight", ".3", "--steps", "1600"]),
        ("joint", "noisy_anchors.train", ["joint", "--noisy-data", data, "--source", out/"jet/model.pt",
         "--out", out/"joint", "--no-midpoints", "--steps", "180"]),
        ("score", "neural10_eval", ["--name", "jointCurlF", "--checkpoint", out/"joint/model.pt",
         "--config", out/"joint/config.json", "--loader", PACKAGE+".neural_pinn.eval_geometry:load_model",
         "--device", "cuda", "--batch-size", "2048", "--out", out/"score"]),
    ]
    execute(data, out, steps, through)


def execute(data, out, steps, through):
    data_sha = sha(data / "manifest.json")
    for step, module, arguments in steps:
        argv = [sys.executable, "-u", "-m", PACKAGE+"."+module, *map(str, arguments)]
        stamp = out / (step + "_done.json")
        if stamp.exists():
            previous = json.loads(stamp.read_text())
            if previous["argv"] != argv or previous["manifest_sha256"] != data_sha:
                raise ValueError("Resume inputs changed")
            if step == through:
                break
            continue
        start = perf_counter()
        print(step, flush=True)
        with (out/(step+".log")).open("x", encoding="utf8") as log:
            subprocess.run(argv, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
        write_json(stamp, dict(argv=argv, manifest_sha256=data_sha, elapsed_s=perf_counter()-start))
        if step == through:
            break


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--through", choices=("fit","pressure","slopes","solenoidal","jet","joint","score"), default="score")
    args = p.parse_args()
    replay(args.data.resolve(), args.out.resolve(), args.through)
