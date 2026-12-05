"""Repeat the paired clean and six noisy trials locally using a single fixed training recipe."""
import argparse
from pathlib import Path

from ..neural10_data import ROOT, verify
from .baseline import replay
from .evaluate import evaluate
from .fit import fit, RECIPE
from .prepare import prepare
from .report import CASES, run as report


def study(root, cases, reference):
    for case, level, seed in CASES:
        if case not in cases:
            continue
        folder = root / case
        data = folder / "data"
        if not data.exists():
            prepare(data, level / 100, seed or 20261127, extended_clean=(case == "extended"))
        fit(data, folder / "train", RECIPE)
        if case == "clean":
            verify(reference, "a6038b6a62d9d6dbbd67c131d1ea63b93fa599fe7c6ff0df9d5b24722406f3c0")
            if not (root/"score_baseline/per_frame.csv").exists():
                evaluate(reference, root/"score_baseline", original=True)
        else:
            replay(data.resolve(), (folder/"original").resolve())
        if not (folder/"final_score/per_frame.csv").exists():
            evaluate(folder/"train/final/model.pt", folder/"final_score")
    if all((root/name/"final_score/per_frame.csv").exists() for name, _, _ in CASES):
        report(root, root/"report", "final")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--cases", nargs="+", choices=[name for name, _, _ in CASES])
    p.add_argument("--clean-baseline", type=Path,
                   default=ROOT/"results/neural_pinn_20261123/compact20_wall180/model.pt")
    a = p.parse_args()
    study(a.root.resolve(), a.cases or [name for name, _, _ in CASES], a.clean_baseline)
