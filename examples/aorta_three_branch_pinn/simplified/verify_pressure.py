"""Rebuild the single pressure solve and compare every tensor with the matched published fit."""
import argparse
from pathlib import Path

import torch

from ..neural10_data import sha, write_json
from ..neural10_model import load_model
from .pressure import fit


def verify_case(data, source, baseline, out):
    if not out.exists():
        fit(data, source, out, paired_order=True)
    rebuilt = out / "anchors.pt"
    original, direct = load_model(baseline), load_model(rebuilt)
    if original.config != direct.config:
        raise ValueError("Different spatial model configurations")
    left, right = original.state_dict(), direct.state_dict()
    if left.keys() != right.keys():
        raise ValueError("Different model state layouts")
    changed = [k for k in left if not torch.equal(left[k], right[k])]
    result = dict(source_sha256=sha(source), baseline_sha256=sha(baseline), direct_sha256=sha(rebuilt),
                  tensor_count=len(left), changed_tensors=changed, manifest_sha256=sha(data/"manifest.json"))
    write_json(out / "equivalence.json", result)
    print(out, result, flush=True)
    if changed:
        raise ValueError("Single-solve checkpoint differs from the published fit")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "source", "baseline", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    verify_case(a.data, a.source, a.baseline, a.out)
