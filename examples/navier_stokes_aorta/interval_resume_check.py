"""Compare two actual runs, one uninterrupted and the other resumed."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch


def equal_tree(left, right):
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_tree(left[k], right[k]) for k in left)
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(equal_tree(x, y) for x, y in zip(left, right))
    return left == right


def collect_draws(directory):
    arrays = {}
    for file in sorted(directory.glob("batches_*.npz")):
        with np.load(file, allow_pickle=False) as record:
            for name in record.files:
                arrays.setdefault(name, []).append(record[name])
    return {k: np.concatenate(v) for k, v in arrays.items()}


def check(root):
    dirs = [root / label for label in ("continuous", "staged")]
    states = [torch.load(d / "resume.pt", map_location="cpu", weights_only=True) for d in dirs]
    fit = [json.loads((d / "fit.json").read_text(encoding="utf-8")) for d in dirs]
    initial = [torch.load(d / "initial.pt", map_location="cpu", weights_only=True) for d in dirs]
    model = [torch.load(d / "model.pt", map_location="cpu", weights_only=True) for d in dirs]
    batches = [collect_draws(d) for d in dirs]
    checks = dict(initial_model=equal_tree(*initial), final_model=equal_tree(*model),
                  optimizer=equal_tree(*(s["optimizer"] for s in states)),
                  step=states[0]["step"] == states[1]["step"],
                  same_batch_keys=batches[0].keys() == batches[1].keys())
    checks.update({f"draw_{k}": np.array_equal(v, batches[1].get(k)) for k, v in batches[0].items()})
    result = dict(bitwise_equal=all(checks.values()), checks=checks, step=states[0]["step"],
                  elapsed_training_s={d.name: f["training_s"] for d,f in zip(dirs,fit)},
                  max_abs_parameter_difference=max(
                      (v - states[1]["correction"][k]).abs().max().item()
                      for k,v in states[0]["correction"].items()))
    (root / "resume_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not result["bitwise_equal"]:
        raise AssertionError(result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Parent of continuous/ and staged/")
    check(parser.parse_args().directory)
