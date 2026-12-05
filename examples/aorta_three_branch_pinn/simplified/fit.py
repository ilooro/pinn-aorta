"""Train the same compact PINN from the supplied three observation frames at every noise level."""
import argparse
import json
from pathlib import Path

from ..neural10_data import REPO, read_json, sha, write_json
from .baseline import execute

RECIPE = Path(__file__).with_name("recipe.json")


def fit(data, out, recipe):
    data, out = data.resolve(), out.resolve()
    spec = read_json(recipe)
    manifest = read_json(data / "manifest.json")
    if manifest["frames"] != spec["train_frames"] or manifest["frames"] != [410, 415, 420]:
        raise ValueError("Unexpected observation times")
    out.mkdir(parents=True, exist_ok=True)
    names = dict(data=str(data), out=str(out), repo=str(REPO))
    steps = [(name, module, [arg.format(**names) for arg in args]) for name, module, args in spec["stages"]]
    record = dict(recipe_sha256=sha(recipe), manifest_sha256=sha(data/"manifest.json"), stages=steps)
    frozen = out / "training_plan.json"
    if frozen.exists() and read_json(frozen) != json.loads(json.dumps(record)):
        raise ValueError("Output directory has a different training plan")
    write_json(frozen, record)
    execute(data, out, steps, "final")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--config", type=Path, default=RECIPE)
    args = parser.parse_args()
    fit(args.data, args.out, args.config)
