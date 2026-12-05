"""Test one unused noise realization after freezing the five-stage recipe."""
import argparse
from pathlib import Path
import subprocess
import sys

from ..neural10_data import REPO, read_json, sha, verify, write_json
from ..simplified.fit import RECIPE as BASELINE_RECIPE
from ..simplified.fit import fit
from ..simplified.prepare import prepare


def run(root):
    case = root.resolve()
    case.mkdir(parents=True, exist_ok=False)
    recipe = Path(__file__).with_name("recipe.json")
    baseline = read_json(BASELINE_RECIPE)
    if read_json(recipe)["stages"][:4] != baseline["stages"][:4]:
        raise ValueError("The two recipes cannot share a spatial fit")
    seed, level = 20261202, .25
    write_json(case / "registration.json", dict(seed=seed, level=level, final_recipe_sha256=sha(recipe),
        baseline_recipe_sha256=sha(BASELINE_RECIPE), selection="locked before preparing observations",
        test="both fields strictly below 10 percent on each registered hidden lumen frame"))
    data, new, old = case / "data", case / "train", case / "baseline"
    prepare(data, level, seed)
    fit(data, new, recipe)
    old.mkdir()
    package = "examples.aorta_three_branch_pinn."
    for name, module, args in baseline["stages"][4:]:
        dest = old / name
        args = [s.replace("{out}/solenoidal", str(new / "solenoidal"))
                .format(out=old, data=data, repo=REPO) for s in args]
        with (old / (name + ".log")).open("x", encoding="utf8") as log:
            subprocess.run([sys.executable, "-u", "-m", package + module, *args],
                           cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
        verify(dest / "model.pt", read_json(dest / "freeze.json")["model_sha256"])
    for label, path in (("new", new), ("baseline", old)):
        subprocess.run([sys.executable, "-u", "-m", package + "simplified.evaluate",
                        path / "final/model.pt", case / (label + "_score")], cwd=REPO, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
