"""Run the original clean jet or the original clean joint trainer from its source snapshot."""
import argparse
import importlib
import importlib.util
from pathlib import Path
import runpy
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__, add_help=False)
    p.add_argument("stage", choices=("jet", "joint"))
    args, rest = p.parse_known_args()
    if args.stage == "jet":
        name = "examples.navier_stokes_aorta"
        entry = "neural_mlp_jet_train"
    else:
        name = "examples.navier_stokes_aorta.neural_pinn"
        entry = "train"
    package = importlib.import_module(name)
    directory = Path(__file__).resolve().parent / ("original_" + args.stage)
    package.__path__ = [str(directory), *package.__path__]
    module = name + "." + entry
    if Path(importlib.util.find_spec(module).origin).parent != directory:
        raise RuntimeError(f"Source snapshot of {module} was not selected")
    sys.argv = [module, *rest]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
