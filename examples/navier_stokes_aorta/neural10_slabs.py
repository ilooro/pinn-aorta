"""Compatibility import; the three-branch implementation lives in its own example."""
import sys

if __name__ == "__main__":
    from runpy import run_module

    run_module("examples.aorta_three_branch_pinn.neural10_slabs", run_name="__main__")
else:
    from examples.aorta_three_branch_pinn import neural10_slabs

    sys.modules[__name__] = neural10_slabs
