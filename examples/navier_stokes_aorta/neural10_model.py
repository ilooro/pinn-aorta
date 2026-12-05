"""Compatibility import; the three-branch implementation lives in its own example."""
import sys

from examples.aorta_three_branch_pinn import neural10_model

sys.modules[__name__] = neural10_model
