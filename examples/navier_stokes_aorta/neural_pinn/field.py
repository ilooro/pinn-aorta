"""Compatibility import; the three-branch implementation lives in its own example."""
import sys

from examples.aorta_three_branch_pinn.neural_pinn import field

sys.modules[__name__] = field
