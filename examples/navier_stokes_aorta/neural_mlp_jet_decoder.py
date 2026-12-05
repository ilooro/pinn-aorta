"""Compatibility import; the three-branch implementation lives in its own example."""
import sys

from examples.aorta_three_branch_pinn import neural_mlp_jet_decoder

sys.modules[__name__] = neural_mlp_jet_decoder
