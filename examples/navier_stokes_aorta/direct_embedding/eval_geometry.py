"""Reuse only geometric distances when evaluating the same spatial sites."""
from ..neural_pinn.eval_geometry import FixedGeometryEvaluator
from .field import load_model as load_field


def load_model(path, device="cpu"):
    return FixedGeometryEvaluator(load_field(path, device)).eval()
