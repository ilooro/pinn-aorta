"""Frozen-weight counterfactual loaders for the registered scorer."""
from ..neural_pinn.eval_geometry import FixedGeometryEvaluator
from .field import load_model


def linear_clock(path, device="cpu"):
    model = load_model(path, device)
    model.temporal.velocity = "linear"
    model.temporal.pressure = "linear"
    return FixedGeometryEvaluator(model).eval()


def without_jet(path, device="cpu"):
    model = load_model(path, device)
    model.jet_enabled = False
    return FixedGeometryEvaluator(model).eval()
