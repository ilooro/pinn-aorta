"""Evaluation loader that reuses geometry at repeated spatial controls."""
import torch
from torch import nn

from .field import load_model as load_field


class FixedGeometryEvaluator(nn.Module):
    """Cache only the predicted model's geometric wall distances, in metres."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.depths = {}

    def forward(self, xyzt):
        if torch.is_grad_enabled():
            return self.model(xyzt)
        xyz = xyzt[:, :3]
        # Identify exactly equal coordinate batches, including their order and dtype.
        # Keep the keys on CPU. The values contain only geometry, never a field.
        coords = xyz.detach().contiguous().cpu().numpy()
        key = (coords.dtype.str, coords.shape, coords.tobytes())
        if key not in self.depths:
            self.depths[key] = self.model.depth(xyz)
        features = self.model.encode(xyz, distance=self.depths[key])
        return self.model.decode(features, xyzt[:, 3])


def load_model(path, device="cpu"):
    return FixedGeometryEvaluator(load_field(path, device)).eval()
