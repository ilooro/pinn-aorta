"""Smooth distance model. Inputs/outputs of forward() are physical meters."""
import torch
from torch import nn


class WallDistanceModel(nn.Module):
    def __init__(self, center, length, width=128, depth=4, fourier_frequencies=None):
        super().__init__()
        if length <= 0 or depth < 1 or width < 1:
            raise ValueError("Positive length, depth and width required")
        self.width, self.depth = int(width), int(depth)
        self.register_buffer("center", torch.as_tensor(center, dtype=torch.float32))
        self.register_buffer("length", torch.tensor(float(length), dtype=torch.float32))
        frequencies = [] if fourier_frequencies is None else list(fourier_frequencies)
        if any(f <= 0 for f in frequencies):
            raise ValueError("Fourier frequencies must be positive")
        self.register_buffer("frequencies", torch.tensor(frequencies, dtype=torch.float32))
        input_width = 3 + 6*len(frequencies)
        layers = []
        for i in range(depth):
            layer = nn.Linear(input_width if i == 0 else width, width)
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
            layers.extend([layer, nn.Tanh()])
        layers.append(nn.Linear(width, 1))
        nn.init.xavier_uniform_(layers[-1].weight, gain=.1)
        nn.init.zeros_(layers[-1].bias)
        self.network = nn.Sequential(*layers)

    def normalized(self, xi):
        """D=d/L, xi=(x-center)/L. Therefore grad_xi D = grad_x d."""
        if self.frequencies.numel():
            phase = 2*torch.pi*xi.unsqueeze(-1)*self.frequencies
            xi = torch.cat([xi, phase.sin().flatten(1), phase.cos().flatten(1)], dim=-1)
        return self.network(xi)

    def forward(self, xyz_m):
        return self.normalized((xyz_m-self.center)/self.length)*self.length

    def specification(self):
        return {"center": self.center.detach().cpu().tolist(),
                "length": float(self.length.detach().cpu()),
                "width": self.width, "depth": self.depth,
                "fourier_frequencies": self.frequencies.detach().cpu().tolist()}


def load_distance_model(checkpoint_path, device="cpu", freeze=True):
    # Checkpoints contain tensors and plain dictionaries, never pickled model objects.
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model = WallDistanceModel(**checkpoint["model_spec"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    if freeze:
        model.requires_grad_(False)
    return model, checkpoint


class DistanceFeatureWrapper(nn.Module):
    """Append normalized distance to a flow network accepting FIVE inputs.

    flow_model must be constructed with input_dim=5, output_dim=4. The outer
    interface stays (x_scaled, y_scaled, z_scaled, t_scaled). Geometry stays in
    the autograd graph; frozen parameters do not mean detached coordinates.
    """
    def __init__(self, flow_model, distance_model, point_mean, point_std):
        super().__init__()
        self.flow_model = flow_model
        self.distance_model = distance_model.requires_grad_(False).eval()
        self.register_buffer("point_mean", torch.as_tensor(point_mean, dtype=torch.float32)[:3].clone())
        self.register_buffer("point_std", torch.as_tensor(point_std, dtype=torch.float32)[:3].clone())

    def forward(self, xt_scaled):
        xyz = xt_scaled[:, :3]*self.point_std + self.point_mean
        D = self.distance_model(xyz)/self.distance_model.length
        return self.flow_model(torch.cat([xt_scaled, D], dim=-1))
