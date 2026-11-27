"""A shared pointwise MLP over a smoothly interpolated trainable feature grid."""
from pathlib import Path

import torch
from torch import nn

from ..neural10_data import REPO
from ..neural10_model import CubicGrid, LocalFlow
from ..neural10_time import TemporalBasis
from ..neural_pinn.cap_gate import OutletGate


GEOMETRY_SOURCE = REPO / "artifacts/neural10_20261120/regular4/anchors_0028.pt"


class DirectField(nn.Module):
    """Map an SI coordinate and time to (u_x, u_y, u_z, p/rho) in SI units."""

    depth = LocalFlow.depth

    def __init__(self, config, lookup, wall_vertices, wall_faces, inlet_table, outlet):
        super().__init__()
        self.config = dict(config)
        rank, width, layers = (config[k] for k in ("rank", "width", "depth"))
        if min(rank, width, layers) < 1 or config["features"] not in ("plain", "forcing"):
            raise ValueError("Expected positive layer dimensions and plain or forcing features")
        self.grid = CubicGrid(config["origin"], config["shape"], config["spacing"])
        self.register_buffer("lookup", torch.as_tensor(lookup, dtype=torch.int32))
        self.register_buffer("wall_vertices", torch.as_tensor(wall_vertices, dtype=torch.float32))
        self.register_buffer("wall_faces", torch.as_tensor(wall_faces, dtype=torch.int32))
        self.register_buffer("table", torch.as_tensor(inlet_table, dtype=torch.float64))
        self.register_buffer("output_scale", torch.tensor([.2, .2, .45, 1.2]))
        self._wall_tree = None
        self.outlet_gate = OutletGate(outlet)
        self.temporal = TemporalBasis((410, 415, 420), self.table, pressure="lagged_diameter")
        # Row zero is the fixed zero feature outside the occupied spline support.
        self.embedding = nn.Embedding(int(self.lookup.max()) + 1, rank, padding_idx=0)
        with torch.no_grad():
            self.embedding.weight.normal_(std=.25)
            self.embedding.weight[0].zero_()
        inputs = rank + 2 + (4 if config["features"] == "forcing" else 0)
        modules = []
        for _ in range(layers):
            modules.extend([nn.Linear(inputs, width), nn.SiLU()])
            inputs = width
        modules.append(nn.Linear(width, 4))
        self.decoder = nn.Sequential(*modules)
        for layer in modules:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def encode(self, xyz, distance=None):
        """Precompute coordinate-only quantities. Keep gradients for spatial AD."""
        idx, weights = self.grid(xyz)
        depth = self.depth(xyz) if distance is None else distance.reshape(-1)
        return dict(idx=self.lookup[idx], w=weights, depth=depth, outlet_gate=self.outlet_gate(xyz))

    def interpolate(self, f):
        values = self.embedding(f["idx"])
        return torch.bmm(f["w"].to(values).unsqueeze(1), values).squeeze(1)

    def decode_latent(self, latent, depth, t):
        """Predict ungated fields in physical units, after interpolation of the code."""
        t = t.reshape(-1).double()
        tau = (t - 4.15) * 20
        near_wall = torch.exp(-depth.reshape(-1) / self.config["wall_width_m"])
        inputs = [latent, tau[:, None].to(latent), near_wall[:, None].to(latent)]
        if self.config["features"] == "forcing":
            # Two independent coordinates of each three-element cardinal weight
            # vector. Derived exclusively from the prescribed inlet speed law.
            wu, wp = self.temporal(t)
            inputs.extend([wu[:, 1:].to(latent), wp[:, 1:].to(latent)])
        return self.decoder(torch.cat(inputs, dim=1)) * self.output_scale

    def raw_decode(self, f, t):
        return self.decode_latent(self.interpolate(f), f["depth"], t)

    def decode(self, f, t):
        raw = self.raw_decode(f, t)
        wall = torch.tanh(f["depth"].reshape(-1, 1) / self.config["wall_width_m"])
        pressure = raw[:, 3:4] * f["outlet_gate"].reshape(-1, 1)
        return torch.cat((raw[:, :3] * wall, pressure), dim=1)

    def forward(self, xyzt):
        return self.decode(self.encode(xyzt[:, :3]), xyzt[:, 3])


def build_model(rank=20, width=96, seed=20261127, features="plain", depth=2):
    """Use only geometry and the independent inlet signal from the prior layout.

    The compact-node mask identifies splines supported by observation coordinates.
    No trained parameter or sampled field is transferred from the source file.
    """
    from ..neural_pinn.cap_gate import prepare_outlet_gate

    source = torch.load(GEOMETRY_SOURCE, map_location="cpu", weights_only=True, mmap=True)
    layout = source["config"]
    state = source["state"]
    config = dict(origin=layout["origin"], shape=layout["shape"], spacing=layout["spacing"],
                  rank=rank, width=width, depth=depth, features=features, seed=seed,
                  wall_width_m=.00045, outlet_width_m=.0005)
    outlet = prepare_outlet_gate(config["outlet_width_m"])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        return DirectField(config, state["lookup"], state["wall_vertices"],
                           state["wall_faces"], state["table"], outlet)


def load_model(path: Path, device="cpu"):
    """Restore the autonomous model solely from its frozen checkpoint."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["kind"] != "direct_embedding":
        raise ValueError("Expected a direct_embedding checkpoint")
    config, state = saved["config"], saved["state"]
    outlet = dict(width_m=config["outlet_width_m"], vertices=state["outlet_gate.vertices"],
                  triangles=state["outlet_gate.faces"])
    model_type = DirectField
    if config.get("decoder_kind") == "conditional":
        from .conditional import ConditionalField
        model_type = ConditionalField
    with torch.random.fork_rng(devices=[]):
        model = model_type(config, state["lookup"], state["wall_vertices"],
                            state["wall_faces"], state["table"], outlet)
    model.load_state_dict(state)
    return model.to(device).eval()
