import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn import functional as F

from .geometry import CubicGrid, OutletGate, _tensor
from .time_basis import TemporalBasis


class JetDecoder(nn.Module):
    """Decode the velocity and pressure knots at each spatial node."""

    def __init__(self, node_positions, output_scale, *, latent_size, width):
        super().__init__()
        self.register_buffer("positions", node_positions.detach().clone())
        self.register_buffer("output_scale", output_scale.detach().clone())
        self.latent = nn.Embedding(len(node_positions), latent_size)
        nn.init.normal_(self.latent.weight, std=0.1)
        self.hidden = nn.Sequential(
            nn.Linear(latent_size + 3, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.readout = nn.Linear(width, output_scale.numel())

    def forward(self, node_ids=None):
        if node_ids is None:
            position, code = self.positions, self.latent.weight
        else:
            position, code = self.positions[node_ids], self.latent(node_ids)
        decoded = self.readout(self.hidden(torch.cat((position, code), dim=-1)))
        return decoded.unflatten(-1, self.output_scale.shape) * self.output_scale


class AnchorField(nn.Module):
    def __init__(self, config, wall_vertices, wall_faces, inlet_table, lookup, n_weights):
        super().__init__()
        self.config = dict(config)
        frames = config["frames"]
        self.temporal = TemporalBasis(
            frames, inlet_table, velocity=config["velocity"], pressure=config["pressure"]
        )
        self.grid = CubicGrid(config["origin"], config["shape"], config["spacing"])
        self.coarse = CubicGrid(config["coarse_origin"], config["coarse_shape"], config["coarse_spacing"])
        self.register_buffer("wall_vertices", _tensor(wall_vertices))
        self.register_buffer("wall_faces", torch.as_tensor(wall_faces, dtype=torch.int32))
        self.register_buffer("table", torch.as_tensor(inlet_table, dtype=torch.float64))
        self.register_buffer("lookup", torch.as_tensor(lookup, dtype=torch.int32))
        self.coefficients = nn.Parameter(torch.zeros(n_weights, 2, len(frames), 4))
        self.bubbles = nn.Parameter(
            torch.zeros(self.coarse.size, (len(frames) - 1) * config.get("harmonics", 1), 4)
        )
        self._wall_tree = None

    def depth(self, xyz):
        """Wall distance in metres using 12 candidate triangles."""
        if self._wall_tree is None:
            vertices = self.wall_vertices.detach().cpu().numpy()
            faces = self.wall_faces.detach().cpu().numpy()
            self._wall_tree = cKDTree(vertices[faces].mean(axis=1))
        _, near = self._wall_tree.query(xyz.detach().cpu().numpy(), k=min(12, self._wall_tree.n))
        if near.ndim == 1:
            near = near[:, None]
        ix = torch.as_tensor(near, device=xyz.device, dtype=torch.long)
        corners = (self.wall_vertices[self.wall_faces[ix].long()] - xyz[:, None, None, :]) * 1000
        a, b, c = corners.unbind(2)
        ab, ac = b - a, c - a

        def dot(u, v):
            return (u * v).sum(-1)

        aa, bb, cc = dot(ab, ab), dot(ab, ac), dot(ac, ac)
        d, e = -dot(a, ab), -dot(a, ac)
        den = (aa * cc - bb**2).clamp_min(1e-20)
        v, w = (cc * d - bb * e) / den, (aa * e - bb * d) / den
        interior = (v >= 0) & (w >= 0) & (v + w <= 1)

        def edge(p, q):
            delta = q - p
            s = (-dot(p, delta) / dot(delta, delta).clamp_min(1e-20)).clamp(0, 1)
            return p + s[..., None] * delta

        edge_sq = torch.stack([dot(y, y) for y in (edge(a, b), edge(b, c), edge(c, a))], -1).amin(-1)
        foot = a + v[..., None] * ab + w[..., None] * ac
        sq = torch.where(interior, dot(foot, foot), edge_sq).amin(-1)
        return sq.clamp_min(1e-20).sqrt() * 0.001

    def encode(self, xyz, distance=None):
        distance = self.depth(xyz) if distance is None else distance
        idx, weight = self.grid(xyz)
        ci, cw = self.coarse(xyz)
        return {"idx": self.lookup[idx], "w": weight, "ci": ci.int(), "cw": cw, "depth": distance}

    @staticmethod
    def _combine(coefficients, idx, weights):
        values = coefficients[idx.long()]
        return torch.bmm(weights[:, None, :], values.flatten(2)).reshape(len(weights), *values.shape[2:])


class AortaFlow(AnchorField):
    def __init__(self, config, state, active, positions, scale):
        super().__init__(
            config,
            state["wall_vertices"],
            state["wall_faces"],
            state["table"],
            state["lookup"],
            len(state["coefficients"]),
        )
        del self.bubbles
        bg = config["background_grid"]
        self.background_grid = CubicGrid(bg["origin"], bg["shape"], bg["spacing"])
        self.register_buffer("background_weights", torch.zeros(self.background_grid.size, 4, 4))
        self.cap = OutletGate(config["cap"])
        self.register_buffer("active", active.to(torch.long))
        lookup = torch.zeros(self.coarse.size, dtype=torch.int32)
        lookup[active] = torch.arange(1, len(active) + 1, dtype=lookup.dtype)
        self.register_buffer("node_lookup", lookup)
        self.jet_mlp = JetDecoder(
            positions, scale, latent_size=config["latent_size"], width=config["width"]
        )
        self._table_cache = None
        self.requires_grad_(False)
        self.jet_mlp.requires_grad_(True)

    def encode(self, xyz, distance=None):
        f = super().encode(xyz, distance)
        f["bi"], f["bw"] = self.background_grid(xyz)
        z = xyz[:, 2]
        window = ((z - self.config["zlo"]) / 0.008).clamp(0, 1) * ((self.config["zhi"] - z) / 0.008).clamp(
            0, 1
        )
        f["envelope"] = window.square() * (3 - 2 * window)
        f["pressure_gate"] = self.cap(xyz)
        return f

    def anchor_modes(self, f):
        local = self._combine(self.coefficients, f["idx"], f["w"])
        modes = torch.lerp(local[:, 0], local[:, 1], torch.exp(-f["depth"] / 0.00045)[:, None, None])
        previous = self._combine(self.background_weights, f["bi"], f["bw"])
        modes = torch.cat((modes, previous), 1)
        return modes

    def clock(self, t):
        wu, wp = self.temporal(t)
        curve = self.temporal.curvature(t)
        _, _, s = self.temporal.segment(t.double())
        h = torch.stack((curve, curve * (2 * s - 1).to(t.dtype)[:, None]), 2).flatten(1)
        wu, wp = torch.cat((wu, h), 1), torch.cat((wp, h), 1)
        return wu, wp

    def train(self, mode=True):
        self._table_cache = None
        return super().train(mode)

    def _apply(self, fn, *args, **kwargs):
        self._table_cache = None
        return super()._apply(fn, *args, **kwargs)

    def modes_table(self):
        if self.training or torch.is_grad_enabled():
            return F.pad(self.jet_mlp(), (0, 0, 0, 0, 1, 0))
        versions = tuple(parameter._version for parameter in self.jet_mlp.parameters())
        if self._table_cache is None or self._table_cache[0] != versions:
            table = F.pad(self.jet_mlp(), (0, 0, 0, 0, 1, 0))
            self._table_cache = (versions, table)
        return self._table_cache[1]

    def decode(self, f, t):
        modes = self.anchor_modes(f)
        wu, wp = self.clock(t)
        velocity = (wu[:, :, None] * modes[:, :, :3]).sum(dim=1)
        pressure = (wp * modes[:, :, 3]).sum(dim=1, keepdim=True)
        field = torch.cat((velocity, pressure), dim=1)
        n = self.config["slabs"]
        left, _, frac = self.temporal.segment(t.double())
        phase = (frac * n).clamp(0, n)
        cell = phase.floor().long().clamp(0, n - 1)
        w_right = (phase - cell).to(field.dtype)
        offset = left.argmax(dim=1) * (n - 1)
        node = self.node_lookup[f["ci"].long()].long()
        table = self.modes_table()
        for knot, weight in ((cell, 1 - w_right), (cell + 1, w_right)):
            slot = offset + (knot - 1).clamp(0, n - 2)
            local = (table[node, slot[:, None]] * f["cw"][:, :, None]).sum(dim=1)
            gate = weight * ((knot > 0) & (knot < n)) * f["envelope"]
            field = field + gate[:, None] * local
        wall = torch.tanh(f["depth"] / 0.00045)
        return torch.cat((field[:, :3] * wall[:, None], field[:, 3:] * f["pressure_gate"][:, None]), dim=1)

    def forward(self, xyzt):
        return self.decode(self.encode(xyzt[:, :3]), xyzt[:, 3])


def load_model(checkpoint, device="cpu"):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if data.get("kind") != "global_anchor_pinn":
        raise ValueError("Expected an AortaFlow checkpoint")
    state = data["state"]
    model = AortaFlow(
        data["config"], state, state["active"], state["jet_mlp.positions"], state["jet_mlp.output_scale"]
    )
    model.load_state_dict(state)
    return model.to(device).eval()
