"""Coordinate-to-field spline PINN, with a body-fitted no-slip output gate.

All spatial field coefficients are learned weights of compact, overlapping
cubic basis neurons. The supervised initialization fits these weights by
least squares. The checkpoint contains weights, spline layout, wall geometry
and the independent inlet law. No CFD observation arrays are serialized.
"""
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
import torch
from torch import nn


def _tensor(x):
    return torch.as_tensor(np.ascontiguousarray(x), dtype=torch.float32)


class CubicGrid(nn.Module):
    """Tensor products of uniform cardinal cubic B-splines, in metres."""

    def __init__(self, origin, shape, spacing):
        super().__init__()
        self.register_buffer("origin", _tensor(origin))
        self.shape = tuple(int(n) for n in shape)
        self.spacing = float(spacing)
        self.size = int(np.prod(self.shape))
        self.register_buffer("jumps", torch.cartesian_prod(*([torch.arange(4)] * 3))
                             @ torch.tensor([self.shape[1]*self.shape[2], self.shape[2], 1]))

    def forward(self, xyz):
        pos = (xyz - self.origin) / self.spacing
        base = pos.floor().long()
        frac = pos - base
        # Training and evaluation can include open caps and points projected
        # onto the surface. Clamp only the padded outer bounding box.
        cell = torch.stack([(base[:, i]-1).clamp(0, n-4) for i, n in enumerate(self.shape)], 1)
        flat = (cell[:, 0]*self.shape[1] + cell[:, 1])*self.shape[2] + cell[:, 2]
        weights = torch.stack(((1-frac)**3, 4-6*frac**2+3*frac**3,
                               1+3*frac+3*frac**2-3*frac**3, frac**3), -1)/6
        weight = (weights[:, 0, :, None, None] * weights[:, 1, None, :, None]
                  * weights[:, 2, None, None, :]).flatten(1)
        return flat[:, None]+self.jumps, weight


def _fit_grid(grid, xyz, targets, depth, steps):
    """Diagonally preconditioned least squares on the actual observed pairs.

    Two spline banks describe the lumen and the quickly varying wall layer.
    Matrix products use only the 64 basis functions active at each point.
    """
    n = len(xyz)
    indices = np.empty((n, 64), np.int32)
    weights = np.empty((n, 64), np.float32)
    with torch.no_grad():
        for start in range(0, n, 4096):
            section = slice(start, min(start+4096, n))
            ind, val = grid(_tensor(xyz[section]))
            indices[section] = ind.numpy()
            weights[section] = val.numpy()
    active = np.unique(indices)
    lookup = np.zeros(grid.size, np.int32)
    lookup[active] = np.arange(1, len(active)+1)
    for start in range(0, n, 8192):
        indices[start:start+8192] = lookup[indices[start:start+8192]]
    size = len(active)+1
    matrix = sparse.csr_matrix((weights.ravel(), indices.ravel(),
                                np.arange(0, 64*n+1, 64, dtype=np.int32)), shape=(n, size))
    transpose = matrix.T.tocsr()
    surface = np.exp(-depth/.00045).astype(np.float32)
    mixture = [1-surface, surface]
    g = np.tanh(depth/.00045).astype(np.float32)
    observed = targets.copy()
    observed[..., :3] /= np.maximum(g, .009)[:, None, None]
    observed = observed.reshape(n, -1)

    def forward(coeff):
        return sum(scale[:, None]*(matrix @ c) for c, scale in zip(coeff, mixture))

    def adjoint(y):
        return np.stack([transpose @ (scale[:, None]*y) for scale in mixture])

    diagonal = np.stack([np.bincount(indices.ravel(),
                         (weights * scale[:, None]).ravel() ** 2, minlength=size)
                         for scale in mixture]).astype(np.float32)
    # An absolute ridge at infrequently touched coefficients stabilizes open
    # boundaries; the relative term controls correlated wall/lumen bases.
    ridge = .0006 + .0003*diagonal
    precondition = 1/(diagonal+ridge)
    rhs = adjoint(observed)
    c = np.zeros_like(rhs)
    residual = rhs.copy()
    direction = precondition[..., None]*residual
    dot = np.sum(residual*direction, axis=(0, 1), dtype=np.float64)
    for _ in range(steps):
        image = forward(direction)
        normal = adjoint(image) + ridge[..., None]*direction
        denom = np.sum(direction*normal, axis=(0, 1), dtype=np.float64)
        alpha = (dot/np.maximum(denom, 1e-30)).astype(np.float32)
        c += direction*alpha
        residual -= normal*alpha
        scaled = precondition[..., None]*residual
        new_dot = np.sum(residual*scaled, axis=(0, 1), dtype=np.float64)
        direction = scaled + direction*(new_dot/np.maximum(dot, 1e-30)).astype(np.float32)
        dot = new_dot
    return lookup, c.transpose(1, 0, 2).reshape(size, 2, *targets.shape[1:])


class LocalFlow(nn.Module):
    def __init__(self, config, wall_vertices, wall_faces, inlet_table, lookup, n_weights):
        super().__init__()
        from .neural10_time import TemporalBasis
        self.config = dict(config)
        frames = config["frames"]
        self.temporal = TemporalBasis(frames, inlet_table, velocity=config["velocity"],
                                      pressure=config["pressure"])
        self.grid = CubicGrid(config["origin"], config["shape"], config["spacing"])
        self.coarse = CubicGrid(config["coarse_origin"], config["coarse_shape"],
                                config["coarse_spacing"])
        self.register_buffer("wall_vertices", _tensor(wall_vertices))
        self.register_buffer("wall_faces", torch.as_tensor(wall_faces, dtype=torch.int32))
        self.register_buffer("table", torch.as_tensor(inlet_table, dtype=torch.float64))
        self.register_buffer("lookup", torch.as_tensor(lookup, dtype=torch.int32))
        self.coefficients = nn.Parameter(torch.zeros(n_weights, 2, len(frames), 4))
        self.bubbles = nn.Parameter(torch.zeros(self.coarse.size,
                                                (len(frames)-1)*config.get("harmonics", 1), 4))
        self._wall_tree = None

    def depth(self, xyz):
        """Distance to the nearest wall triangle among 12 neighboring faces.

        Neighbor search only chooses support. Distances to triangle interiors,
        edges and vertices are evaluated directly in torch, with their true
        spatial derivatives away from geometric medial axes.
        """
        if self._wall_tree is None:
            vertices = self.wall_vertices.detach().cpu().numpy()
            faces = self.wall_faces.detach().cpu().numpy()
            self._wall_tree = cKDTree(vertices[faces].mean(axis=1))
        _, near = self._wall_tree.query(xyz.detach().cpu().numpy(), k=min(12, self._wall_tree.n))
        if near.ndim == 1:
            near = near[:, None]
        ix = torch.as_tensor(near, device=xyz.device, dtype=torch.long)
        # Work in millimetres to retain conditioning at native wall resolution.
        corners = (self.wall_vertices[self.wall_faces[ix].long()] - xyz[:, None, None, :])*1000
        a, b, c = corners.unbind(2)
        ab, ac = b-a, c-a
        dot = lambda u, v: (u*v).sum(-1)
        aa, bb, cc = dot(ab, ab), dot(ab, ac), dot(ac, ac)
        d, e = -dot(a, ab), -dot(a, ac)
        den = (aa*cc-bb**2).clamp_min(1e-20)
        v, w = (cc*d-bb*e)/den, (aa*e-bb*d)/den
        interior = (v >= 0) & (w >= 0) & (v+w <= 1)
        def edge(p, q):
            delta = q-p
            s = (-dot(p, delta)/dot(delta, delta).clamp_min(1e-20)).clamp(0, 1)
            return p+s[..., None]*delta
        edge_sq = torch.stack([dot(y, y) for y in (edge(a, b), edge(b, c), edge(c, a))], -1).amin(-1)
        foot = a + v[..., None]*ab + w[..., None]*ac
        sq = torch.where(interior, dot(foot, foot), edge_sq).amin(-1)
        return (sq.clamp_min(1e-20).sqrt()*.001)

    def encode(self, xyz, distance=None):
        distance = self.depth(xyz) if distance is None else distance
        idx, weight = self.grid(xyz)
        ci, cw = self.coarse(xyz)
        return dict(idx=self.lookup[idx], w=weight, ci=ci.int(), cw=cw, depth=distance)

    @staticmethod
    def _combine(coefficients, idx, weights):
        values = coefficients[idx.long()]
        return torch.bmm(weights[:, None, :], values.flatten(2)).reshape(len(weights), *values.shape[2:])

    def spatial(self, features):
        depth = features["depth"]
        local = self._combine(self.coefficients, features["idx"], features["w"])
        surface = torch.exp(-depth/.00045)[:, None, None]
        modes = torch.lerp(local[:, 0], local[:, 1], surface)
        bubbles = self._combine(self.bubbles, features["ci"], features["cw"])
        return modes, bubbles, torch.tanh(depth/.00045)

    def decode(self, features, t):
        modes, bubbles, gate = self.spatial(features)
        wu, wp = self.temporal(t.reshape(-1))
        curve = self.bubble_weights(t.reshape(-1))
        delta = (curve[..., None]*bubbles).sum(1)
        u = gate[:, None]*((modes[..., :3]*wu[..., None]).sum(1)+delta[:, :3])
        p = (modes[..., 3]*wp).sum(1)+delta[:, 3]
        return torch.cat((u, p[:, None]), dim=1)

    def bubble_weights(self, t):
        """Segment bubble times shifted Legendre modes, all zero at observed times."""
        degree = self.config.get("harmonics", 1)
        curve = self.temporal.curvature(t)
        if degree == 1:
            return curve
        _, _, s = self.temporal.segment(t.double())
        r = (2*s-1).to(t.dtype)
        legendre = [torch.ones_like(r), r]
        for n in range(2, degree):
            legendre.append(((2*n-1)*r*legendre[-1] - (n-1)*legendre[-2])/n)
        weights = curve[:, :, None]*torch.stack(legendre, 1)[:, None]
        if self.config.get("wave_mode"):
            # The inlet acceleration changes discontinuously at prescribed
            # table knots. This mode allows du/dt to track those changes
            # without disturbing the learned endpoints.
            left, right, s = self.temporal.segment(t.double())
            q, _ = self.temporal.signal(t.double())
            qa, _ = self.temporal.signal(self.temporal.anchors)
            chord = (left.double() @ qa)*(1-s)+(right.double() @ qa)*s
            wave = (left[:, :-1]*(q-chord)[:, None]*20).to(t.dtype)
            weights = torch.cat((weights[:, :, :-1], wave[:, :, None]), 2)
        return weights.flatten(1)

    def extend_bubbles(self, degree):
        previous = self.config.get("harmonics", 1)
        if degree < previous or degree < 1:
            raise ValueError("Existing temporal modes must be preserved")
        if degree == previous:
            return
        segments = len(self.config["frames"])-1
        with torch.no_grad():
            weights = self.bubbles.new_zeros(self.coarse.size, segments, degree, 4)
            weights[:, :, :previous].copy_(self.bubbles.reshape(self.coarse.size, segments, previous, 4))
        self.config["harmonics"] = degree
        self.bubbles = nn.Parameter(weights.flatten(1, 2))

    def forward(self, xyzt):
        return self.decode(self.encode(xyzt[:, :3]), xyzt[:, 3])

    def save(self, path):
        path = Path(path)
        tmp = path.with_suffix(path.suffix+".tmp")
        torch.save(dict(kind="neural10_spline", config=self.config, state=self.state_dict()), tmp)
        tmp.replace(path)


def build_model(xyz, values, distance_m, wall_vertices, wall_faces, frames,
                inlet_table, spacing=.0012, coarse_spacing=.0028, fit_steps=18,
                velocity="flow", pressure="lagged"):
    """Fit the spatial neurons to allowed frames, then return a trainable PINN."""
    xyz = np.asarray(xyz, dtype=np.float32)
    vals = np.asarray(values, dtype=np.float32)
    depth = np.asarray(distance_m, dtype=np.float32).reshape(-1)
    frames = [int(f) for f in frames]
    if frames not in ([410, 415, 420], [410, 420]):
        raise ValueError("Unsupported training frame set")
    if vals.shape != (len(xyz), len(frames), 4) or len(depth) != len(xyz):
        raise ValueError("Each spatial point requires a registered observation at every allowed time")
    if not np.isfinite(vals).all() or not np.isfinite(xyz).all() or not np.isfinite(depth).all():
        raise ValueError("Training coordinates, distances and observations must be finite")
    faces = np.asarray(wall_faces)
    if faces.ndim == 1 or faces.shape[1] == 4:
        faces = faces.reshape(-1, 4)
        if not np.all(faces[:, 0] == 3):
            raise ValueError("Expected triangular wall surface")
        faces = faces[:, 1:]
    lower = np.minimum(xyz.min(0), np.min(wall_vertices, axis=0))
    upper = np.maximum(xyz.max(0), np.max(wall_vertices, axis=0))
    def layout(h):
        origin = lower-3*h
        shape = np.ceil((upper-origin)/h).astype(int)+4
        return origin.tolist(), shape.tolist()
    origin, shape = layout(spacing)
    coarse_origin, coarse_shape = layout(coarse_spacing)
    grid = CubicGrid(origin, shape, spacing)
    lookup, coef = _fit_grid(grid, xyz, vals, depth, fit_steps)
    cfg = dict(frames=frames, spacing=spacing, coarse_spacing=coarse_spacing, fit_steps=fit_steps,
               origin=origin, shape=shape, coarse_origin=coarse_origin, coarse_shape=coarse_shape,
               velocity=velocity, pressure=pressure)
    model = LocalFlow(cfg, wall_vertices, faces, inlet_table, lookup, len(coef))
    with torch.no_grad():
        model.coefficients.copy_(_tensor(coef))
    return model


def load_model(checkpoint, device="cpu"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved["kind"] != "neural10_spline":
        raise ValueError("Not a local spline PINN checkpoint")
    st = saved["state"]
    model = LocalFlow(saved["config"], st["wall_vertices"], st["wall_faces"],
                      st["table"], st["lookup"], len(st["coefficients"]))
    model.load_state_dict(st)
    return model.to(device).eval()
