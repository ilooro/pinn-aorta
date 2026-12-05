import numpy as np
import torch
from scipy.spatial import cKDTree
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
        self.register_buffer(
            "jumps",
            torch.cartesian_prod(*([torch.arange(4)] * 3))
            @ torch.tensor([self.shape[1] * self.shape[2], self.shape[2], 1]),
        )

    def forward(self, xyz):
        pos = (xyz - self.origin) / self.spacing
        base = pos.floor().long()
        frac = pos - base
        cell = torch.stack([(base[:, i] - 1).clamp(0, n - 4) for i, n in enumerate(self.shape)], 1)
        flat = (cell[:, 0] * self.shape[1] + cell[:, 1]) * self.shape[2] + cell[:, 2]
        weights = (
            torch.stack(
                (
                    (1 - frac) ** 3,
                    4 - 6 * frac**2 + 3 * frac**3,
                    1 + 3 * frac + 3 * frac**2 - 3 * frac**3,
                    frac**3,
                ),
                -1,
            )
            / 6
        )
        weight = (
            weights[:, 0, :, None, None] * weights[:, 1, None, :, None] * weights[:, 2, None, None, :]
        ).flatten(1)
        return flat[:, None] + self.jumps, weight


class OutletGate(nn.Module):
    """Smooth pressure gate from distances to the triangulated outlets."""

    def __init__(self, config):
        super().__init__()
        self.width = float(config["width_m"])
        self.register_buffer("vertices", torch.as_tensor(config["vertices"], dtype=torch.float32))
        self.register_buffer("faces", torch.as_tensor(config["triangles"], dtype=torch.long))
        self._tree = None
        self._radius = None

    def _index(self):
        if self._tree is None:
            triangles = self.vertices.detach().cpu().double().numpy()[self.faces.cpu().numpy()]
            centers = triangles.mean(axis=1)
            radius = np.linalg.norm(triangles - centers[:, None], axis=2).max()
            self._tree = cKDTree(centers)
            self._radius = self.width + float(radius) + 1e-8
        return self._tree, self._radius

    @staticmethod
    def _dist_sq(corners):
        a, b, c = corners.unbind(2)
        ab, ac = b - a, c - a

        def dot(u, v):
            return (u * v).sum(-1)

        aa, bb, cc = dot(ab, ab), dot(ab, ac), dot(ac, ac)
        d, e = -dot(a, ab), -dot(a, ac)
        det = (aa * cc - bb.square()).clamp_min(1e-28)
        v, w = (cc * d - bb * e) / det, (aa * e - bb * d) / det
        projection = a + v[..., None] * ab + w[..., None] * ac
        inside = (v >= 0) & (w >= 0) & (v + w <= 1)
        edges = []
        for p, q in ((a, b), (a, c), (b, c)):
            delta = q - p
            s = (-dot(p, delta) / dot(delta, delta).clamp_min(1e-28)).clamp(0, 1)
            foot = p + s[..., None] * delta
            edges.append(dot(foot, foot))
        return torch.where(inside, dot(projection, projection), torch.stack(edges, -1).amin(-1))

    def forward(self, xyz):
        tree, radius = self._index()
        nearby = tree.query_ball_point(xyz.detach().cpu().double().numpy(), radius)
        rows = [i for i, candidates in enumerate(nearby) if len(candidates)]
        gate = torch.ones_like(xyz[:, 0])
        for start in range(0, len(rows), 128):
            selection = rows[start : start + 128]
            neighbours = [nearby[j] for j in selection]
            ids = np.empty((len(selection), max(map(len, neighbours))), dtype=np.int64)
            for j, faces in enumerate(neighbours):
                ids[j].fill(faces[0])
                ids[j, : len(faces)] = faces
            r = torch.as_tensor(selection, device=xyz.device)
            face_ids = torch.as_tensor(ids, device=xyz.device)
            q = xyz[r, None, None, :].double()
            delta = (self.vertices[self.faces[face_ids]].double() - q) * 1000
            d = self._dist_sq(delta).amin(1).clamp_min(1e-24).sqrt() * 0.001
            s = ((d - 1e-9) / (self.width - 1e-9)).clamp(0, 1)
            gate[r] = (s.pow(3) * (10 + s * (6 * s - 15))).to(xyz.dtype)
        return gate
