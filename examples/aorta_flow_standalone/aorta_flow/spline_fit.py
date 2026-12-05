import numpy as np
import torch
from scipy import sparse
from scipy.sparse import csr_matrix

from .geometry import CubicGrid
from .model import AnchorField


def grid_model(xyz, spacing, vertices, faces, table, previous):
    origin = np.minimum(vertices.min(0), xyz.min(0)) - 3 * spacing
    shape = np.ceil((np.maximum(vertices.max(0), xyz.max(0)) - origin) / spacing).astype(int) + 4
    grid = CubicGrid(origin, shape, spacing)
    used = np.zeros(grid.size, bool)
    for start in range(0, len(xyz), 4096):
        idx, _ = grid(torch.from_numpy(xyz[start : start + 4096]))
        used[idx.numpy().ravel()] = True
    lookup = np.zeros(grid.size, "i4")
    lookup[used] = np.arange(1, used.sum() + 1)
    cfg = dict(previous, origin=origin.tolist(), shape=shape.tolist(), spacing=spacing)
    return AnchorField(cfg, vertices, faces, table, lookup, int(used.sum()) + 1)


def design(model, xyz):
    n, size = len(xyz), len(model.coefficients)
    ii, ww = np.empty((n, 64), "i4"), np.empty((n, 64), "f4")
    for start in range(0, n, 4096):
        sl = slice(start, min(start + 4096, n))
        idx, w = model.grid(torch.from_numpy(xyz[sl]))
        ii[sl], ww[sl] = model.lookup[idx].numpy(), w.numpy()
    return sparse.csr_matrix(
        (ww.ravel(), ii.ravel(), np.arange(0, 64 * n + 1, 64, dtype="i4")), shape=(n, size)
    )


def spline_nodes(model):
    lookup = model.lookup.numpy()
    active = np.flatnonzero(lookup)
    order = np.argsort(lookup[active])
    nodes = np.stack(np.unravel_index(active[order], model.grid.shape), axis=1)
    grid_xyz = model.grid.origin.numpy() + nodes * model.grid.spacing
    return nodes, grid_xyz


def curvature_penalty(model, nodes):
    lookup = model.lookup.numpy().reshape(model.grid.shape)
    size = len(model.coefficients)
    reg = sparse.csr_matrix((size, size), dtype="f4")
    for axis in range(3):
        step = np.eye(3, dtype=int)[axis]
        valid = (nodes[:, axis] > 0) & (nodes[:, axis] < model.grid.shape[axis] - 1)
        loc = nodes[valid]
        triplets = np.stack([lookup[tuple(q.T)] for q in (loc - step, loc, loc + step)], axis=1)
        triplets = triplets[(triplets > 0).all(1)]
        count = len(triplets)
        d2 = sparse.csr_matrix(
            (
                np.tile(np.array([1, -2, 1], "f4"), count),
                triplets.ravel(),
                np.arange(0, 3 * count + 1, 3, dtype="i4"),
            ),
            shape=(count, size),
        )
        reg += d2.T @ d2
    return reg.tocsr()


class Equations:
    def __init__(self, m, reg, depth, n_frames, u_penalty, p_penalty, ridge, wall_u_power, wall_p):
        self.m, self.mt, self.reg = m, m.T.tocsr(), reg
        self.nu = 3 * n_frames
        g, s = np.tanh(depth / 0.00045), np.exp(-depth / 0.00045)
        self.observation_scale = np.maximum(g, 0.022) ** (-wall_u_power)
        self.weights = [g * (1 - s) * self.observation_scale, g * s * self.observation_scale]
        self.pressure_weights = [1 - s, s] if wall_p else [np.ones_like(g), np.zeros_like(g)]
        self.wall_p = wall_p
        self.smooth = np.r_[np.full(self.nu, u_penalty), np.full(n_frames, p_penalty)].astype("f4")
        self.ridge = ridge
        squared = m.power(2).T
        prior_diag = reg.diagonal()[:, None] * self.smooth + ridge
        self.diag = []
        for bank, w in enumerate(self.weights):
            d = np.broadcast_to((squared @ (w * w))[:, None], (m.shape[1], 4 * n_frames)).copy()
            d[:, self.nu :] = (squared @ self.pressure_weights[bank] ** 2)[:, None]
            self.diag.append(d + prior_diag)
        self.diag = np.stack(self.diag)

    def predict(self, c):
        y = self.m @ c[0]
        y[:, : self.nu] *= self.weights[0][:, None]
        if self.wall_p:
            other = self.m @ c[1]
            y[:, self.nu :] *= self.pressure_weights[0][:, None]
            y[:, self.nu :] += other[:, self.nu :] * self.pressure_weights[1][:, None]
            y[:, : self.nu] += other[:, : self.nu] * self.weights[1][:, None]
        else:
            y[:, : self.nu] += (self.m @ np.ascontiguousarray(c[1, :, : self.nu])) * self.weights[1][
                :, None
            ]
        return y

    def adjoint(self, y):
        data = y.copy()
        data[:, : self.nu] *= self.weights[0][:, None]
        data[:, self.nu :] *= self.pressure_weights[0][:, None]
        left = self.mt @ data
        if self.wall_p:
            data[:, : self.nu] = y[:, : self.nu] * self.weights[1][:, None]
            data[:, self.nu :] = y[:, self.nu :] * self.pressure_weights[1][:, None]
            right = self.mt @ data
        else:
            right = np.zeros_like(left)
            right[:, : self.nu] = self.mt @ (y[:, : self.nu] * self.weights[1][:, None])
        return np.stack([left, right])

    def normal(self, c):
        z = self.adjoint(self.predict(c))
        for i in (0, 1):
            z[i] += (self.reg @ c[i]) * self.smooth + self.ridge * c[i]
        return z


class Divergence:
    """Apply the normal operator of a spatial continuity penalty in physical coordinates."""

    def __init__(self, model, xyz, strength):
        self.nodes = len(model.coefficients)
        self.frames = len(model.config["frames"])
        n = len(xyz)
        width = 2 * 3 * 64
        indices = np.empty((n, width), dtype="i4")
        values = np.empty((n, width), dtype="f4")
        self.strength = strength
        for row in range(0, n, 1024):
            points = torch.from_numpy(xyz[row : row + 1024]).requires_grad_(True)
            depth = model.depth(points)
            (normal,) = torch.autograd.grad(depth.sum(), points)
            with torch.no_grad():
                idx, basis = model.grid(points)
                frac = ((points - model.grid.origin) / model.grid.spacing).frac()
                kernel = (
                    torch.stack(
                        (
                            (1 - frac) ** 3,
                            4 - 6 * frac**2 + 3 * frac**3,
                            1 + 3 * frac + 3 * frac**2 - 3 * frac**3,
                            frac**3,
                        ),
                        dim=-1,
                    )
                    / 6
                )
                derivative = torch.stack(
                    (
                        -((1 - frac) ** 2) / 2,
                        -2 * frac + 1.5 * frac**2,
                        0.5 + frac - 1.5 * frac**2,
                        frac**2 / 2,
                    ),
                    dim=-1,
                )
                gate = (depth / 0.00045).tanh()
                surface = (-depth / 0.00045).exp()
                gates = (gate * (1 - surface), gate * surface)
                gate_slopes = (
                    (1 - gate.square()) * (1 - surface) + gate * surface,
                    (1 - gate.square()) * surface - gate * surface,
                )
                ids = model.lookup[idx].numpy()
                for axis in range(3):
                    bx, by, bz = [derivative[:, axis] if k == axis else kernel[:, k] for k in range(3)]
                    db = (bx[:, :, None, None] * by[:, None, :, None] * bz[:, None, None, :]).flatten(1)
                    for bank in (0, 1):
                        offset = 3 * bank + axis
                        sl = slice(64 * offset, 64 * (offset + 1))
                        indices[row : row + len(points), sl] = ids + offset * self.nodes
                        dgate = (model.grid.spacing / 0.00045) * gate_slopes[bank] * normal[:, axis]
                        values[row : row + len(points), sl] = (
                            gates[bank][:, None] * db + dgate[:, None] * basis
                        ).numpy()
        self.matrix = csr_matrix(
            (values.ravel(), indices.ravel(), np.arange(0, n * width + 1, width, dtype="i4")),
            shape=(n, 6 * self.nodes),
        )
        self.transpose = self.matrix.T.tocsr()
        diagonal = np.zeros(6 * self.nodes, dtype="f8")
        for row in range(0, n, 4096):
            sl = slice(row, row + 4096)
            diagonal += np.bincount(indices[sl].ravel(), values[sl].ravel() ** 2, minlength=len(diagonal))
        self.diag = strength * diagonal.astype("f4").reshape(2, 3, self.nodes).transpose(0, 2, 1)

    def add_normal(self, out, c):
        shape = (2, self.nodes, self.frames, 3)
        packed = np.ascontiguousarray(
            c[:, :, : 3 * self.frames].reshape(shape).transpose(0, 3, 1, 2)
        ).reshape(-1, self.frames)
        d = self.matrix @ packed
        dc = (self.transpose @ d).reshape(2, 3, self.nodes, self.frames).transpose(0, 2, 3, 1)
        out[:, :, : 3 * self.frames] += self.strength * dc.reshape(2, self.nodes, -1)

    def add_diag(self, diag):
        diag[:, :, : 3 * self.frames].reshape(2, self.nodes, self.frames, 3)[:] += self.diag[:, :, None, :]
