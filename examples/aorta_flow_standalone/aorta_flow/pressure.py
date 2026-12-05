import argparse

import numpy as np
import torch
from scipy import sparse
from scipy.spatial import cKDTree

from .geometry import CubicGrid


def subdivision_masks(nodes, factor=4):
    mask = np.array([1.0, 4.0, 6.0, 4.0, 1.0]) / 8
    dilated = np.zeros(9)
    dilated[::2] = mask
    kernel = np.r_[0.0, np.convolve(mask, dilated) if factor == 4 else mask, 0.0]
    fine = nodes + 2 * factor
    parent = fine[:, :, None] // factor + np.arange(-1, 3)
    weights = kernel[np.clip(fine[:, :, None] - factor * parent + len(kernel) // 2, 0, len(kernel) - 1)]
    return parent, weights


def coarse_layout(model, nodes, factor=4):
    h = factor * model.grid.spacing
    grid = CubicGrid(
        model.grid.origin.numpy() - 2 * h, (np.array(model.grid.shape) + factor - 1) // factor + 6, h
    )
    parent, weights = subdivision_masks(nodes, factor)
    active = np.zeros(grid.shape, bool)
    for i, j, k in np.ndindex(4, 4, 4):
        use = (weights[:, 0, i] * weights[:, 1, j] * weights[:, 2, k]) != 0
        active[parent[use, 0, i], parent[use, 1, j], parent[use, 2, k]] = True
    ix = np.column_stack(active.nonzero())
    lookup = np.full(grid.shape, -1, np.int32)
    lookup[active] = np.arange(len(ix), dtype=np.int32)
    return grid, lookup, ix


def curvature(lookup):
    """Sum of Hessian components at supported cardinal-grid knots."""
    size = int(lookup.max()) + 1
    gram = sparse.csr_matrix((size, size), dtype=np.float64)
    axes = np.eye(3, dtype=int)
    for a in range(3):
        for b in range(a, 3):
            step = axes[a] + axes[b]
            shape = np.array(lookup.shape) - step

            def collect(offset, shape=shape):
                return lookup[tuple(slice(start, start + n) for start, n in zip(offset, shape))]

            ids = np.stack(
                (collect(np.zeros(3, int)), collect(axes[a]), collect(axes[b]), collect(step)), -1
            )
            ids = ids[np.all(ids >= 0, axis=-1)]
            if not len(ids):
                continue
            diffs = sparse.csr_matrix(
                (np.tile([1.0, -1.0, -1.0, 1.0], len(ids)), ids.ravel(), np.arange(0, len(ids) * 4 + 1, 4)),
                shape=(len(ids), size),
            )
            gram += (1 if a == b else 2) * (diffs.T @ diffs)
    return gram


def pressure_prior(xyz, pressure, sites, spacing):
    """Weak affine continuation at exterior knots from their nearest samples."""
    tree = cKDTree(xyz)
    values = []
    for row in range(0, len(sites), 384):
        q = sites[row : row + 384]
        dist, ix = tree.query(q, k=144, workers=2)
        radius = np.maximum(0.35 * spacing, dist[:, -1:])
        delta = (xyz[ix] - q[:, None, :]) / radius[:, :, None]
        design = np.concatenate((np.ones((*delta.shape[:2], 1)), delta), axis=2)
        w = np.exp(-2 * (dist / radius) ** 2)
        adj = (design * w[:, :, None]).transpose(0, 2, 1)
        gram = adj @ design
        gram[:, range(4), range(4)] += gram[:, :1, 0] * np.array([1.0e-7, 0.035, 0.035, 0.035])
        values.append(np.linalg.solve(gram, adj @ pressure[ix])[:, 0])
    return np.vstack(values)


def normal_system(grid, lookup, xyz, pressure):
    size = int(lookup.max()) + 1
    gram = sparse.csr_matrix((size, size), dtype=np.float64)
    rhs = np.zeros((size, pressure.shape[1]), dtype=np.float64)
    for start in range(0, len(xyz), 32768):
        x = xyz[start : start + 32768]
        idx, w = grid(torch.from_numpy(x))
        idx = lookup.ravel()[idx.numpy()]
        if (idx < 0).any():
            raise ValueError("A noisy measurement has outside-support coarse knots")
        design = sparse.csr_matrix(
            (w.numpy().astype(np.float64).ravel(), idx.ravel(), 64 * np.arange(len(x) + 1, dtype=np.int32)),
            shape=(len(x), size),
        )
        gram += design.T @ design
        rhs += design.T @ pressure[start : start + len(x)]
    return gram, rhs


def solve(gram, rhs, reg, prior_values, args, fraction):
    ridge = args.ridge * fraction
    lhs = (gram + (args.penalty * fraction) * reg + sparse.eye(gram.shape[0], format="csr") * ridge).tocsr()
    rhs = rhs + ridge * prior_values
    c = prior_values.copy()
    residual = rhs - lhs @ c
    inv = 1 / lhs.diagonal()[:, None]
    z = residual * inv
    direction = z.copy()
    old = (z * residual).sum(0)
    for step in range(1, args.iterations + 1):
        image = lhs @ direction
        alpha = old / np.maximum((direction * image).sum(0), 1.0e-60)
        c += direction * alpha
        residual -= image * alpha
        if np.max(np.linalg.norm(residual, axis=0) / np.linalg.norm(rhs, axis=0)) < 3.0e-7:
            break
        z = residual * inv
        new = (residual * z).sum(0)
        direction = z + direction * (new / np.maximum(old, 1.0e-60))
        old = new
    return c, {
        "steps": step,
        "relative_residual": (np.linalg.norm(residual, axis=0) / np.linalg.norm(rhs, axis=0)).tolist(),
    }


def dense_table(lookup, c):
    full = np.zeros((*lookup.shape, c.shape[1]), dtype=np.float32)
    full[lookup >= 0] = c[lookup[lookup >= 0]]
    return full


def refine(dense, nodes, factor=4):
    parent, weights = subdivision_masks(nodes, factor)
    fine = np.zeros((len(nodes), dense.shape[-1]))
    for i, j, k in np.ndindex(4, 4, 4):
        w = weights[:, 0, i] * weights[:, 1, j] * weights[:, 2, k]
        fine += w[:, None] * dense[parent[:, 0, i], parent[:, 1, j], parent[:, 2, k]]
    return fine.astype(np.float32)


def coarse_pressure(model, xyz, values, nodes, factor=4, paired_order=False):
    grid, lookup, ix = coarse_layout(model, nodes, factor)
    coordinates = grid.origin.numpy() + grid.spacing * ix
    if paired_order:
        order = np.random.default_rng(20261127).permutation(len(xyz))
        first, second = np.array_split(order, 2)
        gram, rhs = normal_system(grid, lookup, xyz[first], values[first])
        other_gram, other_rhs = normal_system(grid, lookup, xyz[second], values[second])
        gram, rhs = gram + other_gram, rhs + other_rhs
    else:
        gram, rhs = normal_system(grid, lookup, xyz, values)
    prior = pressure_prior(xyz, values, coordinates, grid.spacing)
    config = argparse.Namespace(ridge=0.25, penalty=8.0, iterations=260)
    coeff, history = solve(gram, rhs, curvature(lookup), prior, config, 1.0)
    return refine(dense_table(lookup, coeff), nodes, factor), history
