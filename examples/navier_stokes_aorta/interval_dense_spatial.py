"""Local quadratic reconstruction on disjoint native training vertices.

The coefficients are fitted on demand. Their physical-space derivatives at
the query point supply the anchor acceleration for the time integrator.
"""
import hashlib
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
import torch


def fit(directory, frames, base):
    directory = Path(directory)
    if tuple(frames) not in ((410, 415, 420), (410, 420)):
        raise ValueError("Dense spatial fit accepts only the registered anchor sets")
    values = []
    sources = {}
    for frame in frames:
        file = directory / f"native_{frame}.npz"
        with file.open("rb") as stream:
            sources[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        with np.load(file, allow_pickle=False) as a:
            if not np.all(a["frame_id"] == frame):
                raise ValueError(f"Invalid native pair keys in {file}")
            if not values:
                xyz = a["xyz"].astype("f4")
                ids = a["point_id"]
                near = a["is_wall_layer"].astype(bool)
                d = a["distance_m"][near].astype("f4")
                if len(np.unique(ids)) != len(ids) or np.any(d <= 0):
                    raise ValueError("Invalid native training vertices or wall distances")
            elif not np.array_equal(a["point_id"], ids) or not np.array_equal(a["xyz"], xyz):
                raise ValueError("Anchor geometry or row order changed")
            values.append(np.column_stack((a["U"], a["p"])).astype("f4"))
    fields = np.stack(values, axis=1)
    if not np.isfinite(fields).all():
        raise ValueError("Nonfinite anchor fields in dense pack")
    features = np.column_stack((xyz[near] * 1000, 1.7*np.log1p(d/.00005)))
    base["shear_xyz"] = torch.from_numpy(features)
    base["shear"] = torch.from_numpy(fields[near, :, :3] / d[:, None, None])
    return {"xyz": torch.from_numpy(xyz), "values": torch.from_numpy(fields),
            "core": torch.from_numpy(~near), "sources": sources}


class NativeSpatial:
    def __init__(self, payload):
        self.xyz = payload["xyz"].numpy()
        self.values = payload["values"].numpy()
        self.tree = cKDTree(self.xyz)
        self.force_grid = None
        if payload.get("smooth_force"):
            if "force_grid" not in payload:
                params = self.build_force_grid(payload["core"].numpy())
                payload.update(params)
            self.force_grid = payload["force_grid"].numpy()
            self.origin = payload["force_origin"].numpy()
            self.spacing = payload["force_spacing"]

    def pos(self, xyz):
        """Evaluate field, pressure gradient and non-pressure acceleration in SI."""
        fields, pgrad, acceleration = self.local_fit(xyz)
        if self.force_grid is not None:
            coord = ((xyz - self.origin) / self.spacing).T
            # Cubic B-spline reconstruction of both numerator and density
            # preserves constants and keeps second derivatives continuous.
            grids = [map_coordinates(g, coord, order=3, prefilter=False, mode="nearest")
                     for g in self.force_grid]
            force = np.stack(grids[1:], axis=1) / np.maximum(grids[0][:, None], 1e-8)
            force = force.reshape(len(xyz), self.values.shape[1], 6)
            pgrad, acceleration = force[:, :, :3], force[:, :, 3:]
        return fields, pgrad, acceleration

    def build_force_grid(self, core):
        # Limit derivative noise of the voxel-scale anchor interpolant before
        # propagating acceleration for up to 50 ms. Field values keep their
        # original spatial resolution. Fit solely on allowed native vertices.
        rng = np.random.default_rng(42607)
        ids = rng.choice(np.flatnonzero(core), min(64000, int(core.sum())), replace=False)
        sites = self.xyz[ids]
        _, gp, acc = self.local_fit(sites)
        force = np.concatenate((gp, acc), axis=2).reshape(len(sites), -1)
        force = np.clip(force, *np.quantile(force, [.005, .995], axis=0))
        spacing = .0008
        origin = self.xyz.min(0) - 4*spacing
        shape = np.ceil((self.xyz.max(0)-origin)/spacing).astype(int) + 5
        key = np.ravel_multi_index(np.rint((sites-origin)/spacing).astype(int).T, shape)
        density = np.bincount(key, minlength=int(shape.prod())).reshape(shape).astype("f4")
        grids = [gaussian_filter(density, sigma=1.5, mode="constant")]
        for component in force.T:
            mass = np.bincount(key, component, minlength=int(shape.prod())).reshape(shape).astype("f4")
            grids.append(gaussian_filter(mass, sigma=1.5, mode="constant"))
        return dict(force_grid=torch.from_numpy(np.stack(grids)), force_origin=torch.from_numpy(origin),
                    force_spacing=spacing, force_sample_ids=torch.from_numpy(ids))

    def local_fit(self, xyz):
        groups = [[], [], []]
        for i in range(0, len(xyz), 1024):
            query = np.asarray(xyz[i:i+1024], dtype=np.float64)
            distances, ids = self.tree.query(query, k=40)
            radius = np.maximum(distances[:, -1], 1e-7)
            offset = (self.xyz[ids] - query[:, None]) / radius[:, None, None]
            x, y, z = offset.transpose(2, 0, 1)
            design = np.stack((np.ones_like(x), x, y, z, x*x, y*y, z*z, x*y, x*z, y*z), axis=-1)
            r2 = (distances / radius[:, None])**2
            weight = np.exp(-3*r2) / (.04 + r2)
            transpose = (design * weight[:, :, None]).transpose(0, 2, 1)
            gram = transpose @ design
            # Near geometric boundaries the local normal direction may be
            # poorly observed. Regularize curvature more than the linear terms.
            diag = np.arange(10)
            gram[:, diag, diag] += np.array([0.] + [1e-5]*3 + [.001]*6)
            labels = self.values[ids].reshape(len(query), len(ids[0]), -1)
            coeff = np.linalg.solve(gram, transpose @ labels)
            coeff = coeff.reshape(len(query), 10, -1, 4)
            field = coeff[:, 0]
            jac = coeff[:, 1:4] / radius[:, None, None, None]
            lap = (2*coeff[:, 4:7, :, :3].sum(1)) / radius[:, None, None]**2
            conv = np.einsum("nkc,nckv->nkv", field[:, :, :3], jac[:, :, :, :3])
            for group, arr in zip(groups, (field, jac[:, :, :, 3].transpose(0, 2, 1),
                                           -conv + 3.365e-6*lap)):
                group.append(arr.astype("f4"))
        return tuple(np.concatenate(g, axis=0) for g in groups)


def restore(payload):
    return NativeSpatial(payload)
