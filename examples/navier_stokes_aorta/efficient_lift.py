"""Fit a radial basis network to linearized Navier–Stokes, preserving three anchor fields.

The fixed radial hidden layer uses compact Wendland functions. Its vector output weights
are fitted from momentum, divergence, and the prescribed inlet. The temporal correction
vanishes at the three observation times and the spatial correction vanishes at the wall.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import torch

from . import efficient_reduced as base


OUTPUT = base.OUTPUT.parent / "efficient_lift"


class RadialFeatures:
    """Compact normalized radial neurons; width adapts to local centre density."""
    def __init__(self, centres, widths, wall):
        self.centres, self.widths, self.wall = centres, widths, wall

    def __call__(self, xyz):
        blocks = []
        for start in range(0, len(xyz), 1500):
            x = xyz[start:start+1500]
            r = cdist(x, self.centres) / self.widths
            response = np.maximum(1-r, 0.)**4 * (4*r+1)
            total = response.sum(axis=1, keepdims=True)
            # At points outside all supports the fluid correction is zero.
            response /= np.maximum(total, 1e-12)
            response *= base.wall_factor(self.wall.depths(x))[:, None]
            blocks.append(sparse.csr_matrix(response))
        return sparse.vstack(blocks, format="csr")


def shapes(t, half, table):
    lo, hi = base.ANCHORS[half:half+2]
    dt = hi-lo
    s = (t-lo)/dt
    speed = lambda x: np.interp(x, table[:, 0], table[:, 1])
    q0, q1 = speed(lo), speed(hi)
    inside = (base.TIMES >= lo-1e-8) & (base.TIMES <= hi+1e-8)
    grid = base.TIMES[inside]
    q_dev = speed(grid) - q0 - (grid-lo)*(q1-q0)/dt
    norm = max(np.max(np.abs(q_dev)), 1e-8)
    shape = np.stack(((speed(t)-q0-s*(q1-q0))/norm, 4*s*(1-s)), axis=-1)
    rate = base.pressure_weights(t, table)[:, 2]
    derivative = np.stack(((rate-(q1-q0)/dt)/norm, 4*(1-2*s)/dt), axis=-1)
    return shape, derivative


class Lift(torch.nn.Module):
    def __init__(self, anchors, features, weights):
        super().__init__()
        self.anchors = anchors
        # The parent reduced model is frozen; only its spatial anchor fields are used.
        self.anchors.trajectory = base.linear_trajectory()
        self.features, self.weights = features, weights
        self.cache = OrderedDict()

    def forward(self, xyzt):
        velocity_pressure = self.anchors(xyzt)
        if not len(xyzt):
            return velocity_pressure
        xyz = np.ascontiguousarray(xyzt[:, :3].detach().cpu().numpy())
        times = xyzt[:, 3].detach().cpu().numpy().astype(float)
        times = np.where(np.abs(times-np.round(times, 2)) < 8e-7, np.round(times, 2), times)
        key = (xyz.dtype.str, len(xyz), hashlib.blake2b(xyz, digest_size=16).digest())
        if key not in self.cache:
            response = self.features(xyz)
            matrix = self.weights.transpose(3, 0, 1, 2).reshape(len(self.features.centres), -1)
            self.cache[key] = (response @ matrix).reshape(len(xyz), 2, 2, 3)
            if len(self.cache) > 128:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        modes = self.cache[key]
        correction = np.zeros((len(xyz), 3))
        for half, keep in enumerate((times <= base.ANCHORS[1], times > base.ANCHORS[1])):
            if keep.any():
                shape, _ = shapes(times[keep], half, self.anchors.table)
                correction[keep] = np.einsum("nb,nbc->nc", shape, modes[keep, half])
        velocity_pressure[:, :3] += torch.as_tensor(correction, dtype=xyzt.dtype, device=xyzt.device)
        return velocity_pressure


def load_model(checkpoint, device="cpu"):
    path = Path(checkpoint)
    with np.load(path, allow_pickle=False) as payload:
        anchor_file = path.parent / str(payload["anchor_path"]).replace("\\", "/")
        if hashlib.sha256(anchor_file.read_bytes()).hexdigest() != str(payload["anchor_hash"]):
            raise ValueError("The anchor checkpoint does not match the fitted lift")
        anchors = base.load_model(anchor_file, device)
        features = RadialFeatures(payload["centres"], payload["widths"], anchors.wall)
        return Lift(anchors, features, payload["weights"]).to(device).eval()


def derivatives(model, features, xyz):
    h = 0.00004
    vel, _ = model.spatial(xyz)
    hidden = features(xyz)
    jac = np.empty((len(xyz), 3, 3, 3))
    pgrad = np.empty((len(xyz), 3, 3))
    lap = np.zeros_like(vel)
    fgrad, flap = [], sparse.csr_matrix(hidden.shape)
    for i, step in enumerate(np.eye(3)*h):
        up, pp = model.spatial(xyz+step)
        down, pm = model.spatial(xyz-step)
        jac[:, :, :, i] = (up-down)/(2*h)
        pgrad[:, :, i] = (pp-pm)/(2*h)
        lap += (up+down-2*vel)/h**2
        upper, lower = features(xyz+step), features(xyz-step)
        fgrad.append((upper-lower)/(2*h))
        flap += (upper+lower-2*hidden)/h**2
    return vel, jac, pgrad, lap, hidden, fgrad, flap


def fit_half(half, model, data, inlet, dt_half):
    vel, jac, pgrad, lap, phi, dphi, lphi = data
    u_in, phi_in, true_in = inlet
    n, width = phi.shape
    lo, hi = base.ANCHORS[half:half+2]
    mid = np.linspace(lo+0.005, hi-0.005, 5)
    basis, deriv = shapes(mid, half, model.table)
    pweights = base.pressure_weights(mid, model.table) @ model.pressure_inverse
    # Units of acceleration. Balance high-shear sites against the lumen bulk.
    speed_change = np.linalg.norm(vel[:, half+1]-vel[:, half], axis=1)
    acceleration_scale = 6 + speed_change/dt_half
    pde_weight = 1 / (np.sqrt(3*n*len(mid))*acceleration_scale)
    dweights = (0.08 / np.sqrt(n*len(mid))) / acceleration_scale
    size = 6*width
    gram = sparse.csc_matrix((size, size))
    rhs = np.zeros(size)
    initial_energy = 0.

    def add(matrix, target):
        nonlocal gram, rhs, initial_energy
        matrix = matrix.tocsr()
        gram = gram + matrix.T @ matrix
        rhs += matrix.T @ target
        initial_energy += float(target @ target)

    def mul(matrix, rows):
        return matrix.multiply(np.asarray(rows)[:, None])

    for j, t in enumerate(mid):
        s = (t-lo)/dt_half
        v = (1-s)*vel[:, half] + s*vel[:, half+1]
        grad = (1-s)*jac[:, half] + s*jac[:, half+1]
        laplacian = (1-s)*lap[:, half] + s*lap[:, half+1]
        momentum = ((vel[:, half+1]-vel[:, half])/dt_half + np.einsum("nk,nck->nc", v, grad)
                    + np.einsum("a,nac->nc", pweights[j], pgrad) - base.NU*laplacian)
        material = sum(mul(dphi[d], v[:, d]) for d in range(3)) - base.NU*lphi
        for component in range(3):
            blocks = []
            boundary = []
            penalty = []
            for k, b in enumerate(basis[j]):
                direct = deriv[j, k]*phi + b*material
                for d in range(3):
                    a = b*mul(phi, grad[:, component, d])
                    if component == d:
                        a = a + direct
                    blocks.append(mul(a, pde_weight))
                    boundary.append(b*phi_in if component == d else sparse.csr_matrix(phi_in.shape))
                    penalty.append(b*phi if component == d else sparse.csr_matrix(phi.shape))
            add(sparse.hstack(blocks), -pde_weight*momentum[:, component])
            inlet_error = true_in(t)[:, component] - (1-s)*u_in[:, half, component]-s*u_in[:, half+1, component]
            inlet_weight = 4/np.sqrt(len(u_in)*len(mid)*3)
            add(sparse.hstack(boundary)*inlet_weight, inlet_error*inlet_weight)
            # A finite acceleration prior regularizes corrections in poorly resolved regions.
            add(mul(sparse.hstack(penalty), 25*pde_weight), np.zeros(n))
        div = np.trace(grad, axis1=1, axis2=2)
        add(mul(sparse.hstack([b*g for b in basis[j] for g in dphi]), dweights), -div*dweights)

    gram = (gram + sparse.eye(size, format="csc") * 0.0003).tocsc()
    weights = spsolve(gram, rhs)
    final_energy = initial_energy + float(weights @ (gram @ weights) - 2*weights @ rhs)
    return weights.reshape(2, 3, width), dict(initial_energy=initial_energy, final_energy=final_energy,
                                               relative_stationarity=float(np.linalg.norm(gram@weights-rhs)
                                                                           / max(np.linalg.norm(rhs), 1e-14)))


def train(anchor_path, split_path, data_dir, output):
    import os
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    if (output/"model.npz").exists():
        raise FileExistsError(f"Choose a fresh training output directory: {output}")
    rng = np.random.default_rng(base.SEED+1)
    model = base.load_model(anchor_path)
    with np.load(split_path) as split:
        points = split["physics_xyz"]
        nbulk = len(split["global_ids"])
        bulk = rng.choice(nbulk, 2100, replace=False)
        layer = nbulk+rng.choice(len(points)-nbulk, 800, replace=False)
        used = np.concatenate((bulk, layer))
    xyz = points[used]
    centres = np.vstack((points[rng.choice(bulk, 175, replace=False)],
                         points[rng.choice(layer, 45, replace=False)]))
    widths = cKDTree(centres).query(centres, k=16)[0][:, -1]*1.25
    features = RadialFeatures(centres, widths, model.wall)
    print("Differentiating anchor fields and radial units at collocation sites", flush=True)
    collocation = derivatives(model, features, xyz)
    profile = base.ContinuousInletProfile(data_dir/"inlet/cont_param/transportProperties")
    bc = base.geometry(data_dir/"inlet/inlet_sobol.vtp").points
    inlet_ids = rng.choice(len(bc), 600, replace=False)
    bc = bc[inlet_ids]
    inlet = (model.spatial(bc)[0], features(bc), lambda t: profile.velocity_np(bc[:, 0], bc[:, 1], t))
    stats, weights = [], []
    for half in range(2):
        print(f"Solving vector output weights for half {half+1}", flush=True)
        local, score = fit_half(half, model, collocation, inlet, 0.05)
        weights.append(local)
        stats.append(score)
    checkpoint = output / "model.npz"
    np.savez_compressed(checkpoint, centres=centres, widths=widths, weights=np.stack(weights),
                        anchor_path=Path(os.path.relpath(anchor_path, output)).as_posix(),
                        anchor_hash=hashlib.sha256(anchor_path.read_bytes()).hexdigest())
    np.savez_compressed(output/"collocation.npz", used_parent_rows=used, physics_xyz=xyz,
                        inlet_ids=inlet_ids, times=(base.TIMES[1:]+base.TIMES[:-1])/2)
    # Check that the training-time and restored evaluators give the anchor fields.
    loaded = load_model(checkpoint)
    anchor_error = []
    for t in base.ANCHORS:
        x = torch.as_tensor(np.column_stack((xyz[:64], np.full(64, t))), dtype=torch.float64)
        anchor_error.append(float((loaded(x)-loaded.anchors(x)).abs().max()))
    if max(anchor_error) > 1e-8:
        raise ValueError("Lift changed a known anchor field")
    info = dict(incremental_cpu_seconds=perf_counter()-start, n_neurons=len(centres), n_spatial=len(xyz),
                learned_output_weights=int(np.size(weights)), residuals=stats, anchor_max_difference=anchor_error,
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (output/"fit.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, default=base.OUTPUT/"model.npz")
    parser.add_argument("--split", type=Path, default=base.OUTPUT/"split.npz")
    parser.add_argument("--data", type=Path, default=base.DATA)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    options = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        train(options.anchor, options.split, options.data, options.output)
