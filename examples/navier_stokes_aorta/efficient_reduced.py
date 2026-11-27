"""CPU reduced-order, momentum-constrained reconstruction from three CFD snapshots.

Run from the multipinn checkout with python -m examples.navier_stokes_aorta.efficient_reduced.
load_model(checkpoint, device) accepts physical torch xyzt and returns physical U,p.
The spatial partition is evaluated with SciPy/VTK. Use finite differences for diagnostics.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyvista as pv
import torch
import vtk
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from .dataset_indices import load_index_splits, load_pde_points, points_hash, time_key
from .inlet_profile import ContinuousInletProfile
from .wall_velocity_data import LABEL_FILE, LABEL_SHA256, verify_file


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/Aorta_ryzhov_01_refined"
OUTPUT = ROOT / "multipinn/artifacts/efficient_reduced"
ANCHORS = np.array([4.10, 4.15, 4.20])
TIMES = np.arange(410, 421) / 100
NU = 0.0035 / 1040
SEED = 20261118


def geometry(path):
    reader = pv.get_reader(path)
    for method in ("disable_all_point_arrays", "disable_all_cell_arrays"):
        if hasattr(reader, method):
            getattr(reader, method)()
    return reader.read()


class Wall:
    def __init__(self, points, faces):
        mesh = pv.PolyData(points, faces)
        self.distance = vtk.vtkImplicitPolyDataDistance()
        self.distance.SetInput(mesh)
        self.tree = cKDTree(points)

    def depths(self, xyz):
        rough = self.tree.query(xyz)[0]
        close = rough < 0.004
        if close.any():
            coords = numpy_to_vtk(np.ascontiguousarray(xyz[close], dtype=np.float64))
            values = vtk.vtkDoubleArray()
            self.distance.FunctionValue(coords, values)
            rough[close] = np.abs(vtk_to_numpy(values))
        return rough


def wall_factor(depth):
    return -np.expm1(-depth / 0.00040)


def polynomial(offset):
    x, y, z = np.moveaxis(offset, -1, 0)
    return np.stack((x, y, z, x*x, y*y, z*z, x*y, x*z, y*z), axis=-1)


class Spatial:
    """Each centre fits its local spatial derivatives by regularized least squares."""
    def __init__(self, xyz, values, radius, coefficients):
        self.xyz, self.values = xyz, values
        self.radius, self.coefficients = radius, coefficients
        self.tree = cKDTree(xyz)

    @classmethod
    def fit(cls, xyz, values):
        xyz = np.asarray(xyz, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32)
        tree = cKDTree(xyz)
        radii = np.empty(len(xyz), np.float32)
        coefficients = np.empty((len(xyz), 9, values.shape[1]), np.float32)
        regularizer = np.diag([0.002] * 3 + [0.025] * 6)
        for start in range(0, len(xyz), 750):
            section = slice(start, start + 750)
            r, ids = tree.query(xyz[section], k=40, workers=2)
            radii[section] = np.maximum(r[:, -1], 1e-6)
            size = radii[section, None, None]
            a = polynomial((xyz[ids] - xyz[section, None]) / size)
            weight = np.exp(-3 * (r / size[:, :, 0])**2)[:, :, None]
            atw = (a * weight).transpose(0, 2, 1)
            delta = values[ids] - values[section, None]
            coefficients[section] = np.linalg.solve(atw @ a + regularizer, atw @ delta)
        return cls(xyz, values, radii, coefficients)

    def eval(self, xyz):
        result = []
        for start in range(0, len(xyz), 1600):
            query = xyz[start:start+1600]
            r, ids = self.tree.query(query, k=10, workers=1)
            offset = (query[:, None] - self.xyz[ids]) / self.radius[ids, None]
            # Extend local fits only within their own fitted radius.
            expansion = polynomial(offset / np.maximum(1., np.linalg.norm(offset, axis=2, keepdims=True)))
            local = self.values[ids] + np.einsum("bki,bkio->bko", expansion, self.coefficients[ids])
            weights = np.exp(-2 * (r / np.maximum(r[:, -1:], 1e-10))**2) / np.maximum(r, 1e-10)**2
            weights /= weights.sum(axis=1, keepdims=True)
            result.append(np.einsum("bk,bko->bo", weights, local))
        return np.vstack(result)

    def dump(self, prefix):
        return {prefix + key: getattr(self, key) for key in ("xyz", "values", "radius", "coefficients")}

    @classmethod
    def restore(cls, payload, prefix):
        return cls(*(payload[prefix + key] for key in ("xyz", "values", "radius", "coefficients")))


def pressure_weights(t, table):
    # At a CFD output knot use the slope of the interval just completed.
    knots, q = table.T
    t = np.where(np.abs(t - np.round(t, 2)) < 8e-7, np.round(t, 2), t)
    left = np.clip(np.searchsorted(knots, t, side="left") - 1, 0, len(q) - 2)
    rate = (q[left+1] - q[left]) / (knots[left+1] - knots[left])
    speed = q[left] + (t - knots[left]) * rate
    return np.stack((np.ones_like(speed), speed * np.abs(speed), rate), axis=-1)


class Reduced(torch.nn.Module):
    def __init__(self, velocity, pressure, wall, table, trajectory):
        super().__init__()
        self.velocity, self.pressure, self.wall = velocity, pressure, wall
        self.table, self.trajectory = table, trajectory
        self.pressure_inverse = np.linalg.inv(pressure_weights(ANCHORS, table))
        self.cache = OrderedDict()

    def spatial(self, xyz):
        depth = self.wall.depths(xyz)
        vel = self.velocity.eval(xyz).reshape(-1, 3, 3) * wall_factor(depth)[:, None, None]
        return vel, self.pressure.eval(xyz)

    def forward(self, xyzt):
        original = xyzt.detach().cpu().numpy()
        if original.ndim != 2 or original.shape[1] != 4 or not np.isfinite(original).all():
            raise ValueError("Expected finite physical coordinates with shape (n,4)")
        if not len(original):
            return torch.empty_like(xyzt)
        xyz = np.ascontiguousarray(original[:, :3])
        t = original[:, 3].astype(np.float64)
        if np.any((t < TIMES[0]-1e-6) | (t > TIMES[-1]+1e-6)):
            raise ValueError("The requested time lies outside the fitted interval")
        key = (xyz.dtype.str, len(xyz), hashlib.blake2b(xyz, digest_size=16).digest())
        if key not in self.cache:
            self.cache[key] = self.spatial(xyz)
            if len(self.cache) > 128:
                self.cache.popitem(last=False)
        vel, pressure = self.cache[key]
        self.cache.move_to_end(key)
        weights = np.column_stack([np.interp(t, TIMES, self.trajectory[:, i]) for i in range(3)])
        u = np.einsum("nt,ntc->nc", weights, vel)
        p = np.sum(pressure * (pressure_weights(t, self.table) @ self.pressure_inverse), axis=1)
        return torch.as_tensor(np.column_stack((u, p)), dtype=xyzt.dtype, device=xyzt.device)


def load_model(checkpoint, device="cpu"):
    with np.load(checkpoint, allow_pickle=False) as payload:
        if int(payload["version"]) != 1:
            raise ValueError("Unknown reduced checkpoint version")
        return Reduced(Spatial.restore(payload, "u_"), Spatial.restore(payload, "p_"),
                       Wall(payload["wall_points"], payload["wall_faces"]),
                       payload["table"], payload["trajectory"]).to(device).eval()


def anchor_fields(data, ids, metadata):
    values = []
    for t in ANCHORS:
        mesh = pv.read(data / "data_inner" / f"field_{t:g}.vtp")
        if points_hash(mesh.points) != metadata["cfd_points_sha256"]:
            raise ValueError("CFD geometry changed")
        current = mesh.points[ids]
        if values and not np.array_equal(current, xyz):
            raise ValueError("CFD rows differ between anchors")
        xyz = current.copy()
        values.append(np.column_stack((mesh.point_data["U"][ids], mesh.point_data["p"][ids])))
    return xyz, np.stack(values, axis=1)


def linear_trajectory():
    weights = np.zeros((len(TIMES), 3))
    for i in range(3):
        weights[:, i] = np.interp(TIMES, ANCHORS, np.eye(3)[:, i])
    return weights


def fit_trajectory(model, xyz):
    """Collocate two reduced momentum modes using analytic time and physical-space FD."""
    n = len(xyz)
    h = 0.00004
    coord_steps = np.eye(3) * h
    vel, _ = model.spatial(xyz)
    grad = np.empty((n, 3, 3, 3))
    pgrad = np.empty((n, 3, 3))
    lap = np.zeros_like(vel)
    for i, step in enumerate(coord_steps):
        up, pp = model.spatial(xyz+step)
        down, pm = model.spatial(xyz-step)
        grad[:, :, :, i] = (up - down) / (2*h)
        pgrad[:, :, i] = (pp - pm) / (2*h)
        lap += (up + down - 2 * vel) / h**2
    mid = (TIMES[:-1] + TIMES[1:]) / 2
    length = np.diff(TIMES)
    pressure = np.einsum("ja,nai->jni", pressure_weights(mid, model.table) @ model.pressure_inverse, pgrad)
    baseline = linear_trajectory()
    free = np.array([1, 2, 3, 4, 6, 7, 8, 9])
    # Weight the colocation equation by its local acceleration scale to balance
    # the large gradients of the near-wall and jet sites against the slow bulk.
    scale = 4 + np.linalg.norm(np.diff(vel, axis=1) / 0.05, axis=-1).mean(axis=1)
    q = np.interp(TIMES, model.table[:, 0], model.table[:, 1])
    qa = np.interp(ANCHORS, model.table[:, 0], model.table[:, 1])
    modes = np.array([[-1., 1., 0.], [0., -1., 1.]])

    def path(delta):
        weights = baseline.copy()
        weights[free] += delta.reshape(-1, 2) @ modes
        return weights

    def residual(delta):
        coefficients = path(delta)
        mean = (coefficients[:-1] + coefficients[1:]) / 2
        u = np.einsum("ja,nac->jnc", mean, vel)
        jac = np.einsum("ja,nack->jnck", mean, grad)
        acceleration = np.einsum("ja,nac->jnc", np.diff(coefficients, axis=0)/length[:, None], vel)
        convection = np.einsum("jnk,jnck->jnc", u, jac)
        diffusion = NU * np.einsum("ja,nac->jnc", mean, lap)
        momentum = (acceleration + convection + pressure - diffusion) / scale[None, :, None]
        # Soft inlet waveform observation is prescribed, and directly constrains
        # the coefficients of all no-slip and divergence-compatible anchor modes.
        inlet = (coefficients @ qa - q) * (20. / np.ptp(qa))
        div = np.trace(jac, axis1=2, axis2=3)
        return np.concatenate((momentum.ravel()/np.sqrt(momentum.size),
                               (0.12 * div / 100.).ravel()/np.sqrt(div.size),
                               inlet/np.sqrt(len(q)), 0.10*delta/np.sqrt(len(delta))))

    initial = np.zeros(2*len(free))
    solution = least_squares(residual, initial, bounds=(-0.75, 0.75), max_nfev=24,
                             ftol=1e-6, xtol=1e-6, gtol=1e-6)
    before = residual(initial)
    after = residual(solution.x)
    if not solution.success:
        raise RuntimeError(solution.message)
    return path(solution.x), dict(objective_before=float(before @ before), objective_after=float(after @ after),
                                  nfev=solution.nfev, fd_step_m=h, n_collocation=n)


def train(data, wall_mesh, output, matched_labels=False):
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "model.npz").exists():
        raise FileExistsError(f"Choose a fresh training output directory: {output}")
    rng = np.random.default_rng(SEED)
    train_split, metadata, _ = load_index_splits(data)
    rows = train_split[time_key(ANCHORS[0])].numpy()
    if not all(np.array_equal(train_split[time_key(t)].numpy(), rows) for t in ANCHORS):
        raise ValueError("The reduced basis needs identical train sites at all anchors")
    order = rng.permutation(len(rows))
    used, held = rows[order[2000:]], rows[order[:2000]]
    if matched_labels:
        used = used[:26664]
    xyz, labels = anchor_fields(data, used, metadata)
    mesh = geometry(wall_mesh).triangulate().clean()
    points = np.asarray(mesh.points, np.float32)
    faces = np.asarray(mesh.faces, np.int32)
    wall = Wall(points, faces)
    depth = wall.depths(xyz)
    # Native layer labels resolve velocity inside 0.5 mm of the no-slip wall.
    keep = depth >= 0.00045
    if matched_labels:
        # Equal per-frame observation budgets to C after replacing 7680 velocity
        # sites with native labels. A reduced basis requires co-located anchors.
        eligible = np.flatnonzero(keep)
        if len(eligible) < 18984:
            raise ValueError("Insufficient interior velocity sites for the matched budget")
        keep[:] = False
        keep[eligible[:18984]] = True
    archive = data / "near_wall_c" / LABEL_FILE
    verify_file(archive, LABEL_SHA256)
    with np.load(archive) as native:
        if not np.allclose(native["times"], ANCHORS, rtol=0., atol=1e-6):
            raise ValueError("Unexpected native training times")
        native_xyz = native["points"]
        native_velocity = native["U"].transpose(1, 0, 2)
        native_depth = native["distance_m"]
        native_ids = native["vertex_ids"]
    profile = ContinuousInletProfile(data / "inlet/cont_param/transportProperties")
    inlet_all = geometry(data / "inlet/inlet_sobol.vtp").points
    inlet_ids = rng.choice(len(inlet_all), 1200, replace=False)
    inlet = inlet_all[inlet_ids]
    inlet_depth = wall.depths(inlet)
    use = inlet_depth > 0.00004
    inlet = inlet[use]
    inlet_ids = inlet_ids[use]
    inlet_u = np.stack([profile.velocity_np(inlet[:, 0], inlet[:, 1], t) for t in ANCHORS], axis=1)
    uxyz = np.vstack((xyz[keep], native_xyz, inlet))
    udata = np.concatenate((labels[keep, :, :3], native_velocity, inlet_u))
    depths = np.concatenate((depth[keep], native_depth, inlet_depth[use]))
    udata /= wall_factor(depths)[:, None, None]
    print(f"Fitting local velocity expansions at {len(uxyz)} centres", flush=True)
    velocity = Spatial.fit(uxyz, udata.reshape(len(uxyz), -1))
    caps, cap_indices = [], []
    for name in ("outlet1", "outlet2"):
        cap = geometry(data / "outlet" / f"{name}_sobol.vtp").points
        ids = rng.choice(len(cap), 800, replace=False)
        caps.append(cap[ids])
        cap_indices.append(ids)
    print("Fitting pressure expansions", flush=True)
    pressure = Spatial.fit(np.vstack([xyz, *caps]), np.vstack([labels[:, :, 3], np.zeros((1600, 3))]))
    table = profile.temporal_np.copy()
    table[:, 1] *= -1
    model = Reduced(velocity, pressure, wall, table, linear_trajectory())
    mask = np.load(data / "near_wall_c/global_valid_mask.npz")
    mask_key = next(k for k in mask.files if mask[k].dtype == bool)
    permitted = np.flatnonzero(mask[mask_key])
    pool = load_pde_points(data, metadata)
    global_ids = rng.choice(permitted, 4000, replace=False)
    global_xyz = pool[global_ids]
    # The 40 um central difference uses a 90 um wall clearance. Caps are
    # open; exclude points within the stencil radius of their planes as well.
    near = np.load(data / "near_wall_c/train_pool.npz")
    layer_ids = rng.choice(len(near["points"]), 3500, replace=False)
    layers = near["points"][layer_ids]
    xyz_physics = np.vstack([global_xyz, layers])
    clearance = wall.depths(xyz_physics) >= 0.00009
    for surface in [inlet, *caps]:
        center = surface.mean(axis=0)
        _, _, axes = np.linalg.svd(surface.astype(float)-center, full_matrices=False)
        clearance &= np.abs((xyz_physics-center) @ axes[-1]) >= 0.00009
    print(f"Fitting reduced trajectory at {clearance.sum()} collocation sites", flush=True)
    trajectory, stats = fit_trajectory(model, xyz_physics[clearance])
    model.trajectory = trajectory
    fit_seconds = perf_counter() - start
    checkpoint = output / "model.npz"
    np.savez_compressed(checkpoint, version=1, wall_points=points, wall_faces=faces, table=table,
                        trajectory=trajectory, **velocity.dump("u_"), **pressure.dump("p_"))
    np.savez_compressed(output / "split.npz", train_ids=used, train_velocity_ids=used[keep], known_holdout=held,
                        native_ids=native_ids, inlet_ids=inlet_ids, outlet1_ids=cap_indices[0],
                        outlet2_ids=cap_indices[1], anchors=ANCHORS, global_ids=global_ids[clearance[:len(global_ids)]],
                        layer_ids=layer_ids[clearance[len(global_ids):]], physics_xyz=xyz_physics[clearance],
                        physics_t=(TIMES[1:] + TIMES[:-1])/2)
    validation_xyz, truth = anchor_fields(data, held, metadata)
    val_u, val_p = model.spatial(validation_xyz)
    stats.update(known_train_holdout_U=float(np.linalg.norm(val_u-truth[:, :, :3])/np.linalg.norm(truth[:, :, :3])),
                 known_train_holdout_p=float(np.linalg.norm(val_p-truth[:, :, 3])/np.linalg.norm(truth[:, :, 3])),
                 fit_seconds=fit_seconds, end_to_end_seconds=perf_counter()-start,
                 cpu_threads=2, train_xyz=len(used), train_velocity_xyz=int(keep.sum()),
                 matched_labels=matched_labels,
                 native_velocity_sites=len(native_xyz), table_sources="prescribed inlet/cont_param/transportProperties",
                 checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                 known_times=ANCHORS.tolist(), trajectory=trajectory.tolist())
    (output / "fit.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--wall-mesh", type=Path, default=ROOT/"data/Aorta_ryzhov_01_refined_raw/aortaWall/aortaWall_4.15.vtk")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--matched-labels", action="store_true",
                        help="Use 26664 U (including 7680 native) and 26664 p sites per anchor")
    options = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        train(options.data, options.wall_mesh, options.output, options.matched_labels)
