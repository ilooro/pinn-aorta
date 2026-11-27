"""Train a velocity PINN correction to the in-repository finite-volume trajectory."""
import argparse
from collections import OrderedDict
import csv
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from torch import nn

from .efficient_evaluate import REPO, digest
from .target_native_model import Lift
from .inlet_profile import ContinuousInletProfile
from .target_pressure import FlowWithPressure, INLET, SERIES, load_pressure
from .three_frame_prepare import read_mesh


SEED = 74091
NU = .0035 / 1040
DT = .00018
NATIVE_SOURCE = Path(__file__).with_name("target_native_model.py")
SNAPSHOTS = REPO/"artifacts/target10/hybrid/sources"


def repo_path(path):
    path = Path(path).resolve()
    return path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else str(path)


def save_atomic(data, path):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def check_components(config):
    for path, checksum in config["components"].items():
        if digest(REPO/path) != checksum:
            if (REPO/path).resolve() == NATIVE_SOURCE.resolve():
                saved = SNAPSHOTS/f"{checksum}.py"
                if saved.is_file() and digest(saved) == checksum:
                    continue
            raise ValueError(f"Frozen base component changed: {path}")


def snapshot_native():
    source = NATIVE_SOURCE.read_bytes()
    checksum = hashlib.sha256(source).hexdigest()
    SNAPSHOTS.mkdir(exist_ok=True, parents=True)
    saved = SNAPSHOTS/f"{checksum}.py"
    if not saved.exists():
        saved.write_bytes(source)
    if digest(saved) != checksum:
        raise ValueError("Native snapshot checksum mismatch")
    return saved


def native_class(cfg):
    if "native_source" in cfg:
        source = REPO/cfg["native_source"]
    else:
        old_hash = cfg["components"][repo_path(NATIVE_SOURCE)]
        source = SNAPSHOTS/f"{old_hash}.py"
        if not source.exists() and digest(NATIVE_SOURCE) == old_hash:
            return Lift
    module = importlib.util.spec_from_file_location(__package__+"._hybrid_frozen_native", source)
    implementation = importlib.util.module_from_spec(module)
    module.loader.exec_module(implementation)
    return implementation.Lift


def pressure_factory(loader):
    if not loader:
        return load_pressure
    module, function = loader.split(":")
    return getattr(importlib.import_module(module), function)


def inlet_plane(points):
    center = points.mean(0)
    normal = np.linalg.svd(points-center, full_matrices=False)[2][-1]
    radius = np.linalg.norm(points-center, axis=1).max()
    return np.r_[center, normal, radius]


def geom_features(points, wall, plane):
    d = wall.depths(points)
    # All distances are geometric and in metres. Restrict the inlet plane to
    # a disk to avoid applying the axial inlet gate in the other vessel limb.
    delta = points-plane[:3]
    axial = np.abs(delta @ plane[3:6])
    radial = np.sqrt(np.maximum((delta**2).sum(1)-axial**2, 0))
    near_inlet = np.clip(2-radial/plane[6], 0, 1)
    inlet_gate = 1-near_inlet*(1-np.tanh(axial/.002))
    return np.column_stack((points, d, inlet_gate)).astype("f4")


def sample_sites(g, wall, n, rng):
    caps = cKDTree(np.vstack((g["inlet_xyz"], g["outlet_xyz"])))
    points, layers, ids = [], [], []
    for kind, count in (("bulk_xyz", n-n//3), ("layer_xyz", n//3)):
        all_xyz = g[kind]
        trial = rng.choice(len(all_xyz), min(len(all_xyz), 4*count), replace=False)
        x = all_xyz[trial]
        keep = (caps.query(x)[0] > .0014) & (wall.depths(x) > .000012)
        taken = trial[keep][:count]
        if len(taken) != count:
            raise ValueError(f"Insufficient domain points for {kind}")
        points.append(all_xyz[taken])
        ids.append(taken)
        layers.append(np.full(count, kind == "layer_xyz"))
    order = rng.permutation(n)
    return np.vstack(points)[order], np.concatenate(layers)[order], np.concatenate(ids)[order]


def draw_times(n, rng):
    # The excluded time table is used only as a veto for the three temporal
    # stencil evaluations including float32 aliases.
    forbidden = np.arange(410, 421, dtype="f4")/100
    times = np.zeros(n, dtype="f4")
    bad = np.ones(n, dtype=bool)
    while bad.any():
        times[bad] = rng.uniform(4.1+DT+.000001, 4.2-DT-.000001, bad.sum())
        arms = times[:, None] + np.array([0, DT, -DT], dtype="f4")
        bad = (np.abs(arms[:, :, None]-forbidden) < .000001).any((1, 2))
    return times


def endpoint_defects(base, xyz):
    """Difference between the endpoint corrections of the numerical trajectory."""
    observed, parts = base.prepare(xyz)
    return np.stack([(observed[:, j+1, :3]-finish[:, :3])-(observed[:, j, :3]-start[:, :3])
                     for j, (_, start, finish) in enumerate(parts)], axis=1)


def choose_interval(values, times, anchors):
    interval = np.searchsorted(anchors[1:-1], times)
    return values[np.arange(len(times)), interval]


def other_grid(cfg):
    if "other_velocity" not in cfg:
        return None
    spec = json.loads((REPO/cfg["other_velocity"]).read_text(encoding="utf-8-sig"))
    return native_class(cfg)(spec)


class RawPair:
    """Paired trajectories before any observed-anchor correction."""
    def __init__(self, fine, coarse):
        self.fine, self.coarse = fine, coarse
        self.cache = OrderedDict()

    def features(self, x, depth, t):
        x = np.ascontiguousarray(x)
        key = (len(x), hashlib.blake2b(x, digest_size=16).digest())
        if key not in self.cache:
            parts = []
            fine_parts, exponent = native_projection(self.fine, x)
            coarse_parts, _ = native_projection(self.coarse, x)
            for j, (fine, coarse) in enumerate(zip(self.fine.runs, self.coarse.runs)):
                wf, wc = fine_parts[j][0], coarse_parts[j][0]
                endpoints = []
                for time in self.fine.ts[j:j+2]:
                    uf = fine.at(wf, time)[:, :3]
                    uc = coarse.at(wc, time)[:, :3]
                    endpoints.extend((uf, uf-uc))
                parts.append((wf, wc, np.column_stack(endpoints)))
            self.cache[key] = parts, exponent
            if len(self.cache) > 48:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        interval = np.searchsorted(self.fine.ts[1:-1], t)
        result = np.empty((len(x), 19), dtype="f4")
        parts, local_exponent = self.cache[key]
        for j, (fine, coarse) in enumerate(zip(self.fine.runs, self.coarse.runs)):
            picked = np.where(interval == j)[0]
            if not len(picked):
                continue
            wf, wc, endpoints = parts[j]
            tt = t[picked]
            uf = fine.at(tuple(z[picked] for z in wf), tt)[:, :3]
            uc = coarse.at(tuple(z[picked] for z in wc), tt)[:, :3]
            exponent = local_exponent[picked]
            if getattr(self.fine, "reference_interval", None):
                exponent = 1+(exponent-1)*np.diff(self.fine.ts)[j]/self.fine.reference_interval
            result[picked] = np.column_stack((uf, uf-uc, endpoints[picked], exponent))
        return result


def native_projection(base, xyz):
    """Use exactly the trajectory interpolation and layer exponent of the frozen lift."""
    key = (len(xyz), hashlib.blake2b(np.ascontiguousarray(xyz), digest_size=12).digest())
    parts = base.memory[key][1] if key in base.memory else base.prepare(xyz)[1]
    if hasattr(base, "prepare_extra"):
        extra = base.extra[key] if key in base.extra else base.prepare_extra(xyz)
        return parts, np.ravel(extra[1])
    return parts, np.full(len(xyz), base.power)


def observed_endpoints(config, base, other, output):
    rng = np.random.default_rng(SEED+182)
    rows = {k: [] for k in ("features", "target", "training", "frame_id", "point_id")}
    for j, frame in enumerate(config["frames"][1:]):
        with np.load(SERIES/f"dense/native_{frame}.npz", allow_pickle=False) as z:
            if not np.all(z["frame_id"] == frame):
                raise ValueError("Unexpected observed endpoint provenance")
            d = z["distance_m"]
            skin = (d > .000010) & (d <= .0005)
            ids = np.concatenate([rng.choice(np.where(mask)[0], 7500, replace=False)
                                  for mask in (skin, d > .0005)])
            rng.shuffle(ids)
            xyz, truth, point = z["xyz"][ids], z["U"][ids], z["point_id"][ids]
        geom = geom_features(xyz, base.anchor.wall, np.asarray(config["plane"]))
        fine, coarse = base.runs[j], other.runs[j]
        wf, wc = native_projection(base, xyz)[0][j][0], native_projection(other, xyz)[0][j][0]
        uf = fine.at(wf, frame/100)[:, :3]
        uc = coarse.at(wc, frame/100)[:, :3]
        rows["features"].append(np.column_stack((geom, uf, uf-uc)).astype("f4"))
        rows["target"].append(truth.astype("f4"))
        rows["training"].append(np.arange(len(xyz)) < 12500)
        rows["frame_id"].append(np.full(len(xyz), frame))
        rows["point_id"].append(point)
    np.savez_compressed(output, **{k: np.concatenate(v) for k,v in rows.items()})


def section_rule(path):
    # Group triangle centroids on a fine 2D quadrature grid in the slice plane.
    # The supplied oriented slices point against the forward volume flux.
    mesh = read_mesh(path).triangulate()
    corners = mesh.points[mesh.faces.reshape(-1, 4)[:, 1:]].astype(float)
    center = corners.mean(1)
    face = -.5*np.cross(corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0])
    area = np.linalg.norm(face, axis=1)
    axes = np.linalg.svd(center-center.mean(0), full_matrices=False)[2][:2]
    coords = center @ axes.T
    cell = np.floor((coords-coords.min(0))*(26/np.ptp(coords, axis=0).max())).astype(int)
    _, ids = np.unique(cell, axis=0, return_inverse=True)
    total = np.bincount(ids, weights=area)
    xyz = np.stack([np.bincount(ids, weights=a*area)/total for a in center.T], axis=1)
    weights = np.stack([np.bincount(ids, weights=a)/area.sum() for a in face.T], axis=1)
    return xyz, weights, area.sum()


def build_flux(args):
    cfg = json.loads((args.cache/"config.json").read_text(encoding="utf-8"))
    check_components(cfg)
    spec = json.loads((REPO/cfg["velocity"]).read_text(encoding="utf-8-sig"))
    base = native_class(cfg)(spec)
    other = other_grid(cfg)
    pair = RawPair(base, other) if cfg.get("observed_grid") else None
    rng = np.random.default_rng(SEED+109)
    times = draw_times(48, rng)
    profile = ContinuousInletProfile(INLET)
    slices = REPO.parent/"data/Aorta_ryzhov_01_refined/slices"
    paths = [slices/f"slice{i}_mesh.vtp" for i in range(1, 5)]
    rules = [section_rule(path) for path in paths]
    count = max(len(r[0]) for r in rules)
    features, weights, targets, digits, training, sections = [], [], [], [], [], []
    for k, (xyz, w, area) in enumerate(rules):
        geom = geom_features(xyz, base.anchor.wall, np.asarray(cfg["plane"]))
        defects = endpoint_defects(base, xyz) if other is None else None
        for it, tt in enumerate(times):
            t = np.full(len(xyz), tt)
            velocity = base.fields(xyz, t.astype(float))[:, :3]
            if pair is not None:
                direction = pair.features(xyz, geom[:, 3], t.astype(float))
            elif other is None:
                direction = choose_interval(defects, t, base.ts)
            else:
                direction = velocity-other.fields(xyz, t.astype(float))[:, :3]
            f = np.column_stack((geom, velocity, direction))
            features.append(np.pad(f, ((0, count-len(f)), (0,0))))
            weights.append(np.pad(w, ((0, count-len(f)), (0,0))))
            targets.append(float(profile.flow(float(tt))/area))
            digits.append(tt)
            training.append(it < 36)
            sections.append(k+1)
        print(f"Measured slice {k+1}, {len(xyz)} quadrature cells", flush=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    np.savez_compressed(args.output, features=np.array(features, dtype="f4"),
                        weights=np.array(weights, dtype="f4"), target=np.array(targets, dtype="f4"),
                        times=digits, training=training, section=sections)
    inputs = {str(p): digest(p) for p in [*paths, INLET]}
    args.output.with_suffix(".json").write_text(json.dumps(dict(inputs=inputs, config=digest(args.cache/"config.json"),
                flux_sha=digest(args.output), seed=SEED+109, groups=len(training),
                area_m2=[r[2] for r in rules]), indent=2), encoding="utf-8")


def build(args):
    start = perf_counter()
    spec = json.loads(args.velocity.read_text(encoding="utf-8-sig"))
    frames = spec["frames"]
    if frames not in ([410, 420], [410, 415, 420]):
        raise ValueError("Unexpected anchor frames")
    native_source = snapshot_native()
    base = native_class(dict(native_source=repo_path(native_source)))(spec)
    pressure = pressure_factory(args.pressure_loader)(args.pressure)
    if not np.array_equal(np.rint(pressure.approx.frames*100).astype(int), frames):
        raise ValueError("Matched pressure and velocity anchor frames required")
    component_paths = [args.velocity, args.pressure, native_source,
                       Path(__file__).with_name("target_anchor.py"), Path(__file__).with_name("target_pressure.py"),
                       Path(__file__).with_name("interval_dense_spatial.py"), Path(__file__).with_name("efficient_reduced.py"),
                       SERIES/"data/geometry.npz", *(SERIES/f"dense/native_{f}.npz" for f in frames)]
    if args.pressure_loader:
        module = importlib.import_module(args.pressure_loader.split(":")[0])
        component_paths.append(Path(module.__file__))
        pressure_spec = json.loads(args.pressure.read_text(encoding="utf-8-sig"))
        for name, checksum in pressure_spec["components"].items():
            source = REPO/name
            if digest(source) != checksum:
                raise ValueError(f"Numerical pressure dependency changed: {source}")
            component_paths.append(source)
    components = [spec]
    if args.other_velocity:
        other_spec = json.loads(args.other_velocity.read_text(encoding="utf-8-sig"))
        if other_spec["frames"] != spec["frames"]:
            raise ValueError("Both discretizations must use the same anchor frames")
        components.append(other_spec)
        component_paths.append(args.other_velocity)
    for part in components:
        for run in [*part["runs"], *part.get("wall_runs", [])]:
            component_paths.extend(REPO/run/f for f in ("sites.npz", "fields.npy", "times.npy", "config.json"))
        if part.get("wall_runs"):
            component_paths.append(Path(__file__).with_name("target_wall_flow.py"))
        if part.get("responses"):
            component_paths.append(Path(__file__).with_name("target_native_calibration.py"))
            component_paths.extend(REPO/p for p in part["responses"])
        if part.get("wall_shift"):
            component_paths.append(Path(__file__).with_name("target_wall_shift.py"))
    config = dict(velocity=repo_path(args.velocity), pressure=repo_path(args.pressure), frames=frames,
                  native_source=repo_path(native_source),
                  components={repo_path(p): digest(p) for p in component_paths}, seed=SEED,
                  stencil_dt_s=DT, nu_m2_s=NU, training_sites=args.train_sites,
                  validation_sites=args.validation_sites, draws_per_site=args.repeats)
    if args.other_velocity:
        config["other_velocity"] = repo_path(args.other_velocity)
    if args.pressure_loader:
        config["pressure_loader"] = args.pressure_loader
    if args.observed_grid and not args.other_velocity:
        raise ValueError("An observed grid response needs a companion trajectory")
    config["observed_grid"] = args.observed_grid
    other = other_grid(config)
    pair = RawPair(base, other) if args.observed_grid else None
    args.output.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(SEED)
    with np.load(SERIES/"data/geometry.npz", allow_pickle=False) as g:
        xyz, layer, point_ids = sample_sites(g, base.anchor.wall, args.train_sites+args.validation_sites, rng)
        plane = inlet_plane(g["inlet_xyz"].astype(float))
    np.savez_compressed(args.output/"sites.npz", xyz=xyz, layer=layer, point_id=point_ids, plane=plane,
                        validation=np.arange(len(xyz)) >= args.train_sites)
    config["plane"] = plane.tolist()
    if pair is not None:
        archive = args.output/"endpoints.npz"
        observed_endpoints(config, base, other, archive)
        config["observed_sha"] = digest(archive)
    # Bound the differencing step by the true wall distance. The cap exclusion
    # is wider than any stencil arm and prevents crossing the physical outlets.
    h = np.minimum(.00030, .32*base.anchor.wall.depths(xyz))
    xyz = xyz.astype(float)
    delta = h[:, None, None]*np.eye(3)[None, :, :]
    points = np.concatenate((xyz[:, None], xyz[:, None]+delta, xyz[:, None]-delta), axis=1)
    flat = points.reshape(-1, 3)
    geom = geom_features(flat, base.anchor.wall, plane).reshape(len(xyz), 7, 5)
    defects = endpoint_defects(base, flat) if args.defect and other is None else None
    if args.pressure_loader:
        prepared_p = pressure.prepare(flat, geom[:, :, 3].ravel())
    else:
        spatial_phi = pressure.approx.spatial(flat)
        spatial_p = pressure.anchors(flat)
        cap = pressure.cap_factor(flat)
    train = np.arange(len(xyz)) < args.train_sites
    data = {k: [] for k in ("features", "times", "h", "grad_p", "training", "layer")}
    for repeat in range(args.repeats):
        t = draw_times(len(xyz), rng)
        ts = np.repeat(t, 7)
        # Every velocity/pressure value here is an evaluation of the frozen
        # trajectory or analytic pressure head. Neither provides a loss target.
        u = base.fields(flat, ts.astype(float))[:, :3].reshape(len(t), 7, 3)
        if args.pressure_loader:
            p = pressure.eval_prepared(prepared_p, ts)
        else:
            p = cap*pressure.approx.predict(spatial_phi, spatial_p, ts, pressure.mode)
        p = p.reshape(len(t), 7)
        temporal = np.column_stack((t+np.float32(DT), t-np.float32(DT)))
        ut = np.stack([base.fields(xyz, arm.astype(float))[:, :3] for arm in temporal.T], axis=1)
        all_geom = np.concatenate((geom, geom[:, [0, 0]]), axis=1)
        features = np.concatenate((all_geom, np.concatenate((u, ut), axis=1)), axis=2)
        if pair is not None:
            spatial_raw = pair.features(flat, geom[:, :, 3].ravel(), ts.astype(float)).reshape(len(t), 7, 19)
            temporal_raw = np.stack([pair.features(xyz, geom[:, 0, 3], arm.astype(float)) for arm in temporal.T], axis=1)
            features = np.concatenate((features, np.concatenate((spatial_raw, temporal_raw), axis=1)), axis=2)
        elif other is not None:
            coarse = other.fields(flat, ts.astype(float))[:, :3].reshape(len(t), 7, 3)
            coarse_ut = np.stack([other.fields(xyz, arm.astype(float))[:, :3] for arm in temporal.T], axis=1)
            features = np.concatenate((features, np.concatenate((u-coarse, ut-coarse_ut), axis=1)), axis=2)
        elif defects is not None:
            spatial_defect = choose_interval(defects, ts, base.ts).reshape(len(t), 7, 3)
            center_defect = defects.reshape(len(t), 7, len(frames)-1, 3)[:, 0]
            temporal_defect = np.stack([choose_interval(center_defect, arm, base.ts) for arm in temporal.T], axis=1)
            features = np.concatenate((features, np.concatenate((spatial_defect, temporal_defect), axis=1)), axis=2)
        data["features"].append(features.astype("f4"))
        data["times"].append(np.column_stack((ts.reshape(-1, 7), temporal)))
        data["h"].append(h.astype("f4"))
        data["grad_p"].append(((p[:, 1:4]-p[:, 4:7])/(2*h[:, None])).astype("f4"))
        data["training"].append(train)
        data["layer"].append(layer)
        print(f"Built independent time draw {1+repeat}/{args.repeats}", flush=True)
    np.savez_compressed(args.output/"collocation.npz", **{k: np.concatenate(v) for k, v in data.items()})
    config.update(plane=plane.tolist(), collocation_sha=digest(args.output/"collocation.npz"),
                  sites_sha=digest(args.output/"sites.npz"), preparation_s=perf_counter()-start)
    (args.output/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def repressure(args):
    """Keep the exact velocity/stencils, recompute the entire pressure gradient."""
    start = perf_counter()
    cfg = json.loads((args.cache/"config.json").read_text(encoding="utf-8"))
    check_components(cfg)
    if digest(args.cache/"collocation.npz") != cfg["collocation_sha"]:
        raise ValueError("Invalid source collocation")
    pack = pressure_factory(args.pressure_loader)(args.pressure)
    if not np.array_equal(np.rint(pack.approx.frames*100).astype(int), cfg["frames"]):
        raise ValueError("New pressure must have identical observed times")
    spec = json.loads(args.pressure.read_text(encoding="utf-8-sig"))
    loader_file = Path(importlib.import_module(args.pressure_loader.split(":")[0]).__file__)
    cfg["components"].update({repo_path(args.pressure):digest(args.pressure), repo_path(loader_file):digest(loader_file)})
    for path, sha in spec["components"].items():
        if digest(REPO/path) != sha:
            raise ValueError(f"Pressure payload mismatch: {path}")
        cfg["components"][repo_path(REPO/path)] = sha
    with np.load(args.cache/"collocation.npz", allow_pickle=False) as z:
        data = dict(z)
    n = cfg["training_sites"]+cfg["validation_sites"]
    geo = data["features"][:n, :7, :4].reshape(-1, 4)
    prepared = pack.prepare(geo[:, :3], geo[:, 3])
    for first in range(0, len(data["times"]), n):
        take = slice(first, first+n)
        p = pack.eval_prepared(prepared, data["times"][take, :7].ravel()).reshape(n, 7)
        data["grad_p"][take] = (p[:, 1:4]-p[:, 4:7])/(2*data["h"][take, None])
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output/"collocation.npz", **data)
    cfg.update(pressure=repo_path(args.pressure), pressure_loader=args.pressure_loader,
               parent_collocation_sha=cfg["collocation_sha"], collocation_sha=digest(args.output/"collocation.npz"),
               pressure_rebuild_s=perf_counter()-start)
    (args.output/"config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for filename in ("sites.npz", "endpoints.npz", "flux.npz"):
        path = args.cache/filename
        if path.exists():
            shutil.copy2(path, args.output/filename)
    if (args.output/"flux.npz").exists():
        manifest = json.loads((args.cache/"flux.json").read_text(encoding="utf-8"))
        if manifest["config"] != digest(args.cache/"config.json") or manifest["flux_sha"] != digest(args.output/"flux.npz"):
            raise ValueError("Source flux batches have changed")
        manifest["config"] = digest(args.output/"config.json")
        (args.output/"flux.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


class Correction(nn.Module):
    def __init__(self, frames, width, architecture="free", bridge="power"):
        super().__init__()
        self.architecture = architecture
        self.bridge = bridge
        self.register_buffer("anchor_times", torch.tensor(frames, dtype=torch.float32)/100)
        self.register_buffer("center", torch.tensor([-.017, .005, -.071]))
        self.register_buffer("length", torch.tensor([.022, .020, .043]))
        self.register_buffer("frequencies", torch.randn(3, 16)*torch.linspace(.8, 5.5, 16))
        inputs = {"free": 45, "defect": 45, "intergrid": 48, "observed_grid": 44, "observed_shear": 44}[architecture]
        self.hidden = nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Linear(width, width),
                                    nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        channels = 5 if architecture == "observed_shear" else (3 if architecture == "free" else 1)
        self.out = nn.Linear(width, channels)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def observed_response(self, geom, velocity, difference):
        x = (geom[..., :3]-self.center)/self.length
        d = geom[..., 3:4]
        trig = x @ self.frequencies
        feat = torch.cat((x, trig.sin(), trig.cos(), torch.tanh(d/.00035), torch.tanh(d/.0015),
                          velocity, torch.linalg.vector_norm(velocity, dim=-1, keepdim=True),
                          (difference/.08).tanh()), dim=-1)
        value = self.out(self.hidden(feat)).tanh()
        gate = -torch.expm1(-d/.000020)*geom[..., 4:5]
        response = 1.5*value[..., :1]*difference
        if self.architecture == "observed_shear":
            # Leading order of a local gain and rotation of the wall shear
            # vector. The additional term decays away from the boundary layer.
            local = value[..., 1:2]*velocity+torch.linalg.cross(value[..., 2:5], velocity)
            response = response+.55*torch.exp(-(d/.0012).square())*local
        return gate*response

    def forward(self, f, t):
        x = (f[..., :3]-self.center)/self.length
        d = f[..., 3:4]
        u = f[..., 5:8]
        basis = x @ self.frequencies
        j = torch.bucketize(t.contiguous(), self.anchor_times[1:-1])
        s = (t-self.anchor_times[j])/(self.anchor_times[j+1]-self.anchor_times[j])
        if self.architecture.startswith("observed_"):
            geom = f[..., :5]
            current = self.observed_response(geom, f[..., 8:11], f[..., 11:14])
            left = self.observed_response(geom, f[..., 14:17], f[..., 17:20])
            right = self.observed_response(geom, f[..., 20:23], f[..., 23:26])
            if self.bridge == "transit":
                # One inlet radius divided by the peak prescribed bulk speed.
                span = (self.anchor_times[j+1]-self.anchor_times[j])/.006639
                wl = torch.sinh((1-s)*span)/torch.sinh(span)
                wr = torch.sinh(s*span)/torch.sinh(span)
                correction = current-wl[..., None]*left-wr[..., None]*right
            else:
                weight = s.clamp(0, 1).pow(f[..., 26])[..., None]
                correction = current-torch.lerp(left, right, weight)
            at_anchor = (t == self.anchor_times[j]) | (t == self.anchor_times[j+1])
            return torch.where(at_anchor[..., None], 0., correction)
        tau = (t-self.anchor_times[0])/(self.anchor_times[-1]-self.anchor_times[0])
        temporal = torch.stack((tau, s, (2*torch.pi*tau).sin(), (2*torch.pi*tau).cos()), dim=-1)
        z = torch.cat((x, basis.sin(), basis.cos(), torch.tanh(d/.00035), torch.tanh(d/.0015),
                       u, torch.linalg.vector_norm(u, dim=-1, keepdim=True), temporal), dim=-1)
        if self.architecture == "intergrid":
            z = torch.cat((z, (f[..., 8:11]/.08).tanh()), dim=-1)
        wall = -torch.expm1(-d.clamp_min(0)/.00045)
        gate = 4*s*(1-s)*f[..., 4]
        amplitude = self.out(self.hidden(z)).tanh()
        if self.architecture == "defect":
            return .70*wall*gate[..., None]*amplitude*f[..., 8:11]
        if self.architecture == "intergrid":
            # An extrapolation of bounded magnitude. Stencils above and the
            # training loss still operate on the complete corrected field.
            return 1.5*wall*gate[..., None]*amplitude.clamp_min(0)*f[..., 8:11]
        return .16*wall*gate[..., None]*amplitude


class HybridVelocity(nn.Module):
    def __init__(self, base, net, plane, other=None):
        super().__init__()
        self.base = base
        self.other = other
        self.pair = RawPair(base, other) if net.architecture.startswith("observed_") else None
        self.net = net
        self.plane = plane
        self._spatial_cache = OrderedDict()

    def forward(self, xyzt):
        q = xyzt.detach().cpu().numpy()
        u = self.base.fields(q[:, :3], q[:, 3].astype(float))[:, :3]
        xyz = np.ascontiguousarray(q[:, :3])
        key = (len(xyz), hashlib.blake2b(xyz, digest_size=16).digest())
        if key not in self._spatial_cache:
            geom = geom_features(xyz, self.base.anchor.wall, self.plane)
            defect = endpoint_defects(self.base, xyz) if self.net.architecture == "defect" else None
            self._spatial_cache[key] = (geom, defect)
            if len(self._spatial_cache) > 64:
                self._spatial_cache.popitem(last=False)
        self._spatial_cache.move_to_end(key)
        geom, defect = self._spatial_cache[key]
        parts = [geom, u]
        if defect is not None:
            parts.append(choose_interval(defect, q[:, 3], self.base.ts))
        elif self.net.architecture == "intergrid":
            parts.append(u-self.other.fields(xyz, q[:, 3].astype(float))[:, :3])
        elif self.pair is not None:
            parts.append(self.pair.features(xyz, geom[:, 3], q[:, 3].astype(float)))
        f = torch.as_tensor(np.column_stack(parts), dtype=xyzt.dtype, device=xyzt.device)
        return f[:, 5:8]+self.net(f, xyzt[:, 3])


class HybridWithPreparedPressure(nn.Module):
    def __init__(self, velocity, pressure):
        super().__init__()
        self.velocity = velocity
        self.pressure = pressure
        self.cache = OrderedDict()

    def forward(self, xyzt):
        u = self.velocity(xyzt)
        query = xyzt.detach().cpu().numpy()
        xyz = np.ascontiguousarray(query[:, :3])
        key = (len(xyz), hashlib.blake2b(xyz, digest_size=16).digest())
        if key not in self.cache:
            d = self.velocity.base.anchor.wall.depths(xyz)
            self.cache[key] = self.pressure.prepare(xyz, d)
            if len(self.cache) > 48:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        p = self.pressure.eval_prepared(self.cache[key], query[:, 3])
        return torch.column_stack((u, torch.as_tensor(p, dtype=xyzt.dtype, device=xyzt.device)))


def load_model(checkpoint, device="cpu"):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = state["config"]
    check_components(cfg)
    net = Correction(cfg["frames"], cfg["width"], cfg.get("architecture", "free"), cfg.get("bridge", "power"))
    net.load_state_dict(state["model"])
    spec = json.loads((REPO/cfg["velocity"]).read_text(encoding="utf-8-sig"))
    velocity = HybridVelocity(native_class(cfg)(spec), net, np.asarray(cfg["plane"]), other_grid(cfg))
    pressure = pressure_factory(cfg.get("pressure_loader"))(REPO/cfg["pressure"])
    wrapper = HybridWithPreparedPressure if cfg.get("pressure_loader") else FlowWithPressure
    return wrapper(velocity, pressure).to(device).eval()


def terms(model, data, ix):
    feature, times = data["features"][ix], data["times"][ix]
    h = data["h"][ix, None]
    correction = model(feature, times)
    u = feature[..., 5:8]+correction
    grad = (u[:, 1:4]-u[:, 4:7])/(2*h[..., None])
    lap = (u[:, 1:4]+u[:, 4:7]-2*u[:, :1]).sum(1)/h.square()
    ut = (u[:, 7]-u[:, 8])/(times[:, 7:8]-times[:, 8:9])
    mom = ut + (u[:, 0, :, None]*grad).sum(1) + data["grad_p"][ix]-NU*lap
    div = grad.diagonal(dim1=1, dim2=2).sum(1)
    return mom, div, correction[:, 0]


def objective(mom, div, corr, div_weight, trust):
    # Pseudo-Huber penalties prevent isolated MLS stencil jumps from
    # dominating the pressure-driven evolution in smooth lumen regions.
    huber = lambda z: (torch.sqrt(1+z.square())-1).mean()
    return huber(mom/20)+div_weight*huber(div/32)+trust*(corr/.05).square().mean()


def flux_error(net, data, batch):
    f = data["features"][batch]
    t = data["times"][batch, None].expand(-1, f.shape[1])
    u = f[..., 5:8]+net(f, t)
    return (u*data["weights"][batch]).sum((1, 2))-data["target"][batch]


def flux_loss(error):
    # Signed flow defect divided by section area gives a mean normal speed.
    return (torch.sqrt(1+(error/.015).square())-1).mean()


def raw_forecast_error(net, observed, ids):
    f = observed["features"][ids]
    forecast = f[:, 5:8]+net.observed_response(f[:, :5], f[:, 5:8], f[:, 8:11])
    truth = observed["target"][ids]
    delta = forecast-truth
    scale = .03+.16*torch.linalg.vector_norm(truth, dim=1, keepdim=True)
    return ((torch.sqrt(1+(delta/scale).square())-1).mean(),
            100*torch.linalg.vector_norm(delta)/torch.linalg.vector_norm(truth))


@torch.inference_mode()
def validate_physics(net, data, ids, div_weight, trust):
    chunks = [terms(net, data, batch) for batch in ids.split(512)]
    mom, div, corr = [torch.cat(v) for v in zip(*chunks)]
    return dict(loss=float(objective(mom, div, corr, div_weight, trust)),
                momentum_rms_m_s2=float(mom.square().sum(1).mean().sqrt()),
                divergence_rms_s=float(div.square().mean().sqrt()),
                correction_rms_m_s=float(corr.square().sum(1).mean().sqrt()))


def train(args):
    start = perf_counter()
    cfg = json.loads((args.cache/"config.json").read_text(encoding="utf-8"))
    check_components(cfg)
    if digest(args.cache/"collocation.npz") != cfg["collocation_sha"]:
        raise ValueError("Collocation changed")
    cfg.update(width=args.width, batch_size=args.batch_size, learning_rate=args.lr,
               architecture=args.architecture, divergence_weight=args.div_weight,
               correction_regularization=args.trust)
    if args.architecture.startswith("observed_"):
        cfg["bridge"] = args.bridge
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    with np.load(args.cache/"collocation.npz", allow_pickle=False) as z:
        data = {k: torch.as_tensor(z[k], device=args.device) for k in z.files}
    observed = None
    if args.architecture.startswith("observed_"):
        if not cfg.get("observed_grid") or digest(args.cache/"endpoints.npz") != cfg["observed_sha"]:
            raise ValueError("Observed endpoint data must match the paired resolution cache")
        with np.load(args.cache/"endpoints.npz", allow_pickle=False) as z:
            observed = {k: torch.as_tensor(z[k], device=args.device) for k in z.files}
        obs_train, obs_val = torch.where(observed["training"])[0], torch.where(~observed["training"])[0]
        cfg.update(observed_weight=args.observed_weight, observed_warmup=args.warmup)
    flux = None
    if args.flux:
        manifest = json.loads(args.flux.with_suffix(".json").read_text(encoding="utf-8"))
        if manifest["config"] != digest(args.cache/"config.json") or manifest["flux_sha"] != digest(args.flux):
            raise ValueError("Flux collocation must match the selected base and geometry")
        with np.load(args.flux, allow_pickle=False) as z:
            flux = {k: torch.as_tensor(z[k], device=args.device) for k in z.files}
        flux_train = torch.where(flux["training"])[0]
        flux_val = torch.where(~flux["training"])[0]
        cfg.update(flux_weight=args.flux_weight, flux_sha=manifest["flux_sha"])
    train_ids = torch.where(data["training"])[0]
    val_ids = torch.where(~data["training"])[0]
    if args.architecture == "defect" and data["features"].shape[-1] < 11:
        raise ValueError("Defect architecture needs a cache built with --defect")
    if (args.architecture == "intergrid" or args.architecture.startswith("observed_")) != ("other_velocity" in cfg):
        raise ValueError("Intergrid corrections require a paired discretization cache")
    net = Correction(cfg["frames"], cfg["width"], args.architecture, args.bridge).to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=.0001)
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    previous_s = 0.
    if args.resume:
        last = torch.load(args.output/"last.pt", map_location=args.device, weights_only=True)
        if last["config"] != cfg:
            raise ValueError("Resume requires identical collocation and training configuration")
        net.load_state_dict(last["model"])
        optimizer.load_state_dict(last["optimizer"])
        rng.set_state(last["rng"].cpu())
        first, best = last["step"], last["best_validation"]
        previous_s = last["seconds"]
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        first, best = 0, float("inf")
        (args.output/"config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        save_atomic(dict(model=net.state_dict(), config=cfg, step=0), args.output/"initial.pt")
    for step in range(first, args.steps+1):
        if step != first:
            loss = 0.
            if observed is not None:
                ix = torch.randint(len(obs_train), (256,), generator=rng).to(args.device)
                obs_loss, _ = raw_forecast_error(net, observed, obs_train[ix])
                loss = args.observed_weight*obs_loss
            if observed is None or step > args.warmup:
                local = torch.randint(len(train_ids), (args.batch_size,), generator=rng)
                batch = train_ids[local.to(args.device)]
                loss = loss+objective(*terms(net, data, batch), args.div_weight, args.trust)
                if flux is not None:
                    choice = torch.randint(len(flux_train), (2,), generator=rng).to(args.device)
                    loss = loss + args.flux_weight*flux_loss(flux_error(net, flux, flux_train[choice]))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            optimizer.step()
        if step == first and args.resume:
            continue
        if step % 100 and step != args.steps:
            continue
        val = validate_physics(net, data, val_ids, args.div_weight, args.trust)
        if observed is not None:
            with torch.inference_mode():
                error, pct = raw_forecast_error(net, observed, obs_val)
            val["raw_observed_U_pct"] = float(pct)
            val["loss"] += args.observed_weight*float(error)
        if flux is not None:
            with torch.inference_mode():
                flux_residual = torch.cat([flux_error(net, flux, batch) for batch in flux_val.split(8)])
            val["flux_speed_rms_m_s"] = float(flux_residual.square().mean().sqrt())
            val["loss"] += args.flux_weight*float(flux_loss(flux_residual))
        seconds = perf_counter()-start+previous_s
        row = dict(step=step, seconds=seconds, **val)
        with (args.output/"physics_history.csv").open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=row)
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        state = dict(config=cfg, model=net.state_dict(), step=step, seconds=seconds)
        if val["loss"] < best:
            best = val["loss"]
            save_atomic(state, args.output/"best.pt")
        save_atomic(dict(**state, optimizer=optimizer.state_dict(), rng=rng.get_state(),
                         best_validation=best), args.output/"last.pt")
        print(json.dumps(row), flush=True)


@torch.inference_mode()
def midpoint(args):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if state["config"]["frames"] != [410, 420]:
        raise ValueError("Midpoint test requires both models trained with endpoints only")
    model = load_model(args.checkpoint, args.device)
    viscous = None
    if getattr(args, "viscous_slopes", None):
        from .target_neural_viscous import DirectionalCorrection
        viscous = DirectionalCorrection(args.viscous_slopes, args.viscous_checkpoint)
    exported = {}
    results = {}
    for dataset in ("projected", "native"):
        with np.load(SERIES/f"data/midpoint/dev_{dataset}_415.npz") as z:
            x, target = z["xyz"].astype("f4"), z["U"]
        t = np.full(len(x), 4.15, dtype="f4")
        xt = torch.as_tensor(np.column_stack((x, t)), device=args.device)
        before = model.velocity.base.fields(x, t.astype(float))[:, :3]
        after = model.velocity(xt).cpu().numpy()
        exported[dataset+"_xyz"] = x
        exported[dataset+"_base"] = before
        exported[dataset+"_U"] = after
        def error(u, mask=slice(None)):
            return float(100*np.linalg.norm((u-target)[mask])/np.linalg.norm(target[mask]))
        results[dataset] = dict(base_U_pct=error(before), corrected_U_pct=error(after),
                                correction_rms_m_s=float(np.sqrt(((after-before)**2).sum(1).mean())))
        depth = model.velocity.base.anchor.wall.depths(x)
        estimates = dict(base=before, corrected=after)
        if viscous is not None:
            dv = np.asarray(viscous(x, depth, t))
            estimates.update(viscous=before+dv, additive=after+dv, equal_mix=.5*(before+dv+after))
            results[dataset]["viscous_U_pct"] = error(before+dv)
            results[dataset]["additive_U_pct"] = error(after+dv)
            results[dataset]["half_mix_U_pct"] = error(.5*(before+dv+after))
        bands = {}
        for lo, hi in zip((0, 25, 50, 100, 200, 500), (25, 50, 100, 200, 500, np.inf)):
            chosen = (depth*1e6 >= lo) & (depth*1e6 < hi)
            if chosen.any():
                bands[str(lo)] = dict(n=int(chosen.sum()), **{k:error(v, chosen) for k,v in estimates.items()})
        results[dataset]["bands_um_lower"] = bands
    with args.output.open("x") as f:
        json.dump(dict(checkpoint=digest(args.checkpoint), step=state["step"], result=results), f, indent=2)
    if args.export is not None:
        with args.export.open("xb") as f:
            np.savez_compressed(f, **exported, sha=digest(args.checkpoint), frame=415)
    print(json.dumps(results), flush=True)


@torch.inference_mode()
def audit(args):
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = load_model(args.checkpoint, args.device)
    cfg = state["config"]
    suite = "midpoint" if len(cfg["frames"]) == 2 else "three"
    report = dict(step=state["step"], checkpoint=digest(args.checkpoint), anchors=[], boundary={})
    for frame in cfg["frames"]:
        for pop in ("projected", "native"):
            path = SERIES/f"data/{suite}/dev_{pop}_{frame}.npz"
            if not path.is_file():
                continue
            with np.load(path, allow_pickle=False) as z:
                xyz, truth = z["xyz"].astype("f4"), np.column_stack((z["U"], z["p"]))
            t = np.full(len(xyz), frame/100, dtype="f4")
            xt = torch.as_tensor(np.column_stack((xyz, t)), device=args.device)
            y = model(xt).cpu().numpy()
            base = model.velocity.base.fields(xyz, t.astype(float))[:, :3]
            report["anchors"].append(dict(frame=frame, population=pop,
                correction_absmax_m_s=float(np.abs(y[:, :3]-base).max()),
                U_pct=float(100*np.linalg.norm(y[:, :3]-truth[:, :3])/np.linalg.norm(truth[:, :3])),
                p_pct=float(100*np.linalg.norm(y[:, 3]-truth[:, 3])/np.linalg.norm(truth[:, 3]))))
    rng = np.random.default_rng(SEED+19)
    inlet = ContinuousInletProfile(INLET)
    with np.load(SERIES/"data/geometry.npz", allow_pickle=False) as g:
        for part in ("wall", "inlet", "outlet"):
            pos = g[part+"_xyz"]
            xyz = pos[rng.choice(len(pos), 512, replace=False)].astype("f4")
            t = draw_times(len(xyz), rng)
            xt = torch.as_tensor(np.column_stack((xyz, t)), device=args.device)
            y = model(xt).cpu().numpy()
            before = model.velocity.base.fields(xyz, t.astype(float))[:, :3]
            row = dict(correction_rms_m_s=float(np.sqrt(((y[:, :3]-before)**2).sum(1).mean())))
            if part == "wall":
                row["speed_rms_m_s"] = float(np.sqrt((y[:, :3]**2).sum(1).mean()))
            elif part == "inlet":
                ref = inlet.velocity_np(xyz[:, 0], xyz[:, 1], t)
                row["inlet_velocity_rms_m_s"] = float(np.sqrt(((y[:, :3]-ref)**2).sum(1).mean()))
            else:
                row["outlet_pressure_rms_m2_s2"] = float(np.sqrt((y[:, 3]**2).mean()))
            report["boundary"][part] = row
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    cache = sub.add_parser("build")
    cache.add_argument("--velocity", type=Path, required=True)
    cache.add_argument("--pressure", type=Path, required=True)
    cache.add_argument("--pressure-loader", help="Provider with prepare(xyz,depth) and eval_prepared(prepared,t)")
    cache.add_argument("--output", type=Path, required=True)
    cache.add_argument("--train-sites", type=int, default=1536)
    cache.add_argument("--validation-sites", type=int, default=384)
    cache.add_argument("--repeats", type=int, default=5)
    cache.add_argument("--defect", action="store_true", help="Cache differences of the anchor corrections")
    cache.add_argument("--other-velocity", type=Path, help="Companion coarser internal trajectory for intergrid extrapolation")
    cache.add_argument("--observed-grid", action="store_true", help="Calibrate resolution response with true allowed terminal observations before anchoring")
    q = sub.add_parser("flux")
    q.add_argument("--cache", type=Path, required=True)
    q.add_argument("--output", type=Path, required=True)
    rep = sub.add_parser("repressure")
    rep.add_argument("--cache", type=Path, required=True)
    rep.add_argument("--pressure", type=Path, required=True)
    rep.add_argument("--pressure-loader", required=True)
    rep.add_argument("--output", type=Path, required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--cache", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--width", type=int, default=64)
    fit.add_argument("--batch-size", type=int, default=128)
    fit.add_argument("--steps", type=int, default=1200)
    fit.add_argument("--lr", type=float, default=.0008)
    fit.add_argument("--architecture", choices=("free", "defect", "intergrid", "observed_grid", "observed_shear"), default="free")
    fit.add_argument("--bridge", choices=("power", "transit"), default="power")
    fit.add_argument("--div-weight", type=float, default=.35)
    fit.add_argument("--trust", type=float, default=.012)
    fit.add_argument("--flux", type=Path)
    fit.add_argument("--flux-weight", type=float, default=.8)
    fit.add_argument("--observed-weight", type=float, default=2.)
    fit.add_argument("--warmup", type=int, default=400)
    fit.add_argument("--resume", action="store_true")
    fit.add_argument("--device", default="cuda")
    test = sub.add_parser("midpoint")
    test.add_argument("--checkpoint", type=Path, required=True)
    test.add_argument("--device", default="cpu")
    test.add_argument("--output", type=Path, required=True)
    test.add_argument("--export", type=Path, help="Export eligible 4.15 development predictions in verified point order")
    test.add_argument("--viscous-slopes", type=Path)
    test.add_argument("--viscous-checkpoint", type=Path)
    known = sub.add_parser("audit")
    known.add_argument("--checkpoint", type=Path, required=True)
    known.add_argument("--device", default="cpu")
    known.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(2):
        {"build": build, "flux": build_flux, "repressure": repressure,
         "train": train, "midpoint": midpoint, "audit": audit}[args.action](args)
