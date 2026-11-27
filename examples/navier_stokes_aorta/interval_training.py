"""Wall-corrected, pressure-parameterized PINN on the fixed 4.10-4.20 s interval.

Physical interface: load_model(checkpoint, device)(xyzt) -> (u,v,w,p/rho).
The endpoint-only diagnostic has an independent initialization and spatial fit.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from torch import nn

from .efficient_reduced import Spatial, Wall, pressure_weights
from .efficient_warm import REPO, sha256

RUN_ROOT = REPO / "artifacts/aorta_20261119"
NU = 3.365e-6
DT = 0.00015
SEED = 191126
FRAME_IDS = {"three": (410, 415, 420), "two": (410, 420)}
# Only the rejection filter consumes this list. Interior times are continuous
# uniform draws independent of the output cadence and of the spatial samples.
EXCLUDE = {k: np.array([f / 100 for f in range(410, 421) if f not in v], "f4")
           for k, v in FRAME_IDS.items()}


def cpu(v):
    return torch.as_tensor(np.ascontiguousarray(v), device="cpu")


def atomic_save(payload, file):
    temporary = file.with_suffix(file.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(file)


def load_fit(directory, name, frames):
    first_ids = first_xyz = None
    values = []
    for frame in frames:
        with np.load(directory / f"{name}_{frame}.npz") as a:
            if not np.all(a["frame_id"] == frame):
                raise ValueError(f"Incorrect frame_id for {name} {frame}")
            ids, xyz, u = a["point_id"], a["xyz"], a["U"]
            if first_ids is None:
                first_ids, first_xyz = ids, xyz
            if not (np.array_equal(first_ids, ids) and np.array_equal(first_xyz, xyz)):
                raise ValueError(f"Temporal basis requires identical ordered {name} points")
            if len(np.unique(ids)) != len(ids) or not all(np.isfinite(a[k]).all() for k in ("xyz","U","p")):
                raise ValueError(f"Invalid observations for {name} {frame}")
            values.append(np.column_stack((u, a["p"])))
    return first_xyz.astype("f4"), np.stack(values, axis=1).astype("f4")



class SparseAnchors:
    """Locally quadratic anchor fields and smoothed SI acceleration estimates."""
    def __init__(self, params):
        self.spatial = Spatial.restore({k: v.numpy() for k, v in params.items()}, "")
        v = self.spatial.values.reshape(len(self.spatial.xyz), -1, 4)
        coef = self.spatial.coefficients.reshape(len(v), 9, -1, 4)
        grad = coef[:, :3] / self.spatial.radius[:, None, None, None]
        lap = 2 * coef[:, 3:6].sum(1) / self.spatial.radius[:, None, None]**2
        pgrad = grad[..., 3].transpose(0, 2, 1)
        nonpressure = NU * lap[..., :3] - np.einsum("ntj,njtc->ntc", v[..., :3], grad[..., :3])
        self.derivs = np.concatenate((pgrad, nonpressure), axis=2)

    def pos(self, xyz):
        fields = self.spatial.eval(xyz).reshape(len(xyz), -1, 4)
        dist, idx = self.spatial.tree.query(xyz, k=12)
        weights = np.exp(-2 * (dist/np.maximum(dist[:, -1:],1e-9))**2)
        weights /= weights.sum(1, keepdims=True)
        deriv = np.einsum("nk,nktc->ntc", weights, self.derivs[idx])
        return fields, deriv[..., :3], deriv[..., 3:]


class IntervalFlow(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.anchors = tuple(i / 100 for i in base["frames"])
        self.pressure = base["pressure"]
        self.wall = Wall(base["vertices"].numpy(), base["faces"].numpy())
        self.native_tree = cKDTree(base["shear_xyz"].numpy())
        self.shear = base["shear"].numpy()
        self.table = base["table"].numpy()
        if base.get("dense") is not None:
            from .interval_dense_spatial import restore
            self.spatial = restore(base["dense"])
        else:
            self.spatial = SparseAnchors(base["spatial"])
        self.register_buffer("knots", cpu(self.table[:, 0]).double())
        self.register_buffer("speeds", cpu(self.table[:, 1]).double())
        # The signed inlet waveform is specified externally. Use the derivative
        # of the just-completed interval at a tabulated knot, like the CFD input.
        matrix = pressure_weights(np.array(self.anchors), self.table)
        if len(self.anchors) == 2:
            matrix = matrix[:, [0, 2]]
        self.register_buffer("inverse", cpu(np.linalg.inv(matrix)).double())
        ts, q = self.table.T
        # Antiderivative of q|q|: within each linear segment use |q|^3/(3 q').
        q_int = np.zeros_like(ts)
        for j, dt in enumerate(np.diff(ts)):
            dq = (q[j+1] - q[j]) / dt
            area = ((abs(q[j+1])**3 - abs(q[j])**3)/(3*dq)
                    if abs(dq) > 1e-12 else dt*q[j]*abs(q[j]))
            q_int[j+1] = q_int[j] + area
        self.register_buffer("q_int", cpu(q_int).double())
        ix = np.searchsorted(ts, self.anchors)
        primitives = np.stack((ts-ts[0], q_int, q-q[0]), axis=1)[ix]
        if len(self.anchors) == 2:
            primitives = primitives[:, [0,2]]
        self.register_buffer("anchor_integrals", cpu(primitives @ np.linalg.inv(matrix)).double())
        self.register_buffer("xyz_origin", base["xyz_origin"])
        self.register_buffer("xyz_scale", base["xyz_scale"])
        # The z-component of inlet velocity has the sign of speeds.
        self.register_buffer("frequencies", torch.randn(3, 24) * torch.linspace(.5, 4., 24))
        self.correction = nn.Sequential(nn.Linear(56, 64), nn.SiLU(), nn.Linear(64, 64),
                                        nn.SiLU(), nn.Linear(64, 6))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.cache = OrderedDict()

    def time_weights(self, t):
        tau = ((t - self.anchors[0]) / (self.anchors[-1] - self.anchors[0])).clamp(0, 1)
        if len(self.anchors) == 3:
            q = (1 - 2 * tau).clamp_min(0)
            r = (2 * tau - 1).clamp_min(0)
            linear = torch.stack((q, 1 - q - r, r), 1)
        else:
            linear = torch.stack((1 - tau, tau), 1)
        # Snap float32 roundoff only at knots in the independent inlet table.
        tf = t.double()
        rounded = (tf * 100).round() / 100
        tf = torch.where((rounded - tf).abs() < 3e-7, rounded, tf)
        i = (torch.searchsorted(self.knots, tf.contiguous()) - 1).clamp(0, len(self.knots) - 2)
        dq = (self.speeds[i + 1] - self.speeds[i]) / (self.knots[i + 1] - self.knots[i])
        speed = self.speeds[i] + (tf - self.knots[i]) * dq
        terms = [torch.ones_like(tf), dq]
        if len(self.anchors) == 3:
            terms.insert(1, speed * speed.abs())
        basis = (torch.stack(terms, 1) @ self.inverse).float()
        duration = tf - self.knots[i]
        safe_dq = torch.where(dq.abs() > 1e-12, dq, 1.)
        q_int = self.q_int[i] + torch.where(dq.abs() > 1e-12,
            (speed.abs().pow(3) - self.speeds[i].abs().pow(3)) / (3*safe_dq),
            duration*speed*speed.abs())
        prim = [tf - self.knots[0], speed - self.speeds[0]]
        if len(self.anchors) == 3:
            prim.insert(1, q_int)
        # Integral from segment start minus its endpoint chord; vanishes at all
        # observations, and differentiates to the instantaneous force minus mean.
        bridge = (torch.stack(prim,1) @ self.inverse - linear.double() @ self.anchor_integrals).float()
        return tau, linear, basis, speed.float(), bridge

    @torch.no_grad()
    def properties(self, xyz_np):
        """Fixed spatial part at arbitrary coordinates, without any time queries to CFD."""
        xyz_np = np.asarray(xyz_np, dtype="f4")
        dev = self.xyz_origin.device
        d = self.wall.depths(xyz_np)
        n, nframes = len(d), len(self.anchors)
        native = np.zeros((n, nframes, 3), dtype="f4")
        near = d < .0009
        if near.any():
            depth = d[near]
            features = np.column_stack((xyz_np[near] * 1000, 1.7 * np.log1p(depth / .00005)))
            dist, ids = self.native_tree.query(features, k=16)
            r = dist / np.maximum(dist[:, -1:], 1e-12)
            w = (1 - r)**4 * (1 + 4*r) / (.15**2 + dist**2)
            w /= np.maximum(w.sum(1, keepdims=True), 1e-20)
            ext = np.maximum(depth - .0005, 0)
            effective_depth = depth - ext + .00025*np.tanh(ext/.00025)
            native[near] = np.einsum("ij,ijtc,i->itc", w, self.shear[ids], effective_depth)
        fields, gp, anf = self.spatial.pos(xyz_np)
        arr = np.column_stack((xyz_np, d, fields.reshape(n, -1), native.reshape(n, -1),
                               gp.reshape(n, -1), anf.reshape(n, -1))).astype("f4")
        return torch.from_numpy(arr).to(dev)

    def fields(self, prop, t):
        n, k = len(t), len(self.anchors)
        xyz, d = prop[:, :3], prop[:, 3]
        anchor = prop[:, 4:4+4*k].reshape(n, k, 4)
        native = prop[:, 4+4*k:4+7*k].reshape(n, k, 3)
        gp = prop[:, 4+7*k:4+10*k].reshape(n, k, 3)
        anf = prop[:, 4+10*k:].reshape(n, k, 3)
        tau, weights, pres, _, p_int = self.time_weights(t)
        linear = (weights[:, :, None] * anchor).sum(1)
        # Integrate the anchor NS force and remove the straight chord of its
        # time integral. Linear interpolation of the nonpressure acceleration
        # gives the cubic-Hermite bridge when endpoint derivatives agree.
        seg = (tau*(k-1)).floor().long().clamp(0, k-2)
        s = (tau*(k-1) - seg).clamp(0,1)
        ix = torch.arange(n, device=t.device)
        dt = (self.anchors[-1] - self.anchors[0]) / (k-1)
        coeff = -.5*dt*s*(1-s)
        if self.pressure == "direct":
            pressure_force = coeff[:, None] * (gp[ix,seg] - gp[ix,seg+1])
        else:
            pressure_force = -(p_int[:, :, None] * gp).sum(1)
        bridge = pressure_force + coeff[:,None]*(anf[ix,seg+1] - anf[ix,seg])
        cap = .12 + .85 * (weights * anchor[:, :, :3].norm(dim=2)).sum(1)
        bridge = cap[:,None] * torch.tanh(bridge/cap[:,None])
        if not self.base["bridge"]:
            bridge = torch.zeros_like(bridge)
        raw = linear[:, :3] + bridge
        # Keep the no-slip wall exact while joining the fitted native shear to
        # the volume modes between 0.4 and 0.9 mm.
        lower, upper = (.000060, .000200) if self.base.get("anchor_preserving") else (.0004, .0009)
        outer = ((d - lower) / (upper - lower)).clamp(0, 1)
        outer = outer**3 * (10 + outer * (-15 + 6 * outer))
        g = -torch.expm1(-(d / .00022).square())
        near = (native * weights[:, :, None]).sum(1) + g[:, None] * bridge
        u = torch.lerp(near, raw, outer[:, None])
        p = linear[:, 3] if self.pressure == "direct" else (pres * anchor[:, :, 3]).sum(1)
        norm_xyz = (xyz - self.xyz_origin) / self.xyz_scale
        phase = norm_xyz @ self.frequencies
        time = tau * 2 - 1
        features = torch.cat((norm_xyz, phase.sin(), phase.cos(), time[:, None],
                              (time*time)[:, None], torch.tanh(d[:, None]/.00025),
                              torch.tanh(d[:, None]/.001), torch.tanh(d[:, None]/.004)), 1)
        corr = self.correction(features).tanh()
        slip = torch.tanh(d / .00012)
        layer = (.15 * slip * torch.exp(-d / .0008))[:, None] * corr[:, :3]
        # A bounded global U correction is free only between observed times.
        envelope = (torch.sin(torch.pi*(k-1)*tau)).square()
        if self.base.get("anchor_preserving"):
            layer = layer * envelope[:, None]
        bulk = (.18 * slip * envelope)[:, None] * corr[:, 3:]
        return torch.cat((u + layer + bulk, p[:, None]), 1)

    def forward(self, xyzt):
        a = np.ascontiguousarray(xyzt[:, :3].detach().cpu().numpy())
        key = (str(xyzt.device), a.shape, hashlib.blake2b(a, digest_size=16).digest())
        if key not in self.cache:
            self.cache[key] = self.properties(a)
            if len(self.cache) > 32:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.fields(self.cache[key], xyzt[:, 3])


def load_model(checkpoint, device="cpu"):
    item = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if item["format"] != "aorta_interval_clean_v1":
        raise ValueError("Unexpected checkpoint format")
    model = IntervalFlow(item["base"])
    model.frequencies.copy_(item["frequencies"])
    model.correction.load_state_dict(item["correction"])
    return model.to(device).eval()


def make_base(frames, mode, geom, projected, native, directory, dense):
    xyz, values = projected
    nxyz, nvalues = native
    with np.load(directory / f"native_{frames[0]}.npz") as pack:
        d = pack["distance_m"].reshape(-1)
    if not np.all(d > 0):
        raise ValueError("Nonpositive native layer distances")
    table = np.column_stack((geom["inlet_times_s"], geom["inlet_speed"])).astype("f8")
    table = table[(table[:, 0] >= 4.085) & (table[:, 0] <= 4.215)]
    # Archive times may be float32. Restore the exactly equispaced input knots.
    if not np.allclose(table[:, 0], np.round(table[:, 0], 2), atol=3e-7, rtol=0):
        raise ValueError("Unexpected inlet table spacing")
    table[:, 0] = np.round(table[:, 0], 2)
    if min(table[:, 0]) > 4.09 or max(table[:, 0]) < 4.2:
        raise ValueError("Inlet table does not span the required precedessor knot")
    faces = np.asarray(geom["wall_faces"]).reshape(-1, 3)
    faces = np.column_stack((np.full(len(faces), 3, np.int32), faces)).ravel()
    base = dict(frames=list(frames), pressure=mode, vertices=cpu(geom["wall_vertices"].astype("f4")),
                faces=cpu(faces), shear_xyz=cpu(np.column_stack((nxyz * 1000, 1.7 * np.log1p(d/.00005)))),
                shear=cpu(nvalues[:, :, :3]/d[:, None, None]), table=cpu(table),
                xyz_origin=cpu(xyz.mean(0)), xyz_scale=cpu(xyz.std(0).clip(.005)))
    if dense is not None:
        from .interval_dense_spatial import fit
        base["dense"] = fit(dense, frames, base)
    else:
        sp = Spatial.fit(xyz, values.reshape(len(values), -1))
        base["spatial"] = {k: cpu(v) for k, v in sp.dump("").items()}
    return base


def safe_times(rng, n, frames, stencil=False):
    offsets = np.array([0., DT, -DT] if stencil else [0.], dtype="f4")
    forbidden = EXCLUDE[frames]
    def sample(k):
        return rng.uniform(4.1 + max(offsets), 4.2 - max(offsets), k).astype("f4")
    result = sample(n)
    while True:
        # Reject float32 aliases and values inside one ULP of excluded stamps,
        # for centre and temporal stencil arms. Also keep every arm in interval.
        points = result[:, None] + offsets
        bad = ((abs(points[:, :, None] - forbidden) <= 5e-7).any(axis=(1, 2))
               | (points < np.float32(4.1)).any(1) | (points > np.float32(4.2)).any(1))
        if not bad.any():
            return result
        result[bad] = sample(int(bad.sum()))


def stage_sites(model, xy):
    return torch.cat([model.properties(b) for b in np.array_split(xy, max(1, (len(xy)+2047)//2048))])


def make_sites(model, geom, projected, native, seed, safety):
    rng = np.random.default_rng(seed)
    outlet = geom["outlet_xyz"]
    blocks, saved = {}, {}
    for region in ("bulk", "layer"):
        sites = geom[f"{region}_xyz"].astype("f4")
        sampled = rng.choice(len(sites), min(3072, len(sites)), replace=False)
        xyz = sites[sampled]
        # Exact 4.10 native volume membership of the centre and all six
        # float32 spatial arms was checked before fitting. Thin concavities
        # are not reliably excluded by wall/cap distances alone.
        h = safety[region + "_h_m"][sampled].astype("f4")
        keep = safety[region + "_valid"][sampled] & (h >= .000002)
        xyz, h, sampled = xyz[keep], h[keep], sampled[keep]
        if len(h) < 128:
            raise ValueError(f"Too few {region} sites with safe FD clearance")
        # Order [centre, +x,+y,+z, -x,-y,-z]. Two time arms reuse the centre.
        offset = np.eye(3, dtype="f4")[None, :, :] * h[:, None, None]
        stencil = np.concatenate((xyz[:, None], xyz[:, None] + offset, xyz[:, None] - offset), 1)
        prop = stage_sites(model, stencil.reshape(-1, 3)).reshape(len(xyz), 7, -1)
        blocks[region] = (prop, torch.as_tensor(h, device=model.xyz_origin.device))
        saved[region + "_id"], saved[region + "_h_m"] = sampled, h
    for name, xyz in (("proj", projected[0]), ("native", native[0]), ("inlet", geom["inlet_xyz"]),
                      ("wall", geom["wall_xyz"]), ("outlet", outlet)):
        if name in ("inlet", "wall", "outlet"):
            ids = rng.choice(len(xyz), min(len(xyz), 4096), replace=False)
            saved[name + "_id"] = ids
            xyz = xyz[ids]
        blocks[name] = stage_sites(model, xyz.astype("f4"))
    return blocks, saved


def run(args):
    start = perf_counter()
    if (args.anchor_preserving or args.smooth_force) and args.dense is None:
        raise ValueError("The selected anchor/force mode requires a dense pack")
    if not 1 <= args.until <= args.steps:
        raise ValueError("Require 1 <= until <= steps")
    np.seterr(invalid="raise")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    frames = FRAME_IDS[args.frames]
    directory = args.data / args.frames
    geometry_path = args.data / "geometry.npz"
    files = [directory / f"{loc}_{f}.npz" for loc in ("projected", "native") for f in frames]
    safety_file = args.data / "stencil_mask.npz"
    sources = files + [geometry_path, safety_file]
    if args.dense:
        sources += [args.dense / f"native_{f}.npz" for f in frames]
    archive = {str(p.resolve()): sha256(p) for p in sources}
    proj, native = (load_fit(directory, name, frames) for name in ("projected", "native"))
    with np.load(geometry_path) as source:
        geom = {k: source[k] for k in source.files}
    out = args.output
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    cfg = dict(frames=args.frames, frame_ids=list(frames), pressure=args.pressure, variant=args.variant,
               dense_directory=str(args.dense.resolve()) if args.dense else None,
               bridge=args.bridge, anchor_preserving=args.anchor_preserving,
               smooth_force=args.smooth_force, seed=args.seed, planned_steps=args.steps, device=args.device, data_fingerprint=archive,
               learning_rate=0.0012, pde_each_step=128, pde_layer={"wall":64, "bulk":8}[args.variant],
               spatial_fd_max_m=.000075, temporal_fd_s=DT, projected_batch=256, native_batch=192,
               wall_batch=64, inlet_batch=64, outlet_batch=32,
               loss_weights=dict(projected=1., native=2., wall=2., inlet=.5,
                                 bulk_momentum=1./30**2, bulk_div=1./120**2,
                                 layer_momentum=.1/160**2, layer_div=.1/300**2),
               hypothesis="Fit anchor fields from scratch; integrate closure from their NS acceleration, then correct the wall layer and interval momentum",
               code_sha256=sha256(Path(__file__).resolve()))
    if args.resume:
        previous = json.loads((out / "config.json").read_text(encoding="utf-8"))
        if any(cfg[k] != previous[k] for k in cfg if k != "data_fingerprint"):
            raise ValueError("Cannot resume with changed run settings or code")
        if any(previous["data_fingerprint"].get(k) != v for k, v in archive.items()):
            raise ValueError("Isolated input pack changed")
        model = load_model(out / "initial.pt", args.device)
    else:
        base = make_base(frames, args.pressure, geom, proj, native, directory, args.dense)
        base["bridge"] = args.bridge
        base["anchor_preserving"] = args.anchor_preserving
        if args.smooth_force:
            base["dense"]["smooth_force"] = True
        model = IntervalFlow(base).to(args.device)
        (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    def checkpoint():
        return dict(format="aorta_interval_clean_v1", base=model.base, frequencies=model.frequencies.detach().cpu(),
                    correction={k:v.detach().cpu() for k,v in model.correction.state_dict().items()})
    if not args.resume:
        atomic_save(checkpoint(), out / "initial.pt")
    with np.load(safety_file, allow_pickle=False) as safety:
        sites, pool = make_sites(model, geom, proj, native, args.seed, safety)
    if not args.resume:
        np.savez_compressed(out / "reserves.npz", **pool)
    else:
        with np.load(out / "reserves.npz") as saved:
            for k, v in pool.items():
                np.testing.assert_array_equal(saved[k], v)
    device = args.device
    truth = {k: torch.from_numpy(v[1]).to(device) for k, v in (("proj", proj), ("native", native))}
    axial_shape = torch.as_tensor(geom["inlet_shape"].reshape(-1)[pool["inlet_id"]], dtype=torch.float32, device=device)
    anchors = torch.tensor(model.anchors, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.correction.parameters(), lr=cfg["learning_rate"])
    begin, history, elapsed = 0, [], 0.
    if args.resume:
        saved = torch.load(out / "resume.pt", weights_only=True, map_location=device)
        model.correction.load_state_dict(saved["correction"])
        optimizer.load_state_dict(saved["optimizer"])
        begin, history, elapsed = saved["step"], saved["history"], saved["training_s"]
        if args.until <= begin:
            raise ValueError("Resume target must exceed the saved step")
    print(f"Ready: {len(sites['bulk'][0])} bulk, {len(sites['layer'][0])} layer. Starting {begin}->{args.until}", flush=True)
    prepared = perf_counter()
    window, journal = [], {}
    def record(name, arr):
        journal.setdefault(name, []).append(arr)
        return torch.from_numpy(arr).to(device)
    def indices(name, n, length):
        return record(name, rng.integers(length, size=n, dtype=np.int32)).long()
    term_names = ["loss", "U_proj_scaled", "U_native_scaled", "wall_scaled", "inlet_scaled",
                  "p_outlet_MSE", "mom_bulk_MSE", "div_bulk_MSE", "mom_layer_MSE", "div_layer_MSE"]
    for step in range(begin+1, args.until+1):
        rng = np.random.default_rng(np.random.SeedSequence([args.seed, step]))
        layer_n = cfg["pde_layer"]
        props, scales = [], []
        for loc, n in (("bulk", 128-layer_n), ("layer", layer_n)):
            p, h = sites[loc]
            rows = indices(loc, n, len(p))
            props.append(p[rows])
            scales.append(h[rows])
        st, h = torch.cat(props), torch.cat(scales)
        t = record("pde_times", safe_times(rng, 128, args.frames, stencil=True))
        arms = torch.cat((st, st[:, :1], st[:, :1]), dim=1)
        ts = torch.cat((t[:, None].expand(-1, 7), (t+DT)[:, None], (t-DT)[:, None]), 1)
        pp, tt = [arms.flatten(0, 1)], [ts.flatten()]
        targets = []
        for loc, n in (("proj", 256), ("native", 192)):
            rows = indices(loc, n, len(sites[loc]))
            fi = indices(loc+"_frame", n, len(anchors))
            pp.append(sites[loc][rows])
            tt.append(anchors[fi])
            targets.append(truth[loc][rows, fi, :3])
        for loc, n in (("wall", 64), ("inlet", 64), ("outlet", 32)):
            rows = indices(loc, n, len(sites[loc]))
            pp.append(sites[loc][rows])
            bt = record(loc+"_times", safe_times(rng, n, args.frames))
            tt.append(bt)
            if loc == "inlet":
                inlet_u = model.time_weights(bt)[3] * axial_shape[rows]
        pred = model.fields(torch.cat(pp), torch.cat(tt)).split([len(p) for p in pp])
        fields = pred[0].reshape(128, 9, 4)
        center, pos, neg = fields[:, 0], fields[:, 1:4], fields[:, 4:7]
        grad = (pos - neg) / (2*h[:, None, None])
        lap = ((pos[:, :, :3] - center[:, None, :3]) + (neg[:, :, :3] - center[:, None, :3])).sum(1) / h[:, None]**2
        ut = (fields[:, 7, :3] - fields[:, 8, :3]) / (2*DT)
        mom = ut + (center[:, :3, None]*grad[:, :, :3]).sum(1) + grad[:, :, 3] - NU*lap
        div = grad[:, :, :3].diagonal(dim1=1, dim2=2).sum(1)
        n = 128-layer_n
        mb, ml = mom[:n].square().mean(), mom[n:].square().mean()
        db, dl = div[:n].square().mean(), div[n:].square().mean()
        lu, ln = [((f[:, :3] - y)/.30).square().mean() for f, y in zip(pred[1:3], targets)]
        lw = (pred[3][:, :3]/.30).square().mean()
        inlet_target = torch.zeros_like(pred[4][:, :3])
        inlet_target[:, 2] = inlet_u
        li = ((pred[4][:, :3] - inlet_target)/.30).square().mean()
        op = pred[5][:, 3].square().mean()
        loss = lu + 2*ln + 2*lw + .5*li + mb/30**2 + db/120**2 + .1*(ml/160**2 + dl/300**2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.correction.parameters(), 1.)
        optimizer.step()
        window.append(torch.stack((loss,lu,ln,lw,li,op,mb,db,ml,dl)).detach())
        if step % 120 == 0 or step == args.until:
            average = torch.stack(window).mean(0).cpu().tolist()
            if not np.isfinite(average).all():
                raise FloatingPointError(f"Nonfinite diagnostics at {step}")
            history.append(dict(step=step, **dict(zip(term_names, average))))
            start_step = step-len(window)+1
            window.clear()
            batch_file = out / f"batches_{start_step:06d}_{step:06d}.npz"
            np.savez_compressed(batch_file, **{k:np.stack(v) for k,v in journal.items()})
            journal.clear()
            live = elapsed + perf_counter() - prepared
            atomic_save(dict(step=step, optimizer=optimizer.state_dict(), correction=model.correction.state_dict(),
                             training_s=live, history=history), out/"resume.pt")
            print(f"{step}/{args.steps} mean objective {average[0]:.5g}, optimizer+journal {live:.2f}s", flush=True)
    atomic_save(checkpoint(), out/"model.pt")
    summary = dict(steps=args.until, training_s=elapsed+perf_counter()-prepared, preparation_s_this_invocation=prepared-start,
                   end_to_end_s_this_invocation=perf_counter()-start, history=history,
                   model_sha256=sha256(out/"model.pt"), initial_sha256=sha256(out/"initial.pt"),
                   gpu=torch.cuda.get_device_name(device) if torch.device(device).type=="cuda" else None)
    (out / "fit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for filename in ("model.pt", "fit.json", "config.json"):
        file = out / filename
        snapshot = file.with_name(f"{file.stem}_{args.until:06d}{file.suffix}")
        if snapshot.exists():
            raise FileExistsError(f"Preserving previous stage {snapshot}")
        shutil.copyfile(file, snapshot)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=RUN_ROOT/"data")
    p.add_argument("--bridge", action=argparse.BooleanOptionalAction, default=True,
                   help="Use the integrated endpoint NS force for the initial temporal trajectory")
    p.add_argument("--anchor-preserving", action="store_true",
                   help="Narrow the near-wall blend and pin learned corrections at the anchors")
    p.add_argument("--smooth-force", action="store_true", help="Spatially smooth the dense anchor accelerations")
    p.add_argument("--dense", type=Path, help="Optional enlarged isolated native anchor pack")
    p.add_argument("--frames", choices=FRAME_IDS, default="three")
    p.add_argument("--variant", choices=("bulk", "wall"), default="wall")
    p.add_argument("--pressure", choices=("direct", "prescribed"), default="prescribed")
    p.add_argument("--steps", type=int, default=3600, help="Declared maximum budget, fixed across staged resumes")
    p.add_argument("--until", type=int, help="Stop and save after this absolute step")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.until = args.steps if args.until is None else args.until
    with threadpool_limits(limits=2):
        run(args)


if __name__ == "__main__":
    main()
