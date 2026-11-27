"""Fit a small spatial correction to the 50,000-step, continuous-inlet PINN.

All external coordinates and outputs are in SI units. Only the three known CFD
frames enter fitting. The frozen velocity retains its learned nonlinear temporal
trajectory. A distance-scaled, local approximation of wall shear supplies the
missing near-wall amplitudes. Pressure uses resistive and inertial inlet terms.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from multipinn.neural_network import FFNN
from .dataset_indices import load_index_splits, time_key
from .inlet_profile import read_transport_properties
from .wall_velocity_data import LABEL_FILE, LABEL_SHA256, verify_file


REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
DATA = ROOT / "data/Aorta_ryzhov_01_refined"
RAW = ROOT / "data/Aorta_ryzhov_01_refined_raw"
SOURCE = ROOT / "results/grey/FFNN_Constant_[4.1,4.2]_continuous_inlet_raw"
OUTPUT = REPO / "artifacts/efficient_warm"
ANCHORS = (4.10, 4.15, 4.20)
SOURCE_EPOCH = 50000
SEED = 20261118


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def cpu_tree_indices(tree, query, k):
    indices = tree.query(query.detach().cpu().numpy(), k=k, workers=2)[1]
    return torch.as_tensor(indices, device=query.device)


def wall_distance(xyz, triangles):
    """Unsigned point-to-triangle distance, with a nearest-edge fallback."""
    # Millimetres keep dot products well conditioned even for float32 input.
    p = (xyz[:, None, :] - triangles[:, :, 0, :]) * 1000
    b = (triangles[:, :, 1, :] - triangles[:, :, 0, :]) * 1000
    c = (triangles[:, :, 2, :] - triangles[:, :, 0, :]) * 1000
    n = torch.linalg.cross(b, c)
    n2 = n.square().sum(-1).clamp_min(1e-20)
    s = (torch.linalg.cross(p, c) * n).sum(-1) / n2
    t = (torch.linalg.cross(b, p) * n).sum(-1) / n2
    plane_d2 = (p * n).sum(-1).square() / n2

    def segment(offset, edge):
        parameter = ((offset * edge).sum(-1) / edge.square().sum(-1).clamp_min(1e-15)).clamp(0, 1)
        return (offset - parameter.unsqueeze(-1) * edge).square().sum(-1)

    edge_d2 = torch.minimum(torch.minimum(segment(p, b), segment(p, c)), segment(p - b, c - b))
    minimum = torch.where((s >= 0) & (t >= 0) & (s + t <= 1), plane_d2, edge_d2).amin(1)
    return (minimum + 1e-20).sqrt() * 0.001


class VelocityCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        generator = torch.Generator().manual_seed(SEED)
        frequencies = torch.randn(4, 72, generator=generator)
        frequencies *= torch.linspace(1.0, 12.0, 72)
        self.register_buffer("frequencies", frequencies)
        self.net = nn.Sequential(nn.Linear(148, 128), nn.SiLU(), nn.Linear(128, 128),
                                 nn.SiLU(), nn.Linear(128, 9))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feature):
        phase = feature @ self.frequencies
        full = torch.cat((feature, phase.sin(), phase.cos()), dim=1)
        return self.net(full).reshape(-1, 3, 3)


class WarmFlow(nn.Module):
    def __init__(self, geometry, model_params):
        super().__init__()
        self.source = FFNN(**model_params)
        self.correction = VelocityCorrection()
        for key, value in geometry.items():
            self.register_buffer(key, value)
        self.model_params = model_params
        self.wall_tree = cKDTree(self.triangles.cpu().double().mean(1).numpy())
        self.shear_tree = cKDTree(self.native_features.cpu().double().numpy())

    def distance(self, xyz):
        indices = cpu_tree_indices(self.wall_tree, xyz, k=6)
        return wall_distance(xyz, self.triangles[indices])

    def spatial_feature(self, xyz, d):
        local_depth = d / (d + 0.001)
        return torch.cat(((xyz - self.xmean[:3]) / self.xstd[:3], local_depth[:, None]), dim=1)

    def pressure_weights(self, t):
        # At a CFD snapshot use the acceleration of the time interval just ended.
        # Snap only float-representation error at an inlet-table knot.
        position = (t - self.knots[0]) / (self.knots[-1] - self.knots[0]) * (len(self.knots) - 1)
        nearest = position.round()
        position = torch.where((position - nearest).abs() < 5e-5, nearest, position)
        index = (position.ceil().long() - 1).clamp(0, len(self.knots) - 2)
        a = (self.speed[index + 1] - self.speed[index]) / (self.knots[index + 1] - self.knots[index])
        q = self.speed[index] + (t - self.knots[index]) * a
        return torch.stack((torch.ones_like(t), q * q.abs(), a), 1) @ self.pressure_basis_inverse

    def source_physical(self, xyzt):
        return self.source((xyzt - self.xmean) / self.xstd) * self.ystd + self.ymean

    def native_velocities(self, xyz, d):
        query = torch.cat((xyz * 1000, (1.7 * torch.log1p(d / 0.00005))[:, None]), dim=1)
        ids = cpu_tree_indices(self.shear_tree, query, k=16)
        dist2 = (self.native_features[ids] - query[:, None, :]).square().sum(-1)
        radius = (dist2 / dist2[:, -1:].clamp_min(1e-12)).clamp_min(1e-14).sqrt().clamp_max(1)
        weight = (1 - radius).pow(4) * (1 + 4 * radius) / (0.15**2 + dist2)
        weight = weight / weight.sum(1, keepdim=True).clamp_min(1e-20)
        shear = (weight[:, :, None, None] * self.native_shear[ids]).sum(1)
        # The measured layer ends at 0.5 mm. Bound its extrapolation where it
        # overlaps the bulk correction.
        extrapolation = (d - 0.0005).clamp_min(0)
        effective_d = d - extrapolation + 0.00025 * torch.tanh(extrapolation / 0.00025)
        return effective_d[:, None, None] * shear

    def forward(self, xyzt):
        xyz, t = xyzt[:, :3], xyzt[:, 3]
        d = self.distance(xyz)
        anchor_xyz = xyz[:, None, :].expand(-1, 3, -1)
        anchor_t = self.anchors[None, :, None].expand(len(xyz), -1, -1)
        anchor_fields = self.source_physical(torch.cat((anchor_xyz, anchor_t), 2).reshape(-1, 4)).reshape(-1, 3, 4)
        current_u = self.source_physical(xyzt)[:, :3]
        l = (t - self.anchors[0]) / (self.anchors[1] - self.anchors[0])
        r = (t - self.anchors[1]) / (self.anchors[2] - self.anchors[1])
        left = (1 - l).clamp(0, 1)
        right = r.clamp(0, 1)
        w = torch.stack((left, 1 - left - right, right), 1)[:, :, None]
        bulk_delta = self.correction(self.spatial_feature(xyz, d)) * self.velocity_scale
        bulk = current_u + (w * bulk_delta).sum(1)
        mix = ((d - 0.0004) / 0.0005).clamp(0, 1)
        mix = mix.pow(3) * (10 - 15 * mix + 6 * mix.square())
        near = d < 0.0009
        if near.any():
            shear_u = self.native_velocities(xyz[near], d[near])
            anomaly = current_u[near] - (w[near] * anchor_fields[near, :, :3]).sum(1)
            gate = 1 - torch.exp(-(d[near] / 0.0002).square())
            wall = (w[near] * shear_u).sum(1) + gate[:, None] * anomaly
            bulk = bulk.index_add(0, torch.where(near)[0],
                                  (1 - mix[near, None]) * (wall - bulk[near]))
        pressure = (self.pressure_weights(t) * anchor_fields[:, :, 3]).sum(1, keepdim=True)
        return torch.cat((bulk, pressure), dim=1)


def load_model(checkpoint, device="cpu"):
    """Load an independent, self-contained, physical x,y,z,t -> u,v,w,p model."""
    stored = torch.load(checkpoint, weights_only=True, map_location="cpu")
    return warm_model_from_payload(stored, device)


def warm_model_from_payload(stored, device="cpu"):
    if stored["version"] != 1:
        raise ValueError("Unsupported warm-correction checkpoint version")
    model = WarmFlow(stored["geometry"], stored["model_params"])
    model.source.load_state_dict(stored["source_state"])
    model.correction.load_state_dict(stored["correction_state"])
    return model.to(device).eval()


def training_rows(point_scaler):
    import pyvista as pv

    observed = torch.load(SOURCE / "train_error_points_initial.pth", map_location="cpu", weights_only=True)
    points = (observed["points"] * point_scaler["std"] + point_scaler["mean"]).numpy()
    train, _, _ = load_index_splits(DATA)
    if not np.allclose(observed["known_times"], ANCHORS, atol=1e-8, rtol=0):
        raise ValueError("Unexpected training anchors")
    frame = np.abs(points[:, 3, None] - np.asarray(ANCHORS)[None]).argmin(1)
    if not np.allclose(points[:, 3], np.asarray(ANCHORS)[frame], atol=1e-6, rtol=0):
        raise ValueError("Unexpected supervised frame")
    ids = np.empty(len(points), dtype=np.int64)
    for i, t in enumerate(ANCHORS):
        cloud = pv.read(DATA / "data_inner" / f"field_{t:g}.vtp")
        allowed = train[time_key(t)].numpy()
        mask = frame == i
        dist, local = cKDTree(cloud.points[allowed]).query(points[mask, :3])
        ids[mask] = allowed[local]
        if dist.max() > 1e-7 or not np.allclose(observed["values"][mask, :3].numpy(),
                                                cloud.point_data["U"][ids[mask]], atol=2e-6):
            raise ValueError(f"Known velocity labels do not match training IDs for {t}")
    return torch.from_numpy(points), observed["values"][:, :3], torch.from_numpy(frame), ids


def geometry_and_source():
    import pyvista as pv
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(SOURCE / "used_config.yaml")
    model_params = dict(OmegaConf.to_container(cfg.model.params), input_dim=4, output_dim=4)
    scalers = [torch.load(DATA / "scalers" / Path(cfg.paths[key]).name, map_location="cpu", weights_only=True)
               for key in ("path_pnt_sc", "path_val_sc")]
    temporal, _, _, _ = read_transport_properties(DATA / "inlet/cont_param/transportProperties")
    use = (temporal[:, 0] > ANCHORS[0] - 0.015) & (temporal[:, 0] < ANCHORS[-1] + 0.005)
    knots, speed = temporal[use, 0], -temporal[use, 1]
    anchor_ids = [np.abs(knots - t).argmin() for t in ANCHORS]
    if not np.allclose(knots[anchor_ids], ANCHORS) or min(anchor_ids) == 0:
        raise ValueError("The inlet must cover each anchor and its preceding interval")
    acceleration = np.r_[np.nan, np.diff(speed) / np.diff(knots)]
    basis = np.stack((np.ones(3), (speed * np.abs(speed))[anchor_ids], acceleration[anchor_ids]), axis=1)
    wall = pv.read(RAW / "aortaWall/aortaWall_4.15.vtk").triangulate()
    faces = wall.faces.reshape(-1, 4)[:, 1:]
    path = DATA / "near_wall_c" / LABEL_FILE
    verify_file(path, LABEL_SHA256)
    with np.load(path, allow_pickle=False) as native:
        if not np.allclose(native["times"], ANCHORS, rtol=0, atol=1e-7):
            raise ValueError("Unexpected native training frames")
        xyz = native["points"]
        depth = native["distance_m"]
        native_features = np.column_stack((xyz * 1000, 1.7 * np.log1p(depth / 0.00005)))
        native_shear = np.moveaxis(native["U"] / depth[None, :, None], 0, 1)
        geometry = dict(anchors=ANCHORS, knots=knots, speed=speed, pressure_basis_inverse=np.linalg.inv(basis),
                        xmean=scalers[0]["mean"], xstd=scalers[0]["std"], ymean=scalers[1]["mean"],
                        ystd=scalers[1]["std"], velocity_scale=np.ones(3), triangles=wall.points[faces],
                        native_features=native_features, native_shear=native_shear)
        native_xyz = torch.from_numpy(xyz.copy())
        native_d = torch.from_numpy(depth.copy())
    model = WarmFlow({key: torch.as_tensor(arr, dtype=torch.float32) for key, arr in geometry.items()},
                     model_params)
    source_path = SOURCE / f"checkpoints/{SOURCE_EPOCH}.pth"
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    model.source.load_state_dict(source["model_state_dict"])
    step = int(next(iter(source["optimizer_state_dict"]["state"].values()))["step"])
    if step != SOURCE_EPOCH + 1:
        raise ValueError("The source optimizer step counter differs from the experiment protocol")
    model.source.requires_grad_(False)
    return model, scalers[0], native_xyz, native_d, source_path


def fit(output, steps, device):
    if steps < 1:
        raise ValueError("steps must be positive")
    start = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f).exists() for f in ("model.pt", "fit.json", "known_train_rows.npz")):
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    model, point_scaler, native_xyz, native_d, source_path = geometry_and_source()
    x, truth, frame, row_ids = training_rows(point_scaler)
    model = model.to(device)
    x, truth, frame = x.to(device), truth.to(device), frame.to(device)
    with torch.no_grad():
        native_est = torch.cat([model.distance(z.to(device)) for z in native_xyz.split(1024)]).cpu()
        native_error_um = (native_est - native_d).abs() * 1e6
        distances = torch.cat([model.distance(z[:, :3]) for z in x.split(2048)])
        feature = model.spatial_feature(x[:, :3], distances)
        source_u = torch.cat([model.source_physical(z)[:, :3] for z in x.split(2048)])
        residual = truth - source_u
    # The same projected ID across all frames is always in the same inner fold.
    # The official projected test reserve is never used for fitting or selection.
    keep_np = (row_ids * 2654435761 % 1009) >= 101
    keep = torch.from_numpy(keep_np).to(device)
    model.velocity_scale.copy_(residual[keep].square().mean(0).sqrt().clamp_min(1e-6))
    rows = torch.where(keep)[0]
    dev = torch.where(~keep)[0]
    optimizer = torch.optim.AdamW(model.correction.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00008)
    best_error = float(residual[dev].square().sum())
    best_state = {k: v.detach().cpu().clone() for k, v in model.correction.state_dict().items()}
    best_step = 0
    history = []
    batch_rows = torch.arange(2048, device=device)
    fit_start = time.perf_counter()
    for step in range(1, steps + 1):
        selected = rows[torch.randint(len(rows), (2048,), device=device)]
        predicted = model.correction(feature[selected])[batch_rows, frame[selected]]
        loss = (predicted - residual[selected] / model.velocity_scale).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 100 == 0 or step == steps:
            with torch.no_grad():
                predicted = model.correction(feature[dev])[torch.arange(len(dev), device=device), frame[dev]]
                error = float((predicted * model.velocity_scale - residual[dev]).square().sum())
                history.append({"step": step, "train_partition_dev_sse": error})
                if error < best_error:
                    best_error, best_step = error, step
                    best_state = {k: v.detach().cpu().clone() for k, v in model.correction.state_dict().items()}
    fit_seconds = time.perf_counter() - fit_start
    model.correction.load_state_dict(best_state)
    geometry = {k: v.detach().cpu() for k, v in model.named_buffers(recurse=False)}
    torch.save(dict(version=1, geometry=geometry, model_params=model.model_params, correction_state=best_state,
                    source_state={k: v.detach().cpu() for k, v in model.source.state_dict().items()}),
               output / "model.pt")
    np.savez_compressed(output / "known_train_rows.npz", time_index=frame.cpu().numpy(), point_id=row_ids,
                        correction_fit=keep_np)
    report = dict(source=str(source_path), source_sha256=sha256(source_path), source_optimizer_steps=SOURCE_EPOCH+1,
                  source_global_pde_per_step=150000, seed=SEED, supervised_times_s=ANCHORS,
                  native_labels_sha256=LABEL_SHA256, native_vertices=len(native_d), projected_known_rows=len(x),
                  projected_dev_rows=len(dev), projected_fit_rows=len(rows), fit_steps=steps, selected_step=best_step,
                  minibatch_size=2048, train_partition_dev_u_rms_before_m_s=float(residual[dev].norm()/len(dev)**0.5),
                  train_partition_dev_u_rms_after_m_s=(best_error/len(dev))**0.5,
                  wall_distance_p99_error_um=float(torch.quantile(native_error_um, 0.99)),
                  wall_distance_max_error_um=float(native_error_um.max()), device=str(device),
                  gpu=torch.cuda.get_device_name(device) if torch.device(device).type == "cuda" else None,
                  correction_optimizer_seconds=fit_seconds, end_to_end_fit_seconds=time.perf_counter()-start,
                  validation_history=history, checkpoint_sha256=sha256(output / "model.pt"))
    (output / "fit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "validation_history"}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    fit(args.output, args.steps, args.device)
