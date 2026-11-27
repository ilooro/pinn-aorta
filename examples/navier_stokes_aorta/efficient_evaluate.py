"""Score frozen physical-unit predictors on the historical aorta field reserves.

Invoke as a module from the multipinn repository. Each --model takes a name,
module:loader, and checkpoint. The loader(path, device) returns a callable that
maps batched physical (x,y,z,t) tensors to physical (u,v,w,p) tensors.
--prepare-geometry-only builds the historical Sobol sites without reading
velocity or pressure. Training should never import the field data loaders here.
"""
import argparse
import csv
import hashlib
import importlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyvista as pv
import torch
import vtk
from omegaconf import OmegaConf
from scipy.stats import qmc

from examples.wall_distance.integration import load_aorta_model


REPO = Path(__file__).resolve().parents[2]
FRAMES = tuple(range(410, 421))
ANCHORS = (410, 415, 420)
C_RUN = "FFNN_Constant_continuous_inlet_AD_near_wall_C"
WALL_EDGES_UM = (10, 25, 50, 100, 200, 500)
SUM_COLUMNS = ("n", "U_sse", "U_ref", "p_sse", "p_ref")


def registered_models(protocol):
    with Path(protocol).open(encoding="utf-8") as stream:
        spec = json.load(stream)
    if not np.allclose(np.array(ANCHORS)/100, spec["supervised_frames_s"]):
        raise ValueError("Protocol anchor frames differ from the aorta evaluation")
    return [(name, f"examples.navier_stokes_aorta.{module}:load_model", str(REPO/"artifacts"/path))
            for name, (module, path) in spec["models"].items()]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checkpoint_record(path, root):
    resolved = path.resolve(strict=True)
    location = resolved.relative_to(root) if resolved.is_relative_to(root) else resolved
    return {"path": location.as_posix(), "sha256": digest(resolved)}


def native_frame(root, frame, with_fields):
    path = root / "plots/source_dense_4.10_4.20/inner" / f"source_{frame/100:.2f}.vtu"
    reader = pv.get_reader(path)
    reader.disable_all_point_arrays()
    reader.disable_all_cell_arrays()
    if with_fields:
        reader.enable_point_array("U")
        reader.enable_point_array("p")
    return reader.read()


def prepare_geometry(root, cache):
    """Match native_volume.py's four scrambled Sobol replicates and cell interpolant."""
    if cache.exists():
        return
    mesh = native_frame(root, 410, with_fields=False)
    bounds = np.asarray(mesh.bounds).reshape(3, 2)
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(mesh)
    locator.BuildLocator()
    sites, vertices, weights, replicates = [], [], [], []
    for rep in range(4):
        unit = qmc.Sobol(3, scramble=True, seed=20261118 + rep).random_base2(16)
        for point in qmc.scale(unit, bounds[:, 0], bounds[:, 1]):
            cell_id = locator.FindCell(point)
            if cell_id < 0:
                continue
            cell = mesh.GetCell(cell_id)
            w = [0.] * cell.GetNumberOfPoints()
            inside = cell.EvaluatePosition(point, [0.] * 3, vtk.reference(0),
                                           [0.] * 3, vtk.reference(0.), w)
            if inside != 1:
                raise ValueError("Locator and interpolation disagree about inside mask")
            sites.append(point)
            vertices.append([cell.GetPointId(k) for k in range(len(w))])
            weights.append(w)
            replicates.append(rep)
    if len(sites) != 23410:
        raise ValueError(f"Expected 23410 historical lumen sites, got {len(sites)}")
    n_cols = max(map(len, vertices))
    ids = np.zeros((len(sites), n_cols), dtype=np.int64)
    w = np.zeros_like(ids, dtype=np.float64)
    for i, (local_ids, local_w) in enumerate(zip(vertices, weights)):
        ids[i, :len(local_ids)] = local_ids
        w[i, :len(local_w)] = local_w
    sites = np.stack(sites)
    reconstructed = np.einsum("nk,nkc->nc", w, mesh.points[ids])
    if np.max(np.linalg.norm(reconstructed - sites, axis=1)) > 1e-7:
        raise ValueError("Native cell interpolation failed the geometry check")
    if not np.allclose(w.sum(axis=1), 1., rtol=0, atol=1e-8):
        raise ValueError("Native interpolation weights do not sum to one")
    check_ids = np.unique(ids)
    cache.parent.mkdir(exist_ok=True, parents=True)
    with cache.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, sites=sites, ids=ids, weights=w, replicates=replicates,
                            check_ids=check_ids, check_xyz=mesh.points[check_ids])
    cache.with_suffix(".tmp").replace(cache)


def prepare_wall_regions(root, cache):
    """Split fixed projected and Sobol sites by distance to native wall triangles."""
    path = cache.with_name(cache.stem + "_wall.npz")
    split_path = root / "data/Aorta_ryzhov_01_refined/index/test_indices_n100k_101t.pth"
    source_hash = digest(cache) + digest(split_path)
    if path.exists():
        with np.load(path) as stored:
            if stored["source_hash"].item() == source_hash:
                return path
    readers = [pv.get_reader(root / location) for location in (
        "plots/source_dense_4.10_4.20/aortaWall/source_4.15.vtp",
        "data/Aorta_ryzhov_01_refined/data_inner/field_4.1.vtp")]
    for reader in readers:
        reader.disable_all_point_arrays()
        reader.disable_all_cell_arrays()
    wall = readers[0].read().triangulate()
    split = torch.load(split_path, weights_only=True, map_location="cpu")
    projected_xyz = readers[1].read().points[split["t4.10"].numpy()]
    with np.load(cache) as stored:
        lumen_xyz = stored["sites"]
    def near_wall(xyz):
        distances = pv.PolyData(xyz).compute_implicit_distance(wall)["implicit_distance"]
        return np.abs(distances) < .0005
    projected_mask, lumen_mask = near_wall(projected_xyz), near_wall(lumen_xyz)
    with path.with_suffix(".tmp").open("wb") as stream:
        np.savez_compressed(stream, source_hash=source_hash, projected_xyz=projected_xyz,
                            projected_test=projected_mask, native_lumen=lumen_mask)
    path.with_suffix(".tmp").replace(path)
    return path


class PhysicalC(torch.nn.Module):
    def __init__(self, path, data, device):
        super().__init__()
        config = OmegaConf.load(path.parents[1] / "used_config.yaml")
        for key, prefix in (("path_pnt_sc", "x"), ("path_val_sc", "y")):
            scale_path = data / "scalers" / Path(config.paths[key]).name
            config.paths[key] = str(scale_path)
            scale = torch.load(scale_path, map_location=device, weights_only=True)
            self.register_buffer(prefix + "_mean", scale["mean"])
            self.register_buffer(prefix + "_std", scale["std"])
        self.model = load_aorta_model(path, config, device)

    def forward(self, points):
        return self.model((points - self.x_mean) / self.x_std) * self.y_std + self.y_mean


@torch.inference_mode()
def predict(model, points, time, device, batch_size):
    output = np.empty((len(points), 4), dtype=np.float64)
    for offset in range(0, len(points), batch_size):
        chunk = points[offset:offset + batch_size]
        xyzt = np.empty((len(chunk), 4), dtype=np.float32)
        xyzt[:, :3] = chunk
        xyzt[:, 3] = time
        values = model(torch.as_tensor(xyzt, device=device)).detach().cpu().numpy()
        if values.shape != xyzt.shape or not np.isfinite(values).all():
            raise ValueError("Model must return four finite physical fields at every site")
        output[offset:offset + len(chunk)] = values
    return output


def errors(truth, prediction):
    delta = prediction - truth
    return dict(n=len(truth), U_sse=float(np.sum(delta[:, :3] ** 2)),
                U_ref=float(np.sum(truth[:, :3] ** 2)), p_sse=float(np.sum(delta[:, 3] ** 2)),
                p_ref=float(np.sum(truth[:, 3] ** 2)))


def metrics(row):
    for field in ("U", "p"):
        row[field + "_rmse"] = np.sqrt(row[field + "_sse"] / row["n"])
        row[field + "_relative_l2"] = np.sqrt(row[field + "_sse"] / row[field + "_ref"])
    return row


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def projected_frame(data, frame, split):
    path = data / "data_inner" / f"field_{frame/100:g}.vtp"
    ids = split[f"t{frame/100:.2f}"].numpy()
    if len(ids) != 100000 or len(np.unique(ids)) != len(ids):
        raise ValueError(f"Invalid projected test indices for {frame}")
    reader = pv.get_reader(path)
    reader.disable_all_point_arrays()
    reader.disable_all_cell_arrays()
    for name in ("U", "p"):
        reader.enable_point_array(name)
    mesh = reader.read()
    return mesh.points[ids], np.column_stack((mesh.point_data["U"][ids], mesh.point_data["p"][ids]))


def native_reference(root, frame, geometry):
    mesh = native_frame(root, frame, with_fields=True)
    return interpolate_native(mesh, geometry)


def interpolate_native(mesh, geometry):
    """Interpolate PointData U and p into the fixed lumen quadrature."""
    if not np.array_equal(mesh.points[geometry["check_ids"]], geometry["check_xyz"]):
        raise ValueError("Native mesh vertex coordinates changed between frames")
    w, ids = geometry["weights"], geometry["ids"]
    u = np.einsum("nk,nkc->nc", w, mesh.point_data["U"][ids])
    p = np.einsum("nk,nk->n", w, mesh.point_data["p"][ids])
    return np.column_stack((u, p))


def score(args, root, cache, region_path):
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    data = root / "data/Aorta_ryzhov_01_refined"
    baseline_name, baseline_file = args.baseline or ("C", root / "results/grey" / C_RUN / "checkpoints/30000.pth")
    baseline_path = Path(baseline_file).resolve(strict=True)
    models = {baseline_name: PhysicalC(baseline_path, data, args.device).eval()}
    records = {baseline_name: checkpoint_record(baseline_path, root)}
    for name, spec, filename in args.model:
        if name in models:
            raise ValueError(f"Duplicate model name {name}")
        path = Path(filename).resolve(strict=True)
        module, function = spec.split(":")
        records[name] = {**checkpoint_record(path, root), "loader": spec}
        models[name] = getattr(importlib.import_module(module), function)(path, args.device)
        if isinstance(models[name], torch.nn.Module):
            models[name].eval()
    split_path = data / "index/test_indices_n100k_101t.pth"
    wall_path = data / "near_wall_c/validation_fields.npz"
    manifest = dict(models=records, geometry_sha256=digest(cache), split_sha256=digest(split_path),
                    wall_regions_sha256=digest(region_path),
                    wall_reference_sha256=digest(wall_path), device=args.device,
                    batch_size=args.batch_size, torch_version=torch.__version__,
                    known_frames=ANCHORS, frames=FRAMES)
    (out / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    with np.load(cache) as f:
        geometry = dict(f)
    with np.load(region_path) as f:
        regions = dict(f)
    split = torch.load(split_path, weights_only=True, map_location="cpu")
    with np.load(wall_path) as f:
        wall = dict(f)
    if not np.array_equal(wall["times"], np.asarray(FRAMES)/100):
        raise ValueError("Unexpected near-wall evaluation times")
    if len(wall["points"]) != 2560 or not np.array_equal(np.bincount(wall["band"]), [512] * 5):
        raise ValueError("Unexpected near-wall band membership")
    rows = []
    grouped = defaultdict(lambda: dict.fromkeys(SUM_COLUMNS, 0))
    for i, frame in enumerate(FRAMES):
        time = frame / 100
        subset = "known" if frame in ANCHORS else "hidden"
        sites, fields = projected_frame(data, frame, split)
        if not np.array_equal(sites, regions["projected_xyz"]):
            raise ValueError("Projected site coordinates/order changed between frames")
        common = [("projected_test", sites, fields), ("native_lumen", geometry["sites"],
                  native_reference(root, frame, geometry)), ("native_wall", wall["points"], wall["values"][i])]
        for dataset, xyz, truth in common:
            truth = truth.astype(np.float64)
            masks = {"all": slice(None)}
            if dataset == "native_wall":
                for k, (lo, hi) in enumerate(zip(WALL_EDGES_UM, WALL_EDGES_UM[1:])):
                    masks[f"{lo}-{hi}um"] = wall["band"] == k
            else:
                masks["wall_lt_500um"] = regions[dataset]
                masks["wall_ge_500um"] = ~regions[dataset]
            for name, model in models.items():
                pred = predict(model, xyz, time, args.device, args.batch_size)
                for band, mask in masks.items():
                    values = errors(truth[mask], pred[mask])
                    rows.append(metrics(dict(model=name, dataset=dataset, band=band,
                                             subset=subset, time_s=time, **values)))
                    target = grouped[name, dataset, band, subset]
                    for key in SUM_COLUMNS:
                        target[key] += values[key]
        print(f"Scored frame {frame} ({i+1}/{len(FRAMES)})", flush=True)
    pooled = [metrics(dict(model=name, dataset=dataset, band=band, subset=subset, **values))
              for (name, dataset, band, subset), values in sorted(grouped.items())]
    write_rows(out / "field_metrics_by_frame.csv", rows)
    write_rows(out / "field_metrics_pooled.csv", pooled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPO.parent)
    parser.add_argument("--geometry", type=Path, default=REPO / "artifacts/efficient_geometry/sobol.npz")
    parser.add_argument("--prepare-geometry-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--protocol", type=Path, help="Evaluate all entries of the frozen model registry")
    parser.add_argument("--baseline", nargs=2, metavar=("NAME", "CHECKPOINT"),
                        help="Evaluate a historical FFNN checkpoint in place of C, optionally on its own")
    parser.add_argument("--model", nargs=3, action="append", metavar=("NAME", "MODULE:LOADER", "CHECKPOINT"),
                        default=[])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()
    if args.protocol:
        args.model += registered_models(args.protocol)
    if not args.prepare_geometry_only and (not args.output or not (args.model or args.baseline)):
        parser.error("Field evaluation requires --output and a --model, --protocol or --baseline")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cuda.matmul.allow_tf32 = False
    root = args.root.resolve()
    prepare_geometry(root, args.geometry)
    region_path = prepare_wall_regions(root, args.geometry)
    if args.prepare_geometry_only:
        print(f"Geometry ready at {args.geometry}", flush=True)
        return
    score(args, root, args.geometry, region_path)


if __name__ == "__main__":
    main()
