"""Audit C, its normalization and prepared labels using only the three observed times."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyvista as pv
import torch
from omegaconf import OmegaConf

from .three_frame_prepare import DATA, MODES, OUTPUT, REPO, ROOT, read_mesh, sha
from .dataset_indices import load_index_splits
from .inlet_profile import ContinuousInletProfile


def verify(path, pairs, prepared, source, physical, info):
    """Verify the exact rows actually supervised in C, and the new pairs on raw CFD."""
    frame, orig_rows, source_mask = pairs
    t = frame/100
    native = pv.read(path)
    results = {}
    for prefix in ("", "dev_"):
        with np.load(prepared / f"{prefix}native_{frame}.npz") as z:
            rows = z["point_id"]
            for key, values in (("xyz", native.points), ("U", native.point_data["U"]),
                                ("p", native.point_data["p"])):
                np.testing.assert_array_equal(z[key], values[rows])
            np.testing.assert_array_equal(z["frame_id"], np.full(len(rows), frame))
            results[prefix + "native_raw_exact"] = len(rows)
    with np.load(prepared / f"dev_projected_{frame}.npz") as z:
        # Geometry checks for every known frame. Project independently from the
        # original CFD with a native-cell interpolant over a development subset.
        native.cell_data.clear()
        evaluated = pv.PolyData(z["xyz"][::4]).sample(native, locator="static_cell", tolerance=1e-9)
        if not evaluated["vtkValidPointMask"].all():
            raise ValueError("Projection development point is outside the raw CFD mesh")
        for key in ("U", "p"):
            reference = evaluated[key].astype(float)
            results[key + "_raw_projected_relative_difference"] = float(
                np.linalg.norm(z[key][::4]-reference)/np.linalg.norm(reference))
    del native
    projected = read_mesh(DATA / "data_inner" / f"field_{t:g}.vtp", ("U", "p"))
    coord = projected.points[orig_rows]
    fields = np.column_stack((projected["U"][orig_rows], projected["p"][orig_rows]))
    results["c_max_supervision_delta"] = float(np.abs(fields-source["values"].numpy()[source_mask]).max())
    results["c_max_coord_distance_m"] = float(np.linalg.norm(coord-physical[source_mask,:3], axis=1).max())
    results["c_max_clock_delta_s"] = float(np.abs(physical[source_mask,3]-t).max())
    if results["c_max_supervision_delta"] > 2e-6 or results["c_max_coord_distance_m"] > 1e-7:
        raise ValueError("C stored supervision mismatch")
    for patch, key in (("aortaWall","U"), ("outlet1","p"), ("outlet2","p")):
        surface = pv.read(ROOT / "data/Aorta_ryzhov_01_refined_raw" / patch / f"{patch}_{t:g}.vtk")
        results[patch + "_cell_max_abs_" + key] = float(np.abs(surface.cell_data[key]).max())
    info[str(frame)] = results
    return projected


def audit(data):
    tensors = lambda path: torch.load(path, weights_only=True, map_location="cpu")
    crun = ROOT / "results/grey/FFNN_Constant_continuous_inlet_AD_near_wall_C"
    parent = ROOT / "results/grey/FFNN_Constant_[4.1,4.2]_continuous_inlet_raw"
    cfg = OmegaConf.load(crun/"used_config.yaml")
    train, _, _ = load_index_splits(DATA)
    source = tensors(crun/"train_error_points_initial.pth")
    record = json.loads((crun/"provenance.json").read_text())
    scale_files = [DATA/"scalers"/Path(cfg.paths[key]).name for key in ("path_pnt_sc", "path_val_sc")]
    xs, ys = map(tensors, scale_files)
    physical = (source["points"]*xs["std"]+xs["mean"]).numpy()
    info = dict(supervision={}, c_checkpoint_sha256=sha(crun/"checkpoints/30000.pth"),
                parent_checkpoint_sha256=sha(parent/"checkpoints/100000.pth"),
                stored_sha256=record["source_sha256"], scale_files={f.name: sha(f) for f in scale_files})
    if info["parent_checkpoint_sha256"] != record["source_sha256"]:
        raise ValueError("C source checkpoint changed")
    readonly = REPO/"artifacts/efficient_warm/known_train_rows.npz"
    with np.load(readonly) as z:
        indices, frame_row = z["point_id"], z["time_index"]
    fields = []
    for i, frame in enumerate(MODES["three"]):
        t = frame/100
        mask = frame_row == i
        rows = indices[mask]
        pool = train[f"t{t:.2f}"].numpy()
        if len(rows) != len(np.unique(rows)) or not np.isin(rows, pool).all():
            raise ValueError("Invalid C historical training pair IDs")
        mesh = verify(ROOT / "data/Aorta_ryzhov_01_refined_raw/inner" / f"Aorta_ryzhov_01_{t:g}.vtk",
                      (frame, rows, mask), data/"three", source, physical, info["supervision"])
        fields.append(np.column_stack((mesh["U"][pool], mesh["p"][pool])))
        print("Verified raw source and C supervision", frame, flush=True)
    fields = np.vstack(fields).astype(float)
    # Analytically reconstruct the inlet time signal. One *allowed* boundary
    # export supplies a second spatial estimate of the legacy projected shape.
    law = ContinuousInletProfile(DATA/"inlet/cont_param/transportProperties")
    inlet = read_mesh(DATA/"inlet/U/inlet_4.1.vtp", ("U",))
    points = inlet.points
    anchor = inlet.point_data["U"].copy()
    clock = law.temporal_np
    clock = clock[(clock[:, 0] >= 4.1) & (clock[:, 0] <= 4.2)]
    if len(clock) != 11:
        raise ValueError("Unexpected prescribed inlet table")
    info["scaler_reconstruction"] = {}
    for kind in ("prescribed_at_coordinates", "4.10_spatial_export_times_prescribed_coefficient"):
        boundary = [law.velocity_np(points[:,0], points[:,1], t) if kind == "prescribed_at_coordinates"
                    else anchor.astype(float) * v / clock[0,1] for t,v in clock]
        boundary = np.vstack(boundary)
        all_fields = np.vstack((fields, np.column_stack((boundary, np.full(len(boundary), fields[:,3].mean())))))
        means = all_fields.mean(axis=0)
        std = all_fields.std(axis=0, ddof=1)+1e-8
        info["scaler_reconstruction"][kind] = dict(
            mean=means.tolist(), std=std.tolist(), mean_delta=(means-ys["mean"].numpy()).tolist(),
            std_delta=(std-ys["std"].numpy()).tolist())
    info["known_times_C"] = list(cfg.problem.known_times)
    info["historical_diagnostic_reads"] = {
        "hidden_error_curves": bool(cfg.error_curves.enabled),
        "every_steps": int(cfg.error_curves.known_hidden_period),
        "optimizer": str(cfg.optimizer._target_), "scheduler": str(cfg.scheduler._target_),
        "metric_driven_scheduler": False, "prehistory_exact_timestamp_exclusion_certified": False}
    info["historical_scaler_field_dependencies_certified"] = False
    info["historic_value_scaler"] = {k:v.tolist() for k,v in ys.items()}
    info["historic_coordinate_scaler"] = {k:v.tolist() for k,v in xs.items()}
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=OUTPUT.parent/"source_audit.json")
    args = parser.parse_args()
    record = audit(args.data)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(record, stream, indent=2)
