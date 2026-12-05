"""Native observations and field-free geometry for full-field PINN training."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from .. import neural10_data as base


OUTPUT = base.ROOT / "results/neural_pinn_20261123/data"
EXTRA = base.REPO / "artifacts/neural10_20261120"
FOLDERS = {"three": "extra_observations", "two": "extra_two_matched"}
SOURCE_SHA = {
    "three": ("1b483b00355c873ecffb6000423019e3b2f86a4245d440f77f869959f2ac1342",
              "7ea0ceab985d10111ae22721adb440d470ba10a60d3accbf4c32f51655c8fa00"),
    "two": ("efd00f497d5d331bb9c1d9674399bbdaa4633ab07927e7d97d9b97917a130f49",
            "29ba5696c3b7b808e433a1c278d81e82197fc841baf34edf5fc5a24483c2e6f3"),
}


def _extra(mode, base_ids):
    folder = EXTRA / FOLDERS[mode]
    manifest = folder / "manifest.json"
    base.verify(manifest, SOURCE_SHA[mode][1])
    meta = base.read_json(manifest)
    frames = base.FRAMES[mode]
    names = {"spatial_ids.npz", *(f"frame_{frame}.npz" for frame in frames)}
    if tuple(meta["frames"]) != frames or set(meta["files"]) != names:
        raise ValueError("Observation bundle contains unregistered frames or files")
    for name in sorted(names):
        base.verify(folder / name, meta["files"][name])
    with np.load(folder / "spatial_ids.npz", allow_pickle=False) as a:
        xyz, depth, ids = a["xyz"], a["distance_m"], a["point_id"]
    if len(np.unique(ids)) != len(ids) or np.intersect1d(base_ids, ids).size:
        raise ValueError("Duplicate or overlapping training observation IDs")
    if not np.isfinite(xyz).all() or not np.all(np.isfinite(depth) & (depth > 0)):
        raise ValueError("Invalid native geometry")
    values = []
    for frame in frames:
        with np.load(folder / f"frame_{frame}.npz", allow_pickle=False) as a:
            y = a["uvwp"]
            if not (np.array_equal(a["point_id"], ids) and np.all(a["frame_id"] == frame)
                    and y.shape == (len(ids), 4) and np.isfinite(y).all()):
                raise ValueError(f"Invalid observation or pair assignment at {frame}")
            values.append(y)
    return xyz, np.stack(values, axis=1), depth, ids


def load_training(mode="three", extra=True):
    """Return xyz [N,3], uvwp [N,T,4], wall depth [N], native IDs, geometry, frames.

    Length in metres, velocity in m/s, p in m²/s² with zero on both outlets.
    In endpoint mode 415 is omitted from all field reads and scalings.
    """
    if mode not in FOLDERS:
        raise ValueError("Mode must be three or two")
    source = base.DEFAULT / (mode + ".json")
    base.verify(source, SOURCE_SHA[mode][0])
    xyz, values, depth, ids, geometry, frames = base.load(source)
    if extra:
        a, b, c, d = _extra(mode, ids)
        xyz = np.concatenate((xyz, a))
        values = np.concatenate((values, b))
        depth = np.concatenate((depth, c))
        ids = np.concatenate((ids, d))
    return xyz, values, depth, ids, geometry, frames


def audit(mode, out):
    out.mkdir(exist_ok=True, parents=True)
    staged = base.prepare(out, mode)
    if base.read_json(staged) != base.read_json(base.DEFAULT / (mode + ".json")):
        raise ValueError("Rebuilt manifest differs from the registered source")
    xyz, values, depth, ids, geometry, frames = load_training(mode)
    protocol = base.read_json(base.REPO / "examples/navier_stokes_aorta/neural10_protocol.json")
    reserved = base.REPO / "artifacts/efficient_geometry/sobol.npz"
    near = base.ROOT / "data/Aorta_ryzhov_01_refined/near_wall_c/validation_geometry.npz"
    for path in (reserved, near):
        rel = Path(os.path.relpath(path, base.REPO)).as_posix()
        base.verify(path, protocol["sha256_relative_to_multipinn"][rel])
    with np.load(reserved, allow_pickle=False) as native, np.load(near, allow_pickle=False) as wall:
        if np.intersect1d(ids, native["ids"]).size or np.intersect1d(ids, wall["vertex_ids"]).size:
            raise ValueError("Native control vertices overlap training")
    if mode == "three":
        raw_audit = EXTRA / "raw_source_audit.json"
        base.verify(raw_audit, "b1581640a96042b9b5f3920da8c2730a4562eb888af581b95187f02ef5715e6b")
        raw = base.read_json(raw_audit)
        if not raw["all_bitwise_equal"] or raw["total_pairs"] != len(ids) * len(frames):
            raise ValueError("Raw source audit does not cover this split")
        for name, digest in raw["manifests_sha256"].items():
            base.verify(base.REPO / name, digest)
    source = base.read_json(staged)
    extra_meta = EXTRA / FOLDERS[mode] / "manifest.json"
    frame_stats = {}
    for i, frame in enumerate(frames):
        velocity = np.linalg.norm(values[:, i, :3], axis=1)
        pressure = values[:, i, 3]
        frame_stats[str(frame)] = dict(time_s=frame / 100, native_pairs=len(ids),
            speed_m_s_quantiles=np.quantile(velocity, [.01,.5,.99]).tolist(),
            pressure_m2_s2_quantiles=np.quantile(pressure, [.01,.5,.99]).tolist())
    report = dict(mode=mode, pairs=len(ids)*len(frames), frames=frame_stats,
        quantiles=[.01,.5,.99], xyz_bounds_m=[xyz.min(0).tolist(), xyz.max(0).tolist()],
        minimum_observed_wall_distance_m=float(depth.min()), bins_um=[0,10,25,50,100,200,500,"inf"],
        observations_per_frame_by_distance=np.histogram(depth, np.r_[0., base.EDGES, np.inf])[0].tolist(),
        geometry={key:list(arr.shape) for key, arr in geometry.items()},
        native_sobol_and_nearwall_vertex_overlap=0, exact_geometry_exclusions=source["native_exclusions"],
        base_manifest_sha256=base.sha(staged), extra_manifest_path=str(extra_meta.relative_to(base.ROOT)),
        extra_manifest_sha256=base.sha(extra_meta), extra_file_sha256=base.read_json(extra_meta)["files"],
        gauge=source["pressure_reference"], inlet=source["inlet"],
        normalization="Physical units; no external scaler files opened.")
    base.write_json(out / (mode+"_audit.json"), report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=FOLDERS, default="three")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    opt = parser.parse_args()
    result = audit(opt.mode, opt.out)
    print(f"{opt.mode}: {result['pairs']:,} verified native observation pairs", flush=True)
