"""Compare every supervised native (frame_id, point_id) directly with its original legacy VTK."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pyvista as pv

from .neural10_data import REPO, ROOT, SOURCE, read_json, sha, verify, write_json


FRAMES = {410: "4.1", 415: "4.15", 420: "4.2"}
RAW = ROOT / "data/Aorta_ryzhov_01_refined_raw/inner"
RUN = REPO / "artifacts/neural10_20261120"


def differences(saved, raw, ids):
    if saved.shape != raw.shape or not np.isfinite(saved).all() or not np.isfinite(raw).all():
        raise ValueError("Inconsistent shape or nonfinite supervised/reference field")
    saved = np.ascontiguousarray(saved).reshape(len(ids), -1)
    raw = np.ascontiguousarray(raw).reshape(saved.shape)
    diff = saved.astype(np.float64) - raw
    bad = np.any(saved != raw, axis=1)
    return dict(mismatched_rows=int(bad.sum()), max_abs_per_component=np.abs(diff).max(axis=0).tolist(),
                first_mismatched_point_ids=ids[bad][:4].tolist(),
                saved_dtype=str(saved.dtype), raw_dtype=str(raw.dtype),
                bitwise_equal=bool(saved.dtype == raw.dtype and np.array_equal(saved.view("u1"), raw.view("u1"))))


def check_ids(ids, expected, points):
    if (not np.issubdtype(ids.dtype, np.integer) or len(ids) != expected or len(np.unique(ids)) != expected
            or ids.min() < 0 or ids.max() >= points):
        raise ValueError("Invalid native point IDs")


def check_bundle(ids, xyz, u, p, frame_ids, frame, native):
    if not np.array_equal(frame_ids, np.full(len(ids), frame, dtype=frame_ids.dtype)):
        raise ValueError(f"Mismatched supervised frame IDs at {frame}")
    return dict(count=len(ids), xyz_m=differences(xyz, native.points[ids], ids),
                velocity_m_s=differences(u, native.point_data["U"][ids], ids),
                pressure_m2_s2=differences(p, native.point_data["p"][ids], ids))


def main(output):
    started = perf_counter()
    dense, extra = SOURCE / "dense", RUN / "extra_observations"
    dmeta, emeta = read_json(dense / "manifest.json"), read_json(extra / "manifest.json")
    with np.load(extra / "spatial_ids.npz", allow_pickle=False) as g:
        extra_ids, extra_xyz = g["point_id"], g["xyz"]
    verify(extra / "spatial_ids.npz", emeta["files"]["spatial_ids.npz"])
    with np.load(dense / "spatial_ids.npz", allow_pickle=False) as g:
        dense_ids, dense_xyz = g["point_id"], g["xyz"]
    verify(dense / "spatial_ids.npz", dmeta["files"]["spatial_ids.npz"])
    overlap = np.intersect1d(dense_ids, extra_ids)
    if len(overlap):
        raise ValueError(f"Training bundles overlap on {len(overlap)} native IDs")
    result = dict(method="Exact ordered native point ID lookup on original legacy VTK Points, PointData/U and PointData/p",
                  frame_id_unit="physical seconds multiplied by 100",
                  source_sha256=sha(Path(__file__)), disjoint_native_ids=True,
                  manifests_sha256={str((q/"manifest.json").relative_to(REPO)):sha(q/"manifest.json") for q in (dense,extra)},
                  rows_per_frame=len(dense_ids)+len(extra_ids), frames={})
    for frame, name in FRAMES.items():
        start = perf_counter()
        raw = RAW / f"Aorta_ryzhov_01_{name}.vtk"
        dpath, epath = dense / f"native_{frame}.npz", extra / f"frame_{frame}.npz"
        verify(dpath, dmeta["files"][dpath.name])
        verify(epath, emeta["files"][epath.name])
        print(f"Reading original {raw.name}", flush=True)
        mesh = pv.read(raw)
        check_ids(dense_ids, 400000, mesh.n_points)
        check_ids(extra_ids, 435715, mesh.n_points)
        with np.load(dpath, allow_pickle=False) as obs:
            if not np.array_equal(obs["point_id"], dense_ids) or not np.array_equal(obs["xyz"], dense_xyz):
                raise ValueError(f"Dense sample geometry differs from the frozen indices at {frame}")
            a = check_bundle(dense_ids, dense_xyz, obs["U"], obs["p"], obs["frame_id"], frame, mesh)
        with np.load(epath, allow_pickle=False) as obs:
            if not np.array_equal(obs["point_id"], extra_ids):
                raise ValueError(f"Additional sample IDs differ from the frozen indices at {frame}")
            field = obs["uvwp"]
            b = check_bundle(extra_ids, extra_xyz, field[:, :3], field[:, 3], obs["frame_id"], frame, mesh)
        result["frames"][str(frame)] = dict(raw_path=str(raw.relative_to(ROOT)), raw_sha256=sha(raw),
            raw_points=mesh.n_points, time_s=frame/100., dense=a, extra=b,
            dense_sha256=dmeta["files"][dpath.name], extra_sha256=emeta["files"][epath.name],
            seconds=perf_counter()-start)
        del mesh
        print(f"Checked {a['count']+b['count']:,} pairs at {frame/100:.2f} s", flush=True)
    result["total_pairs"] = len(FRAMES)*result["rows_per_frame"]
    fields = [frame[bundle][field] for frame in result["frames"].values()
              for bundle in ("dense","extra") for field in ("xyz_m","velocity_m_s","pressure_m2_s2")]
    result["all_numerically_exact"] = all(f["mismatched_rows"] == 0 for f in fields)
    result["all_bitwise_equal"] = all(f["bitwise_equal"] for f in fields)
    result["elapsed_s"] = perf_counter()-started
    write_json(output, result)
    if not result["all_numerically_exact"]:
        raise ValueError(f"Raw source mismatch: inspect {output}")
    print(f"{result['total_pairs']:,} pairs exact; bitwise_equal={result['all_bitwise_equal']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=RUN/"raw_source_audit.json")
    main(parser.parse_args().out)
