"""Verify and freeze the geometry and allowed, frame-scoped neural training inputs."""
import argparse
import hashlib
import json
from pathlib import Path
from time import sleep
import xml.etree.ElementTree as ET

import numpy as np


REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
SOURCE = REPO / "artifacts/aorta_20261119"
DEFAULT = REPO / "artifacts/neural10/data"
FRAMES = {"three": (410, 415, 420), "two": (410, 420)}
EDGES = np.array([10, 25, 50, 100, 200, 500]) * 1e-6


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    # A Windows reader can briefly keep the previous log open while the
    # trainer publishes its next entry. Keep replacement atomic on retry.
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt==7:
                raise
            sleep(.05*(attempt+1))


def verify(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Input hash mismatch: {path}")


def prepare(dest, mode):
    dense, geom = SOURCE / "dense", SOURCE / "data"
    frames = FRAMES[mode]
    history = read_json(dense / "manifest.json")
    spatial = read_json(geom / "split.json")
    stencil = read_json(geom / "stencil_mask.json")
    pvd = ROOT / "plots/source_dense_4.10_4.20/inner.pvd"
    time_map = {int(round(float(el.attrib["timestep"]) * 100)): el.attrib["file"]
                for el in ET.parse(pvd).iter("DataSet")}
    if time_map != {i: f"inner/source_{i/100:.2f}.vtu" for i in range(410, 421)}:
        raise ValueError("Unexpected native time/filename correspondence")
    geometry_path = geom / "geometry.npz"
    mask_path = geom / "stencil_mask.npz"
    verify(geometry_path, spatial["digests"][geometry_path.name])
    verify(mask_path, stencil["stencil_sha256"])
    if stencil["geometry_sha256"] != spatial["digests"][geometry_path.name]:
        raise ValueError("Spatial stencil and geometry mismatch")
    inputs = {str(p.relative_to(ROOT)): sha(p) for p in [geometry_path, mask_path, pvd]}
    table_path = ROOT / "data/Aorta_ryzhov_01_refined/inlet/cont_param/transportProperties"
    inlet_hash = spatial["inlet"]["sha256"]
    verify(table_path, inlet_hash)
    inputs[str(table_path.relative_to(ROOT))] = inlet_hash
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / (mode + ".json")
    with np.load(dense / "spatial_ids.npz") as split:
        verify(dense / "spatial_ids.npz", history["files"]["spatial_ids.npz"])
        ids, xyz, depth = split["point_id"], split["xyz"], split["distance_m"]
    if len(np.unique(ids)) != len(ids) or min(depth) <= 0:
        raise ValueError("Invalid native fit sites")
    named = {}
    for frame in frames:
        path = dense / f"native_{frame}.npz"
        digest = history["files"][path.name]
        verify(path, digest)
        with np.load(path, allow_pickle=False) as a:
            if not (np.all(a["frame_id"] == frame) and np.array_equal(ids, a["point_id"])
                    and np.array_equal(xyz, a["xyz"]) and np.array_equal(depth, a["distance_m"])):
                raise ValueError(f"Training pair provenance failed for {frame}")
            if not all(np.isfinite(a[k]).all() for k in ("U", "p")):
                raise ValueError(f"Invalid field at {frame}")
        named[str(frame)] = {"path": str(path.relative_to(ROOT)), "sha256": digest}
    result = dict(mode=mode, frame_ids=frames, field_files=named, inputs=inputs,
                  geometry=str(geometry_path.relative_to(ROOT)), stencils=str(mask_path.relative_to(ROOT)),
                  rows_per_frame=len(ids), pair_layout="Explicit frame_id and native point_id in each input archive",
                  units=history["units"], native_exclusions=history["spatial"]["exact_exclusions"],
                  wall_edges_um=(EDGES * 1e6).round().astype(int).tolist(),
                  observations_by_depth=np.histogram(depth, np.r_[0, EDGES, np.inf])[0].tolist(),
                  pvd=str(pvd.relative_to(ROOT)), pressure_reference=spatial["pressure"],
                  inlet=spatial["inlet"], projected_labels_used=False)
    if manifest.exists() and read_json(manifest) != json.loads(json.dumps(result)):
        raise FileExistsError(f"Different prepared manifest at {manifest}")
    write_json(manifest, result)
    return manifest


def load(manifest):
    cfg = read_json(manifest)
    frames = FRAMES[cfg["mode"]]
    if tuple(cfg["frame_ids"]) != frames or set(cfg["field_files"]) != {str(f) for f in frames}:
        raise ValueError("Disallowed training frame")
    values = []
    for f in frames:
        entry = cfg["field_files"][str(f)]
        path = SOURCE / "dense" / f"native_{f}.npz"
        if ROOT / entry["path"] != path:
            raise ValueError("Training input is not a scoped native observation archive")
        verify(path, entry["sha256"])
        with np.load(path, allow_pickle=False) as a:
            if not np.all(a["frame_id"] == f):
                raise ValueError("Wrong frame in observation file")
            if not values:
                xyz, depth, ids = a["xyz"], a["distance_m"], a["point_id"]
            elif not np.array_equal(ids, a["point_id"]) or not np.array_equal(xyz, a["xyz"]):
                raise ValueError("Native spatial IDs differ")
            values.append(np.column_stack((a["U"], a["p"])))
    geom = {}
    for path in (SOURCE / "data/geometry.npz", SOURCE / "data/stencil_mask.npz"):
        verify(path, cfg["inputs"][str(path.relative_to(ROOT))])
        with np.load(path, allow_pickle=False) as a:
            geom.update(dict(a))
    return xyz, np.stack(values, axis=1), depth, ids, geom, frames


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", choices=FRAMES, default="three")
    parser.add_argument("--out", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(prepare(args.out, args.frames))
