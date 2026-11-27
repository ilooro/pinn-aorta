"""Load only frozen noisy measurements, geometry and the prescribed inlet law."""
from pathlib import Path

import numpy as np

from ..neural10_data import read_json, verify


FRAMES = (410, 415, 420)
GEOMETRY_KEYS = {
    "bulk_xyz", "layer_xyz", "wall_xyz", "wall_vertices", "wall_faces",
    "inlet_xyz", "outlet_xyz", "inlet_shape", "inlet_times_s", "inlet_speed",
    "bulk_h_m", "bulk_valid", "layer_h_m", "layer_valid",
}


def load_noisy(path):
    """Match neural_pinn.data.load_training's tuple without accessing any CFD file."""
    directory = Path(path)
    spec = read_json(directory / "manifest.json")
    names = {"spatial.npz", "geometry.npz", "outlet_gate.json", *(f"frame_{f}.npz" for f in FRAMES)}
    if (spec["format"] != "aorta_noisy_native_v1" or tuple(spec["frames"]) != FRAMES
            or set(spec["sha256"]) != names):
        raise ValueError("Unexpected noisy measurement manifest")
    for name in sorted(names):
        verify(directory / name, spec["sha256"][name])
    with np.load(directory / "spatial.npz", allow_pickle=False) as arr:
        xyz, depth, ids = arr["xyz"], arr["distance_m"], arr["point_id"]
    n = spec["native_points_per_frame"]
    if (ids.shape != (n,) or ids.dtype.kind not in "ui" or len(np.unique(ids)) != n
            or xyz.shape != (n, 3) or depth.shape != (n,) or not np.isfinite(xyz).all()
            or not (np.isfinite(depth) & (depth > 0)).all()):
        raise ValueError("Invalid noisy native geometry or IDs")
    with np.load(directory / "geometry.npz", allow_pickle=False) as arr:
        if set(arr.files) != GEOMETRY_KEYS:
            raise ValueError("Unexpected fields in geometry bundle")
        geometry = dict(arr)
    values = []
    for frame in FRAMES:
        with np.load(directory / f"frame_{frame}.npz", allow_pickle=False) as arr:
            if (set(arr.files) != {"frame_id", "point_id", "uvwp"}
                    or not np.array_equal(arr["point_id"], ids)
                    or arr["frame_id"].shape != (n,) or not (arr["frame_id"] == frame).all()):
                raise ValueError(f"Invalid native point/frame pairing at {frame}")
            y = arr["uvwp"]
            if y.shape != (n, 4) or y.dtype != np.float32 or not np.isfinite(y).all():
                raise ValueError(f"Invalid noisy measurement array at {frame}")
            values.append(y)
    return xyz, np.stack(values, axis=1), depth, ids, geometry, FRAMES
