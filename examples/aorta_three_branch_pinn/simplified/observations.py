"""Import measured native UVWP and point IDs without access to any reference flow field."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from ..neural10_data import sha, verify, write_json
from ..noisy_anchors.data import FRAMES
from .prepare import BASE_COUNT, DEFAULT_GEOMETRY, GEOMETRY_HASH


def import_observations(source, out, geometry=DEFAULT_GEOMETRY):
    for name, digest in GEOMETRY_HASH.items():
        verify(geometry/name, digest)
    with np.load(geometry/"spatial.npz", allow_pickle=False) as bank:
        xyz, depth, registered = (bank[k] for k in ("xyz", "distance_m", "point_id"))
    with np.load(source/"frame_410.npz", allow_pickle=False) as first:
        count = len(first["point_id"])
    if count not in (BASE_COUNT, len(registered)):
        raise ValueError("Expected one of the two registered observation geometries")
    expected = registered[:count]
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out/"spatial.npz", xyz=xyz[:count], distance_m=depth[:count], point_id=expected)
    for name in ("geometry.npz", "outlet_gate.json"):
        shutil.copyfile(geometry/name, out/name)
    for frame in FRAMES:
        with np.load(source/f"frame_{frame}.npz", allow_pickle=False) as data:
            ids, y = data["point_id"], data["uvwp"]
            if ids.shape != (count,) or ids.dtype.kind not in "iu" or y.shape != (count,4):
                raise ValueError(f"Invalid native measurements for {frame}")
            if "frame_id" in data and not np.all(data["frame_id"] == frame):
                raise ValueError(f"Wrong frame labels for {frame}")
            if not np.array_equal(ids, expected):
                order = np.argsort(ids)
                take = np.searchsorted(ids[order], expected)
                if (take >= count).any() or not np.array_equal(ids[order[take]], expected):
                    raise ValueError("Observation IDs differ from the registered spatial reserve")
                y = y[order[take]]
            y = y.astype("f4", copy=False)
            if not np.isfinite(y).all():
                raise ValueError(f"Nonfinite measured field in {frame}")
        np.savez(out/f"frame_{frame}.npz", frame_id=np.full(count, frame, "i2"), point_id=expected, uvwp=y)
    hashes = {p.name:sha(p) for p in sorted(out.iterdir())}
    write_json(out/"manifest.json", dict(format="aorta_noisy_native_v1", frames=FRAMES,
               native_points_per_frame=count, channels=["u","v","w","p/rho"],
               units=["m/s","m/s","m/s","m2/s2"], sha256=hashes))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    a = p.parse_args()
    import_observations(a.source, a.out, a.geometry)
