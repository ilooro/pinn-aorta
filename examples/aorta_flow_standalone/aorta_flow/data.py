import numpy as np

FRAMES = (410, 415, 420)


def load_observations(directory):
    with np.load(directory / "spatial.npz", allow_pickle=False) as spatial:
        xyz, depth, ids = (spatial[key] for key in ("xyz", "distance_m", "point_id"))
    if xyz.shape != (len(ids), 3) or depth.shape != ids.shape or len(np.unique(ids)) != len(ids):
        raise ValueError("Inconsistent observation coordinates or point IDs")
    if not np.isfinite(xyz).all() or not np.all(np.isfinite(depth) & (depth > 0)):
        raise ValueError("Invalid spatial observations")
    fields = []
    for frame in FRAMES:
        with np.load(directory / f"frame_{frame}.npz", allow_pickle=False) as data:
            if not np.array_equal(data["point_id"], ids) or not np.all(data["frame_id"] == frame):
                raise ValueError(f"Point or frame IDs differ for {frame}")
            values = data["uvwp"]
            if values.shape != (len(xyz), 4) or values.dtype != np.float32 or not np.isfinite(values).all():
                raise ValueError(f"Invalid field at {frame}")
            fields.append(values)
    with np.load(directory / "wall.npz", allow_pickle=False) as wall:
        geometry = {name: wall[name] for name in ("wall_vertices", "wall_faces")}
    return xyz, np.stack(fields, axis=1), depth, geometry
