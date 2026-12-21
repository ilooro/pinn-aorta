"""File contract shared by preparation and fitting."""
import hashlib
import json
import os
from pathlib import Path

INPUT = Path(os.environ.get("SHAPE_FLOW_INPUT", "data/input")).resolve()
RAW = Path(os.environ.get("SHAPE_FLOW_RAW", "data/raw")).resolve()
ANCHORS = (410, 415, 420)
BC = INPUT / "boundary.json"
INERTANCE = INPUT / "unit.pt"
GEOMETRY_FILES = (INPUT / "geometry.npz", INPUT / "wall_distance.npz",
                  INPUT / "slab_omitted.npz", BC)


def boundary_config():
    bc = json.loads(BC.read_text(encoding="utf-8-sig"))
    for key in ("area", "us", "nu", "t_u", "phi_R"):
        if key not in bc:
            raise ValueError(f"Missing {key} in {BC}")
    return bc


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
