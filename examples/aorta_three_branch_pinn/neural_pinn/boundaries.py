"""Compare independently prescribed boundary conditions with admitted CFD patches."""
import argparse
import json
from pathlib import Path

import numpy as np

from examples.navier_stokes_aorta.inlet_profile import ContinuousInletProfile
from ..neural10_data import FRAMES, ROOT, write_json
from examples.navier_stokes_aorta.three_frame_prepare import NATIVE, read_mesh
from .data import OUTPUT


def boundary_audit(mode="three"):
    inlet_table = ROOT / "data/Aorta_ryzhov_01_refined/inlet/cont_param/transportProperties"
    profile = ContinuousInletProfile(inlet_table)
    result = {"frames": {}, "patch_values": "CFD native PointData at patch vertices",
              "units": {"velocity": "m/s", "kinematic_pressure": "m2/s2"}}
    for frame in FRAMES[mode]:
        row = {}
        for patch, field in (("aortaWall", "U"), ("outlet1", "p"), ("outlet2", "p"), ("inlet", "U")):
            file = NATIVE / patch / f"source_{frame / 100:.2f}.vtp"
            mesh = read_mesh(file, (field,))
            observed = np.asarray(mesh.point_data[field], dtype=np.float64)
            if not len(observed) or not np.isfinite(observed).all():
                raise ValueError(f"Invalid {field} on {file}")
            if patch == "inlet":
                xyz = mesh.points
                target = profile.velocity_np(xyz[:, 0], xyz[:, 1], frame/100)
            else:
                target = np.zeros_like(observed)
            diff = (observed-target).reshape(len(observed), -1)
            sizes = np.linalg.norm(diff, axis=1)
            row[patch] = {"points": len(observed), "field": field, "max_abs_error": float(sizes.max()),
                          "rms_error": float(np.sqrt(np.mean(sizes**2))),
                          "source": str(file.relative_to(ROOT))}
            if patch == "inlet":
                row[patch]["relative_to_prescription_pct"] = 100 * np.linalg.norm(diff) / np.linalg.norm(target)
        result["frames"][str(frame)] = row
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=FRAMES, default="three")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / (args.mode + "_boundary.json")
    write_json(destination, boundary_audit(args.mode))
    print(destination)
