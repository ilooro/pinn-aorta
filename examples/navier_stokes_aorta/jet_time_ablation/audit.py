"""Audit temporal knot placement and spatial coincidences using geometry only."""
import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from ..neural10_data import REPO, ROOT, read_json, verify, write_json


def knot_audit(frames, hidden, subdivisions):
    anchors = [Fraction(i, 100) for i in frames]
    knots = [lo + (hi-lo)*j/subdivisions for lo, hi in zip(anchors, anchors[1:])
             for j in range(1, subdivisions)]
    axis = sorted(anchors + knots)
    samples = {}
    for frame in hidden:
        t = Fraction(frame, 100)
        left = max(v for v in axis if v <= t)
        right = min(v for v in axis if v >= t)
        weight = (t-left)/(right-left) if left < right else Fraction(0)
        samples[str(frame)] = dict(left_s=float(left), right_s=float(right),
                                   weight_left=float(1-weight), weight_right=float(weight),
                                   nearest_knot_ms=float(1000*min(t-left, right-t)))
    return dict(knots_s=[float(x) for x in knots], internal_knots=len(knots), queries=samples,
                hits=[i for i in hidden if Fraction(i, 100) in knots])


def cover(points, targets):
    nearest, _ = cKDTree(points).query(targets)
    return dict(controls=len(targets), exact=int(np.sum(nearest == 0)),
                within_10_nm=int(np.sum(nearest <= 1e-8)),
                min_distance_m=float(nearest.min()))


def run(out):
    spec = read_json(Path(__file__).with_name("prereg.json"))
    verify(REPO / spec["protocol"], spec["protocol_sha256"])
    source = REPO / "artifacts/neural_field_20261123/model.pt"
    verify(source, spec["baseline_sha256"])
    checkpoint = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
    cfg = checkpoint["config"]
    forcing = checkpoint["state"]["table"][:, 0].tolist()
    if cfg["frames"] != spec["train"] or cfg["slabs"] != 12:
        raise ValueError("Unexpected checkpoint layout")
    raw = ROOT / "data/Aorta_ryzhov_01_refined_raw/inner"
    raw_times = [Fraction(p.stem.rsplit("_", 1)[-1]) for p in raw.glob("*.vtk")]
    start, end = Fraction(410, 100), Fraction(420, 100)
    interval = sorted(float(x) for x in raw_times if start <= x <= end)
    controls = {
        "native_lumen": (REPO/"artifacts/efficient_geometry/sobol.npz", "sites"),
        "projected_test": (REPO/"artifacts/efficient_geometry/sobol_wall.npz", "projected_xyz"),
        "native_wall": (ROOT/"data/Aorta_ryzhov_01_refined/near_wall_c/validation_geometry.npz", "points")
    }
    pools = {"jet_cold": REPO/"artifacts/neural10_20261120/jet_verified/collocation.npz",
             "joint": ROOT/"results/neural_pinn_20261123/compact20_wall180/collocation.npz"}
    spatial = {}
    for name, path in pools.items():
        with np.load(path, allow_pickle=False) as arc:
            xyz = arc["xyz"]
        row = {"collocation_centres": len(xyz)}
        for population, (file, key) in controls.items():
            with np.load(file, allow_pickle=False) as arc:
                row[population] = cover(xyz, arc[key])
        spatial[name] = row
    result = dict(registered_checkpoint_sha256=spec["baseline_sha256"], raw_times_s=interval,
                  prescribed_inlet_knots_s=[float(t) for t in forcing if 4.10 <= t <= 4.20],
                  jet_spatial_window_m=[cfg["zlo"], cfg["zhi"]],
                  knots={str(k): knot_audit(cfg["frames"], spec["development_hidden"], k) for k in (12,6,3)},
                  registered_known_frames=cfg["frames"], spatial_centre_coincidences=spatial,
                  scope="No CFD fields or errors read. Coordinate coincidence is tested on stencil centres.")
    write_json(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    run(parser.parse_args().out)
