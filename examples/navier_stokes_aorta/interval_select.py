"""Rank PINNs from held development labels and off-grid, field-free physics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .efficient_evaluate import C_RUN, REPO, PhysicalC, digest, errors, metrics, predict, write_rows
from .efficient_reduced import NU, Wall, geometry


ROOT = REPO.parent
DATA = ROOT / "data/Aorta_ryzhov_01_refined"
BASE = REPO / "artifacts/aorta_20261119"
TIMES = (4.1037, 4.1261, 4.1463, 4.1617, 4.1883, 4.1961)


def reference(device):
    path = ROOT / "results/grey" / C_RUN / "checkpoints/30000.pth"
    return PhysicalC(path, DATA, device).eval()


def read_dev(directory, kind, frame):
    with np.load(directory / f"dev_{kind}_{frame}.npz", allow_pickle=False) as z:
        return z["xyz"], np.column_stack((z["U"], z["p"]))


def physics_probes(directory):
    """Derive sites only from reserved DEVELOPMENT coordinates at the first anchor."""
    wall_mesh = geometry(ROOT / "plots/source_dense_4.10_4.20/aortaWall/source_4.10.vtp").triangulate()
    wall = Wall(wall_mesh.points, wall_mesh.faces)
    caps = [geometry(DATA / folder / f"{cap}_mesh.vtp").points for folder, cap in
            (("inlet", "inlet"), ("outlet", "outlet1"), ("outlet", "outlet2"))]
    sets = {}
    rng = np.random.default_rng(2026111907)
    for zone, kind in (("bulk", "projected"), ("layer", "native")):
        xyz, _ = read_dev(directory, kind, 410)
        d = wall.depths(xyz)
        keep = np.ones(len(d), dtype=bool)
        if zone == "bulk":
            keep &= d > .0005
        for cap in caps:
            # Small offsets may cross a planar open end even when the closest
            # vertex on that cap is far away. Exclude probes near its plane.
            unit = np.linalg.svd(cap - cap.mean(0), full_matrices=False)[2][-1]
            keep &= np.abs((xyz - cap.mean(0)) @ unit) > .00012
        ids = rng.choice(np.flatnonzero(keep), min(320, int(keep.sum())), replace=False)
        sets[zone] = xyz[ids], np.minimum(d[ids] * .25, .00004 if zone == "layer" else .00008)
    return sets


def physics(model, probes, device):
    results = {}
    for zone, (xyz, h) in probes.items():
        n = len(xyz)
        shifts = np.eye(3)[None] * h[:, None, None]
        sites = np.concatenate((xyz, (xyz[:, None]+shifts).reshape(-1,3),
                                 (xyz[:, None]-shifts).reshape(-1,3)))
        momenta, divergences = [], []
        for t in TIMES:
            fields = predict(model, sites, t, device, 4096)
            y = fields[:n]
            plus, minus = fields[n:].reshape(2, n, 3, 4)
            jac = (plus - minus) / (2*h[:, None, None])
            lap = ((plus[:, :, :3]-y[:, None, :3]) + (minus[:, :, :3]-y[:, None, :3])).sum(1) / h[:, None]**2
            ut = (predict(model, xyz, t+.0001, device, 4096)[:, :3] -
                  predict(model, xyz, t-.0001, device, 4096)[:, :3]) / .0002
            mom = ut + (jac[:, :, :3] * y[:, :3, None]).sum(1) + jac[:, :, 3] - NU*lap
            momenta.append(np.sum(mom**2, axis=1))
            divergences.append(np.trace(jac[:, :, :3], axis1=1, axis2=2)**2)
        results[zone+"_momentum_rms"] = float(np.sqrt(np.mean(momenta)))
        results[zone+"_divergence_rms"] = float(np.sqrt(np.mean(divergences)))
    return results


def collect(model, directory, frames, device):
    frame_rows, pooled = [], {}
    for kind in ("projected", "native"):
        scores = []
        for f in frames:
            xyz, truth = read_dev(directory, kind, f)
            p = predict(model, xyz, f/100, device, 4096)
            sums = errors(truth.astype(np.float64), p)
            scores.append(sums)
            frame_rows.append(dict(kind=kind, frame=f, **metrics(sums.copy())))
        pooled[kind] = metrics({k: sum(row[k] for row in scores) for k in scores[0]})
    return frame_rows, pooled


def score(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.model:
        from .interval_training import load_model
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.midpoint:
        if not args.model:
            raise ValueError("Supply at least one endpoint-only model.")
        all_frames = []
        for name, path in args.model:
            model = load_model(Path(path), args.device)
            frames, _ = collect(model, args.data/"midpoint", (415,), args.device)
            all_frames.extend(dict(name=name, **row) for row in frames)
        args.output.mkdir(parents=True)
        write_rows(args.output/"midpoint.csv", all_frames)
        return
    probes = physics_probes(args.data / "three")
    rows, all_frames = [], []
    c_model = reference(args.device)
    c_frames, c_pooled = collect(c_model, args.data/"three", (410,415,420), args.device)
    c_physics = physics(c_model, probes, args.device)
    args.output.mkdir(parents=True)
    np.savez(args.output/"probes.npz", times=TIMES, **{z: xy for z,(xy,h) in probes.items()},
             **{z+"_h": h for z,(xy,h) in probes.items()})
    for name, path in [("C", None), *args.model]:
        if path is None:
            frames, pooled, diagnostics = c_frames, c_pooled, c_physics
        else:
            model = load_model(Path(path), args.device)
            frames, pooled = collect(model, args.data/"three", (410,415,420), args.device)
            diagnostics = physics(model, probes, args.device)
        all_frames.extend(dict(name=name, **r) for r in frames)
        excess = max(0., max(100*(r[field+"_relative_l2"] - c[field+"_relative_l2"])-.50
                             for r,c in zip(frames,c_frames) if r["kind"] == "projected"
                             for field in ("U","p")))
        def ratio(k, field):
            return pooled[k][field+"_relative_l2"]/c_pooled[k][field+"_relative_l2"]
        score_value = (.35*ratio("projected","U") + .35*ratio("native","U") +
                       .15*ratio("projected","p") + .15*diagnostics["layer_momentum_rms"]/c_physics["layer_momentum_rms"])
        row = dict(name=name, checkpoint=path or "", sha256=digest(Path(path)) if path else "",
                   score=score_value, gate_excess_pp=excess, **diagnostics,
                   **{k+"_"+f+"_pct":100*v[f+"_relative_l2"] for k,v in pooled.items() for f in ("U","p")})
        rows.append(row)
        print(json.dumps(row), flush=True)
    write_rows(args.output/"ranking.csv", rows)
    write_rows(args.output/"development_frames.csv", all_frames)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", nargs=2, metavar=("NAME","CHECKPOINT"), default=[])
    parser.add_argument("--data", type=Path, default=BASE/"data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--midpoint", action="store_true",
                        help="Evaluate endpoint-only models on the independent 4.15 s development pack.")
    score(parser.parse_args())
