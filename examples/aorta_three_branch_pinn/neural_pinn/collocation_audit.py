"""Replay the frozen PINN's actual per-step physical sampling without accessing CFD fields."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ..neural10_data import read_json, sha, write_json
from .field import load_model


def audit(run, out):
    cfg = read_json(run / "config.json")["options"]
    freeze = read_json(run / "freeze.json")
    if sha(run / "config.json") != freeze["config_sha256"] or sha(run / "model.pt") != freeze["model_sha256"]:
        raise ValueError("Run or checkpoint changed since freeze")
    src = read_json(run / "collocation.json")
    with np.load(run / "collocation.npz", allow_pickle=False) as file:
        xyz, h = file["xyz"], file["h"]
    net = load_model(run / "model.pt", "cpu")
    torch.set_num_threads(2)
    edges = [0,10,25,50,100,200,500,np.inf]
    with torch.inference_mode():
        depth = torch.cat([net.depth(x) for x in torch.as_tensor(xyz).split(512)]).numpy()*1e6
    counts = np.histogram(depth, edges)[0]
    if np.any((h < 4e-6) | ~np.isfinite(h)) or not np.array_equal(counts, src["counts"]):
        raise ValueError("Frozen geometric cloud failed distance or stencil spacing verification")
    all_ids, all_times = [], []
    for step in range(freeze["steps"]):
        rng = np.random.default_rng(cfg["seed"] + 10000 + step)
        all_ids.extend(rng.integers(len(h), size=cfg["batch"]))
        time = rng.uniform(4.10, 4.20, size=cfg["batch"])
        time[:11] = np.arange(410, 421, dtype="f8") / 100
        all_times.extend(time)
    ids = np.asarray(all_ids)
    times = np.asarray(all_times)
    # The trainer uses the prescribed left derivative except in a narrow
    # neighborhood of the left end, where it switches to a forward difference.
    companion = times + np.where(times - 1e-5 < 4.10, 1e-5, -1e-5)
    if min(times.min(), companion.min()) < 4.10 or max(times.max(), companion.max()) > 4.20:
        raise ValueError("Temporal finite-difference companion outside registered interval")
    unique = np.unique(ids)
    record = dict(
        checkpoint_sha256=freeze["model_sha256"], configuration_sha256=freeze["config_sha256"],
        geometry_sha256=sha(run/"collocation.npz"), steps=freeze["steps"], batch=cfg["batch"],
        bins_um=[0,10,25,50,100,200,500,"inf"], pool_counts=counts.tolist(),
        sampled_visits=len(ids), visited_distinct_site_indices=len(unique),
        sampled_visits_by_band=np.histogram(depth[ids], edges)[0].tolist(),
        distinct_visited_site_indices_by_band=np.histogram(depth[unique], edges)[0].tolist(),
        unique_spatial_xyz_across_visits=len(np.unique(xyz[ids], axis=0)),
        minimum_visited_depth_um=float(depth[ids].min()), min_max_time_s=[times.min(), times.max()],
        min_max_temporal_companions_s=[companion.min(), companion.max()],
        smallest_uniform_time_s=float(times.reshape(freeze["steps"], -1)[:, 11:].min())
            if cfg["batch"] > 11 else None,
        visits_per_exact_frame={str(f): int(np.count_nonzero(times==f/100)) for f in range(410, 421)},
        continuous_samples=sum(times.size//freeze["steps"]-11 for _ in range(freeze["steps"])),
        h_min_max_um=[1e6*float(h[ids].min()),1e6*float(h[ids].max())],
        wall_distance="LocalFlow.depth on checkpoint wall triangles; units micrometres",
        sampling="PCG64 seeded independently for each step; centre index is sampled before the time.")
    write_json(out, record)
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    print(audit(args.run, args.out))
