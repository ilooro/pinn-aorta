"""Measure wall-depth coverage and replay the selected model's actual collocation clock."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .neural10_data import SOURCE, sha, write_json
from .neural10_slabs import load_model


def report(run, slopes, out):
    opt = json.loads((run / "config.json").read_text())["options"]
    if not opt["jet"]:
        raise ValueError("Expected the local space-time training stage")
    model = load_model(run / "model.pt", "cpu")
    torch.set_num_threads(2)
    edges = np.array([0, 10, 25, 50, 100, 200, 500, np.inf])
    counts = {}
    for key, folder in (("global", slopes), ("local", run)):
        with np.load(folder / "collocation.npz") as data:
            points = data["xyz"]
        with torch.inference_mode():
            depth = np.concatenate([model.depth(p).numpy() for p in torch.from_numpy(points).split(1024)])
        counts[key] = np.histogram(depth * 1e6, edges)[0].tolist()
    rng = np.random.default_rng(opt["seed"])
    with np.load(SOURCE / "data/geometry.npz") as geo, np.load(SOURCE / "dense/spatial_ids.npz") as dense:
        centres = []
        for xyz, budget in ((geo["bulk_xyz"], opt["bulk"]), (dense["xyz"], opt["native"]), (geo["layer_xyz"], opt["layer"])):
            valid = xyz[(xyz[:, 2] > opt["zlo"]) & (xyz[:, 2] < opt["zhi"])]
            centres.append(valid[rng.choice(len(valid), min(len(valid), budget), replace=False)])
        sampled = {"xyz": np.vstack(centres)}
        for patch in ("inlet", "outlet"):
            xyz = geo[patch + "_xyz"]
            sampled[patch] = xyz[rng.choice(len(xyz), 1024, replace=False)]
    with np.load(run / "collocation.npz") as data:
        if not all(np.array_equal(data[k], a) for k, a in sampled.items()):
            raise ValueError("Replay differs from the accepted sites of the selected run")
    frames = model.config["frames"]
    clock = []
    for a, b in zip(frames, frames[1:]):
        dt = (b / 100 - a / 100) / opt["slabs"]
        knots = torch.linspace(a / 100, b / 100, opt["slabs"] + 1, dtype=torch.float64).numpy()
        for step in range(opt["steps"]):
            fraction = .5 if step % 3 == 0 else rng.uniform(.1, .9)
            if step % 24 == 22:
                fraction = 0.
            if step % 24 == 23:
                fraction = 1.
            clock.append(knots[:-1] + fraction * dt)
    restart = torch.load(run / "resume.pt", map_location="cpu", weights_only=True)
    if rng.bit_generator.state != json.loads(restart["rng_json"]):
        raise ValueError("Replayed clock failed the saved final RNG state check")
    times = np.array(clock)
    result = dict(checkpoint_sha256=sha(run / "model.pt"), bins_um=["0-10", "10-25", "25-50", "50-100",
                  "100-200", "200-500", "500+"], centres_by_depth=counts, updates=len(times),
                  time_values_per_update=opt["slabs"], min_time_s=float(times.min()), max_time_s=float(times.max()),
                  unique_times_rounded_1ps=len(np.unique(times.round(12))),
                  exact_centisecond_visits={str(i): int(np.isclose(times, i / 100, atol=1e-12, rtol=0).sum())
                                            for i in range(frames[0], frames[-1] + 1)},
                  final_pcg64_state_verified=True, spatial_draws_verified=True)
    write_json(out, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "slopes", "out"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    report(args.run, args.slopes, args.out)
