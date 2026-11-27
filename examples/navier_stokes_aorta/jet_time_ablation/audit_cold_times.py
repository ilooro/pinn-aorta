"""Verify the cold jets' physical query times, matched initial weights and scaffold."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from ..neural10_data import REPO, read_json, sha, write_json


HISTORICAL = REPO / "artifacts/neural_mlp_20261123/jet_cold"
SOURCES = REPO / "artifacts/neural10_20261120"
HIDDEN = np.array([411, 412, 413, 414, 416, 417, 418, 419], dtype=np.float64) / 100


def legacy_times(config):
    """Reconstruct the original 12-cell quadrature from its frozen recipe."""
    opt, cfg = config["options"], config["model"]
    assert opt["points"] == 0 and cfg["slabs"] == 12
    anchors = np.asarray(cfg["frames"]) / 100
    centers = np.empty((opt["steps"], 12), dtype=np.float64)
    rng = np.random.default_rng(opt["seed"])
    for step in range(len(centers)):
        pair, segment = divmod(step, 2)
        if pair % 24 in (22, 23):
            fraction = float(pair % 24 - 22)
        elif pair % 3 == 0:
            fraction = .5
        else:
            fraction = float(rng.uniform(.1, .9))
        lo, hi = anchors[segment:segment + 2]
        centers[step] = lo + (np.arange(12) + fraction) * ((hi-lo) / 12)
    probes = centers + np.where(centers <= anchors[0] + 1e-12, 1e-5, -1e-5)
    return dict(time_s=centers, clock_derivative_time_s=probes)


def summarize_query(t):
    distance = np.abs(t[..., None] - HIDDEN)
    at_hidden = distance == 0
    return dict(count=int(t.size), minimum_separation_s=float(distance.min()),
                shape=list(t.shape), sha256_float64_c_order=hashlib.sha256(t.tobytes()).hexdigest(),
                exact_matches_per_hidden_frame=at_hidden.sum(axis=(0, 1)).tolist(),
                matching_steps=int(at_hidden.any(axis=(1, 2)).sum()),
                float32_matches=int((t.astype("f4")[..., None] == HIDDEN.astype("f4")).sum()),
                interval=[float(t.min()), float(t.max())])


def replay_comparison(directory):
    trial = torch.load(directory / "model.pt", mmap=True, map_location="cpu", weights_only=True)["state"]
    historical = torch.load(HISTORICAL / "model.pt", mmap=True, map_location="cpu", weights_only=True)["state"]
    if trial.keys() != historical.keys():
        raise ValueError("Historical and replay state tensors differ in layout")
    delta = {name: float((t - historical[name]).abs().max()) for name, t in trial.items()
             if not torch.equal(t, historical[name])}
    old = read_json(HISTORICAL / "history.json")
    new = read_json(directory / "history.json")
    if [row["step"] for row in old] != [row["step"] for row in new]:
        raise ValueError("Training log steps differ")
    differences = {key: max(abs(o[key]-n[key]) for o,n in zip(old,new))
                   for key in ("fraction","loss","mom","div","reg")}
    return dict(new_checkpoint_sha256=sha(directory / "model.pt"),
                old_checkpoint_sha256=sha(HISTORICAL / "model.pt"),
                state_tensor_count=len(trial), different_tensor_max_abs=delta,
                bitwise_identical_tensors=len(trial)-len(delta), logged_steps=len(old),
                log_max_abs_difference=differences)


def run(directory, out):
    base, job = read_json(HISTORICAL / "config.json"), read_json(directory / "config.json")
    midpoint = job["options"].get("midpoint_times", False)
    if midpoint:
        trace = []
        for step in range(job["options"]["steps"]):
            pair, seg = divmod(step, 2)
            bank = [4100+50*seg+d for d in (0, 5, 15, 25, 35, 45, 50)]
            trace.append([bank[j % len(bank)]/1000 for j in range(12*pair, 12*pair+12)])
        t = np.array(trace)
        expected = dict(time_s=t, clock_derivative_time_s=t+np.where(t <= 4.10 + 1e-12, 1e-5, -1e-5))
    else:
        expected = legacy_times(base)
    with np.load(directory / "physics_times.npz", allow_pickle=False) as actual:
        stats = {}
        for name, ref in expected.items():
            if not np.array_equal(actual[name], ref):
                raise ValueError(f"Time plan differs from its independent reconstruction for {name}")
            stats[name] = summarize_query(ref)
    before = torch.load(HISTORICAL / "before_physics.pt", map_location="cpu", weights_only=True)
    trial = torch.load(directory / "before_physics.pt", map_location="cpu", weights_only=True)
    shared = ("latent.weight", "positions", "hidden.0.weight", "hidden.0.bias",
              "hidden.2.weight", "hidden.2.bias")
    same_initial_tensors = [name for name in shared if torch.equal(before[name], trial[name])]
    if len(same_initial_tensors) != len(shared):
        raise ValueError("Different initialization of shared embeddings or hidden layers")
    all_initial_equal_to = None
    if job["model"]["slabs"] == base["model"]["slabs"]:
        if before.keys() != trial.keys() or any(not torch.equal(before[k], trial[k]) for k in trial):
            raise ValueError("12-subinterval replay used a different initial jet")
        all_initial_equal_to = "historical12"
    midpoint_counts = None
    if midpoint:
        unrestricted = torch.load(directory.parent / "jet3_cold/before_physics.pt",
                                  map_location="cpu", weights_only=True)
        if any(not torch.equal(trial[k], unrestricted[k]) for k in trial):
            raise ValueError("Midpoint and unrestricted K3 initializations differ")
        all_initial_equal_to = "jet3_cold"
        mid_times, counts = np.unique(expected["time_s"], return_counts=True)
        midpoint_counts = {f"{t:.3f}": int(n) for t, n in zip(mid_times, counts)}
    regular = read_json(SOURCES / "regular4/config.json")
    slope = read_json(SOURCES / "slopes_verified/config.json")
    provenance = {
        "frozen_spatial_anchors": sha(SOURCES / "regular4/anchors_0028.pt"),
        "anchor_data_manifest": sha(REPO / "artifacts/neural10/data/three.json"),
        "extra_data_manifest": sha(SOURCES / "extra_observations/manifest.json"),
        "slope_scaffold": sha(SOURCES / "slopes_verified/model.pt"),
        "slope_training_script": sha(Path(__file__).resolve().parents[1] / "neural10_slopes.py"),
        "physical_spatial_stencils": sha(SOURCES / "jet_verified/collocation.npz"),
    }
    if not (provenance["frozen_spatial_anchors"] == slope["start_sha256"]
            and provenance["anchor_data_manifest"] == regular["data_sha256"]
            and provenance["extra_data_manifest"] == regular["extra_manifest_sha256"]
            and provenance["slope_training_script"] == slope["source_sha256"]
            and provenance["slope_scaffold"] == base["slopes_sha256"] == job["slopes_sha256"]
            and provenance["physical_spatial_stencils"] == base["collocation_sha256"] == job["collocation_sha256"]
            and regular["frames"] == job["model"]["frames"] == [410, 415, 420]
            and base["teacher_sha256"] == job["teacher_sha256"] is None):
        raise ValueError("Unexpected scaffold or initializer provenance")
    replay = replay_comparison(directory) if job["model"]["slabs"] == 12 else None
    write_json(out, dict(historical_config_sha=sha(HISTORICAL / "config.json"), query_times=stats,
                         physical_times_identical_to_legacy=not midpoint,
                         midpoint_counts=midpoint_counts, matching_initial_tensors=same_initial_tensors,
                         all_initial_tensors_bitwise_equal_to=all_initial_equal_to,
                         hidden_frame_ids=[int(round(v*100)) for v in HIDDEN],
                         frames_used_to_fit_spatial_fields=regular["frames"],
                         time_difference_step_s=1e-5, neural_jet_slope="one-sided analytic in each linear cell",
                         slope_scaffold_method="Spatial derivatives of the three reconstructed anchor fields; "
                                               "one-sided time derivatives of the prescribed inlet basis at anchors.",
                         verified_lineage=provenance, numerical_replay=replay))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.directory, args.out)
