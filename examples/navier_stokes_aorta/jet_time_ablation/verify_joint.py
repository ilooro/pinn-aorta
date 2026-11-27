"""Check the actual space/time queries used in the matched joint PINN stages."""
import argparse
from pathlib import Path

import numpy as np

from ..neural10_data import read_json, sha, write_json
from ..neural_pinn.train import HIDDEN_TIMES, MIDPOINT_TIMES, OFFGRID_MARGIN


def distances(times):
    return np.abs(times[..., None] - HIDDEN_TIMES).min(axis=-1)


def verify(runs, reference, output):
    all_runs = {}
    first_state = {}
    schedules = {}
    all_queries_identical = True
    warm_reference = read_json(reference / "history.json")[:2]
    with np.load(reference / "collocation.npz", allow_pickle=False) as stencil:
        reference_geometry = {k: stencil[k] for k in ("xyz", "h")}
    for run in runs:
        cfg = read_json(run / "config.json")
        o = cfg["options"]
        midpoint = o.get("midpoint_times", False)
        if not (o["offgrid_times"] or midpoint):
            raise ValueError("Expected off-grid time selection")
        record = np.load(run / "pde_samples.npy", allow_pickle=False)
        bc = np.load(run / "boundary_times.npy", allow_pickle=False)
        if record.shape != (o["steps"], o["batch"], 3) or bc.shape != (o["steps"], 2*(o["data_batch"]//4)):
            raise ValueError(f"Unexpected number of queries in {run}")
        ids, t, other_t = np.moveaxis(record, -1, 0)
        rng = np.load(run / "warm_cpu_rng.npy", allow_pickle=False)
        with np.load(run / "collocation.npz", allow_pickle=False) as stencil:
            if any(not np.array_equal(stencil[k], v) for k, v in reference_geometry.items()):
                raise ValueError(f"Different spatial stencils in {run}")
        if np.any(ids != np.floor(ids)) or ids.min() < 0 or ids.max() >= len(reference_geometry["xyz"]):
            raise ValueError(f"Invalid geometry IDs in {run}")
        if not (np.all((t >= 4.10) & (t <= 4.20)) and np.all((other_t >= 4.10) & (other_t <= 4.20))
                and np.all((bc >= 4.10) & (bc <= 4.20)) and np.all(t[:, [0,5,10]] == [4.10,4.15,4.20])):
            raise ValueError(f"Inconsistent query times in {run}")
        expected_other = t + np.where(t - 1e-5 < 4.10, 1e-5, -1e-5).astype("f4")
        if not np.array_equal(other_t, expected_other):
            raise ValueError(f"Incorrect recorded derivative query in {run}")
        gaps = {name: float(distances(times).min()) for name, times in
                (("pde_center", t), ("pde_time_difference", other_t), ("inlet_and_outlet", bc))}
        if min(gaps.values()) <= OFFGRID_MARGIN:
            raise ValueError(f"Hidden time in training queries in {run}: {gaps}")
        if midpoint:
            if not np.array_equal(np.unique(t), MIDPOINT_TIMES) or not np.isin(bc, MIDPOINT_TIMES).all():
                raise ValueError("PDE centers or BC queries do not follow the prescribed time support")
            if min(gaps.values()) < .00499 - 2e-10:
                raise ValueError(f"Midpoint buffer around hidden times too small in {run}: {gaps}")
        state = {"geometry_indices_and_time_pairs": record, "boundary_times": bc, "warm_cpu_rng": rng}
        mode = "midpoints" if midpoint else "uniform_offgrid"
        if mode in schedules and any(not np.array_equal(state[k], v) for k, v in schedules[mode].items()):
            raise ValueError(f"Paired {mode} candidates used different schedules or warm RNG")
        schedules[mode] = state
        if first_state:
            if not np.array_equal(ids, first_state["geometry_indices_and_time_pairs"][:,:,0]) or not np.array_equal(rng, first_state["warm_cpu_rng"]):
                raise ValueError("Different spatial batches or warm RNG across time controls")
            all_queries_identical &= all(np.array_equal(state[k], v) for k,v in first_state.items())
        else:
            first_state = state
        gradients = read_json(run / "physics_gradient.json")
        for kind in ("continuity", "momentum", "delta_after_first_step"):
            if not all(np.isfinite(gradients[kind][k]) and gradients[kind][k] > 0 for k in ("main","slope","jet")):
                raise ValueError(f"Missing neural gradient/update: {run}, {kind}")
        freeze = read_json(run / "freeze.json")
        if freeze["model_sha256"] != sha(run / "model.pt") or freeze["config_sha256"] != sha(run / "config.json"):
            raise ValueError(f"Invalid frozen checkpoint or config: {run}")
        warm_result = read_json(run / "history.json")[:2]
        all_runs[run.name] = dict(gradient_audit=gradients, checkpoint_sha256=freeze["model_sha256"], mode=mode,
            source_sha256=cfg["source_sha256"], elapsed_s=freeze["elapsed_s"], min_hidden_gap_s=gaps,
            geometry_sites=len(reference_geometry["xyz"]), pde_centers=t.size,
            pde_derivative_queries=other_t.size, boundary_queries=bc.size,
            distinct_center_times=len(np.unique(t)), distinct_derivative_times=len(np.unique(other_t)),
            distinct_boundary_times=len(np.unique(bc)),
            pde_log_sha256=sha(run / "pde_samples.npy"), bc_log_sha256=sha(run / "boundary_times.npy"),
            warm_cpu_rng_sha256=sha(run / "warm_cpu_rng.npy"),
            warm_losses_exactly_match_reference=warm_result==warm_reference,
            anchor_and_slope_warm_fit=warm_result)
    write_json(output, dict(reference=str(reference), spatial_stencils_identical_to_reference=True,
                all_spatial_batches_and_warm_cpu_rng_identical=True if len(runs) > 1 else None,
                actual_paired_time_and_space_queries_identical=all_queries_identical if len(runs)>1 else None,
                no_hidden_time_joint_pde_or_boundary_queries=True,
                guard_s=OFFGRID_MARGIN, runs=all_runs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    verify(args.runs, args.reference, args.out)
