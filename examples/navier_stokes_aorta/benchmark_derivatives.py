"""Paired CUDA timings on C's saved network and disjoint training collocations.

python -m examples.navier_stokes_aorta.benchmark_derivatives
"""
import argparse
import copy
import hashlib
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from multipinn.neural_network import FFNN
from .efficient_derivatives import forward_residual
from .inlet_profile import ContinuousInletProfile, continuous_inlet_target
from .problem_norm_nn import reverse_residual
from .utils import BoundarySampler, Scaler


REPO = Path(__file__).resolve().parents[2]
DATA = REPO.parent / "data/Aorta_ryzhov_01_refined"
SOURCE = REPO.parent / "results/grey/FFNN_Constant_continuous_inlet_AD_near_wall_C"
METHODS = {"nested_ad": reverse_residual, "forward_laplacian": forward_residual}
SEED = 43118


def time_pairs(prepare, run, repeats):
    """Setup/reset occurs outside the timed region. Alternate which backend goes first."""
    records = {name: [] for name in METHODS}
    for i in range(2 + repeats):
        names = list(METHODS) if i % 2 == 0 else list(reversed(METHODS))
        for name in names:
            context = prepare()
            torch.cuda.synchronize()
            initial = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            run(METHODS[name], context)
            torch.cuda.synchronize()
            duration = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() - initial
            if i >= 2:
                records[name].append((duration, peak))
            del context
    summary = {}
    for name, record in records.items():
        elapsed, memory = zip(*record)
        summary[name] = dict(seconds=list(elapsed), median_seconds=statistics.median(elapsed),
                             peak_incremental_mib=max(memory) / 2**20)
    summary["speedup_median"] = summary["nested_ad"]["median_seconds"] / summary["forward_laplacian"]["median_seconds"]
    return summary


def difference(a, b):
    a, b = a.cpu().double().flatten(), b.cpu().double().flatten()
    delta = b - a
    return dict(max_absolute=float(delta.abs().max()), relative_l2=float(delta.norm() / a.norm().clamp_min(1e-30)))


def full_batch(source, data, ps, generator):
    """One fixed stochastic C-like update, from actual saved training rows."""
    states = source["sampling_state"]
    selected = {}
    for tag, i, n in (("inlet", 0, 256), ("wall", 1, 256), ("outlet", 2, 128), ("global", 5, 512)):
        selected[tag] = torch.randperm(len(states[i]["points"]), generator=generator)[:n]
    points = states[3]["points"]
    supervised_times = points[:, 3].unique(sorted=True)
    if not torch.allclose((supervised_times * ps.std[3].cpu() + ps.mean[3].cpu()),
                          torch.tensor([4.10, 4.15, 4.20]), rtol=0, atol=1e-6):
        raise ValueError("Unexpected supervised times in saved C states")
    grouped = [torch.where(points[:, 3] == t)[0] for t in supervised_times]
    selected["data"] = torch.cat([rows[torch.randperm(len(rows), generator=generator)[:128]] for rows in grouped])
    selected["layer"] = torch.randperm(len(source["layer_points"]), generator=generator)[:128]
    batch = {tag: states[i]["points"][selected[tag]].cuda()
             for tag, i in (("inlet", 0), ("wall", 1), ("outlet", 2), ("global", 5), ("data", 3))}
    batch["data_target"] = states[3]["values"][selected["data"]].cuda()
    batch["layer"] = source["layer_points"][selected["layer"]].cuda()
    # Keep the exact same seven-surface quadrature across repeated updates.
    # Only geometry, normals and areas enter the draw.
    q_times = 4.1 + .1 * torch.rand(4, generator=generator)
    q_xyz, q_normals, areas = [], [], []
    for patch in ("inlet", "outlet1", "outlet2", "slice1", "slice2", "slice3", "slice4"):
        folder = "inlet" if patch == "inlet" else ("outlet" if patch.startswith("outlet") else "slices")
        sampler = BoundarySampler(str(data / folder / f"{patch}_mesh.vtp"), torch.device("cpu"))
        xyz, normals = sampler.sample(128 * len(q_times))
        q_xyz.append(torch.cat((xyz, q_times.repeat_interleave(128)[:, None]), 1))
        q_normals.append(normals)
        areas.append(float(sampler.total_area))
    selected["flux_points_si"] = torch.stack(q_xyz)
    selected["flux_normals"] = torch.stack(q_normals)
    selected["flux_areas"] = torch.tensor(areas)
    batch["flux_x"] = ps.transform(torch.cat(q_xyz).cuda())
    batch["flux_normals"] = torch.stack(q_normals).cuda().view(7, 4, 128, 3)
    batch["flux_areas"] = torch.tensor(areas, device="cuda")
    return batch, selected


def full_update(model, optimizer, residual, b, ps, vs, profile, weights, alpha):
    optimizer.zero_grad(set_to_none=True)
    target = continuous_inlet_target(profile, b["inlet"], ps, vs)
    zero = -vs.mean / vs.std
    inlet = (model(b["inlet"])[:, :3] - target).square().mean(0)
    wall = (model(b["wall"])[:, :3] - zero[:3]).square().mean(0)
    outlet = (model(b["outlet"])[:, 3:] - zero[3:]).square().mean(0)
    obs = (model(b["data"]) - b["data_target"]).square().mean(0)
    u = vs.inverse_transform(model(b["flux_x"]))[:, :3].reshape(7, 4, 128, 3)
    q = (u * b["flux_normals"]).sum(-1).mean(-1) * b["flux_areas"][:, None]
    differences = torch.cat(((q[0] - q[1] - q[2])[None], q[0:1] - q[3:]))
    mass = (differences * 1e4).square().mean(1)
    pde = torch.stack(residual(model, b["global"].detach().requires_grad_(), point_scaler=ps, val_scaler=vs))
    loss = (torch.cat((inlet, wall, outlet, obs, mass, pde.square().mean(1))) * weights).sum()
    loss.backward()
    layer = torch.stack(residual(model, b["layer"].detach().requires_grad_(), point_scaler=ps, val_scaler=vs))
    extra = alpha * (layer.square().mean(1) * weights[-4:]).sum()
    extra.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
    optimizer.step()
    return (loss + extra).detach()


def benchmark(output, source_dir, data, repeats):
    if repeats < 3:
        raise ValueError("Use at least three timed pairs")
    output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    generator = torch.Generator().manual_seed(SEED)
    source_path = source_dir / "checkpoints/30000.pth"
    src = torch.load(source_path, weights_only=True, map_location="cpu")
    cfg = OmegaConf.load(source_dir / "used_config.yaml")
    ps, vs = [Scaler(4, "cuda").load(data / "scalers" / Path(cfg.paths[k]).name)
              for k in ("path_pnt_sc", "path_val_sc")]
    params = dict(OmegaConf.to_container(cfg.model.params), input_dim=4, output_dim=4)
    model = FFNN(**params).cuda()
    model.load_state_dict(src["model_state_dict"])
    weights = torch.tensor(src["training_signature"]["lambdas"], device="cuda")
    global_pool = src["sampling_state"][-1]["points"]
    kernel_ids = torch.randperm(len(global_pool), generator=generator)[:1024]
    fixed_points = global_pool[kernel_ids].cuda()
    report = dict(torch_version=str(torch.__version__), cuda_version=torch.version.cuda, device=torch.cuda.get_device_name(),
                  os=platform.platform(), repeats=repeats, warmups_each=2, dtype="float32", allow_tf32=False,
                  source=str(source_path), seed=SEED, kernels={})
    with source_path.open("rb") as stream:
        report["source_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    for size in (128, 512, 1024):
        p = fixed_points[:size].detach().requires_grad_()

        def prep():
            model.zero_grad(set_to_none=True)
            p.grad = None

        def kernel(method, _):
            eq = torch.stack(method(model, p, point_scaler=ps, val_scaler=vs))
            (eq.square().mean(1) * weights[-4:]).sum().backward()
            return eq.detach()

        try:
            result = time_pairs(prep, kernel, repeats)
            comparable = []
            for method in METHODS.values():
                prep()
                eq = kernel(method, None)
                gradient = torch.cat([par.grad.detach().flatten() for par in model.parameters()])
                comparable.append((eq.cpu(), gradient.cpu()))
            result["residual_difference"] = difference(comparable[0][0], comparable[1][0])
            result["parameter_gradient_difference"] = difference(comparable[0][1], comparable[1][1])
            print("PDE", size, result["speedup_median"], flush=True)
        except torch.OutOfMemoryError:
            result = {"status": "out_of_memory"}
        report["kernels"][size] = result
        prep()
        torch.cuda.empty_cache()

    b, selected = full_batch(src, data, ps, generator)
    selected["kernel_global_rows"] = kernel_ids
    np.savez_compressed(output / "matched_draws.npz", **{k: v.numpy() for k, v in selected.items()})
    profile = ContinuousInletProfile(data / "inlet/cont_param/transportProperties").cuda()
    initial = torch.cat([v.flatten() for v in src["model_state_dict"].values()]).cpu()

    def restore():
        model.zero_grad(set_to_none=True)
        model.load_state_dict(src["model_state_dict"])
        optimizer = torch.optim.Adam(model.parameters())
        optimizer.load_state_dict(copy.deepcopy(src["optimizer_state_dict"]))
        return optimizer

    def update(method, optimizer):
        return full_update(model, optimizer, method, b, ps, vs, profile, weights, src["alpha"])

    result = time_pairs(restore, update, repeats)
    updates, losses = [], []
    for method in METHODS.values():
        optimizer = restore()
        losses.append(float(update(method, optimizer)))
        updated = torch.cat([v.detach().cpu().flatten() for v in model.state_dict().values()])
        updates.append(updated - initial)
    result.update(weight_change_difference=difference(*updates), loss_before_updates=losses,
                  reference_update_l2=float(updates[0].double().norm()), alpha=float(src["alpha"]),
                  batch_counts=dict(inlet=256, wall=256, outlet=128, data_per_known_time=128, global_pde=512,
                                    layer_pde=128, flux_points_per_surface_time=128, flux_times=4, flux_surfaces=7))
    report["full_update"] = result
    (output / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Full update", result["speedup_median"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=REPO / "artifacts/efficient_derivatives")
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    benchmark(args.output, args.source, args.data, args.repeats)
