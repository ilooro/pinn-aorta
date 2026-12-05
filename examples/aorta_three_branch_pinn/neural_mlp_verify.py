"""Independently probe the deployed aorta neural correction, without opening CFD fields.

This is a CPU gradient and forward-pass check. The frozen scorer in neural10_eval.py
measures errors on the held-out times. Its full and neural-disabled runs must use the
same checkpoint, query sets and evaluation configuration.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn


def load_from(spec, checkpoint):
    module, function = spec.split(":")
    loader = getattr(importlib.import_module(module), function)
    return loader(checkpoint, torch.device("cpu")).eval()


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def matrix_digest(matrix):
    content = matrix.detach().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(content).hexdigest()


@torch.no_grad()
def midpoint_probe(network, seed):
    """Check the readout departs from affine interpolation of real decoder inputs."""
    features = torch.cat((network.positions, network.latent.weight), dim=-1)
    rows = torch.randperm(len(features), generator=torch.Generator().manual_seed(seed))[:64]
    left, right = features[rows].chunk(2)

    def decode(x):
        return network.readout(network.hidden(x))

    midpoint = decode((left + right) / 2)
    average = (decode(left) + decode(right)) / 2
    delta = (midpoint - average).abs().max().item()
    tolerance = 100 * torch.finfo(midpoint.dtype).eps * max(1, average.abs().max().item())
    return {"max_deviation": delta, "roundoff_tolerance": tolerance,
            "nonlinear": bool(np.isfinite(delta) and delta > tolerance)}


def sample_stencil(path, count, seed):
    with np.load(path, allow_pickle=False) as arrays:
        xyz = arrays["xyz"].reshape(-1, 3)
        step = arrays["h"].reshape(-1)
        if len(step) != len(xyz):
            raise ValueError("xyz and h must refer to the same collocation rows")
        # 'active' indexes the decoder grid, not the collocation rows.
        # Keep steps large enough for a float32 spatial-difference check.
        good = np.isfinite(xyz).all(axis=1) & np.isfinite(step) & (step >= 1.e-5)
        rng = np.random.default_rng(seed)
        rows = rng.choice(np.flatnonzero(good), size=count, replace=False)
        centers = torch.from_numpy(xyz[rows].astype("float32", copy=True))
        h = torch.from_numpy(step[rows].astype("float32", copy=True))[:, None]
    times = torch.tensor([4.11, 4.12, 4.13, 4.14, 4.16, 4.17, 4.18, 4.19])
    time_column = times[torch.arange(count) % len(times), None]
    return torch.cat([centers, time_column], dim=1), h, rows


def physical_probes(model, centers, h, dt, nu):
    queries = [centers]
    for dim in range(4):
        offset = torch.zeros_like(centers)
        offset[:, dim] = dt if dim == 3 else h[:, 0]
        queries.extend((centers + offset, centers - offset))
    fields = model(torch.cat(queries)).reshape(9, len(centers), 4)
    center = fields[0].double()
    plus = fields[1::2].double()
    minus = fields[2::2].double()
    h = h.double()
    space_grad = (plus[:3] - minus[:3]) / (2 * h)
    velocity_laplacian = ((plus[:3, :, :3] + minus[:3, :, :3] - 2 * center[:, :3]) / h.square()).sum(0)
    convection = torch.einsum("nj,jnc->nc", center[:, :3], space_grad[:, :, :3])
    # Use the actual float32 time offsets applied to the deployed predictor.
    time_span = (queries[7][:, 3] - queries[8][:, 3]).double()[:, None]
    u_t = (plus[3, :, :3] - minus[3, :, :3]) / time_span
    momentum = u_t + convection + space_grad[:, :, 3].T - nu * velocity_laplacian
    divergence = sum(space_grad[j, :, j] for j in range(3))
    return center, momentum, divergence


def audit(args):
    checkpoint = args.checkpoint.resolve(strict=True)
    full_model = load_from(args.loader, checkpoint)
    off_model = load_from(args.off_loader, checkpoint)
    network = full_model.get_submodule(args.network)
    layers = [(name, layer) for name, layer in network.named_modules() if isinstance(layer, nn.Linear)]
    if len(layers) < 2:
        raise ValueError("Expected a neural network with at least one hidden Linear layer and an output layer")
    hidden = layers[:-1]
    # A deployment loader may freeze its parameters. Re-enable derivatives only
    # on the tested matrices; no optimizer step is taken and no checkpoint is written.
    weights = [layer.weight.requires_grad_(True) for _, layer in hidden]
    centers, h, rows = sample_stencil(args.stencil, args.count, args.seed)
    center, mom, div = physical_probes(full_model, centers, h, args.dt, args.nu)
    with torch.no_grad():
        off = off_model(centers).double()
        contribution = center.detach() - off
    grad_norms = {}
    for label, loss in (("momentum", mom.square().mean()), ("continuity", div.square().mean())):
        grads = torch.autograd.grad(loss, weights, allow_unused=True, retain_graph=label == "momentum")
        grad_norms[label] = [float(torch.linalg.vector_norm(g.double())) if g is not None else 0.0 for g in grads]

    previous = None
    if args.pre_physics_state:
        previous = torch.load(args.pre_physics_state, map_location="cpu", weights_only=True)
    reports = []
    for index, (name, layer) in enumerate(hidden):
        weight = layer.weight.detach()
        record = {
            "layer": name, "shape": list(weight.shape), "sha256": matrix_digest(weight),
            **{k + "_gradient_l2": norms[index] for k, norms in grad_norms.items()},
        }
        if previous is not None:
            before = previous[name + ".weight"]
            record["before_physics_sha256"] = matrix_digest(before)
            record["weight_change_l2"] = float(torch.linalg.vector_norm(before.double() - weight.double()))
        reports.append(record)

    delta = contribution.detach()
    passed = bool(torch.isfinite(center).all() and torch.isfinite(off).all()
                  and torch.isfinite(mom).all() and torch.isfinite(div).all()
                  and delta.abs().max() > 0)
    for record in reports:
        for key in ("momentum_gradient_l2", "continuity_gradient_l2", "weight_change_l2"):
            if key in record:
                passed &= bool(np.isfinite(record[key]) and record[key] > 0)
    midpoint = midpoint_probe(network, args.seed)
    passed &= midpoint["nonlinear"]
    return {
        "decoder_midpoint_check": midpoint,
        "passed": passed, "checkpoint": str(checkpoint), "checkpoint_sha256": file_digest(checkpoint),
        "loader": args.loader, "off_loader": args.off_loader, "network": args.network,
        "modules": [{"path": k, "type": type(v).__name__} for k, v in network.named_modules()],
        "network_parameters": sum(p.numel() for p in network.parameters()),
        "hidden_matrices": reports, "nu_m2_s": args.nu, "dt_s": args.dt, "seed": args.seed,
        "collocation": str(args.stencil.resolve()), "collocation_sha256": file_digest(args.stencil),
        "geometry_rows": rows.tolist(), "sample_min_h_m": h.min().item(), "sample_max_h_m": h.max().item(),
        "momentum_rmse_m_s2": mom.detach().square().mean().sqrt().item(),
        "continuity_rmse_per_s": div.detach().square().mean().sqrt().item(),
        "on_minus_off_rms_Ux_Uy_Uz_p": delta.square().mean(dim=0).sqrt().tolist(),
        "on_minus_off_max_abs_Ux_Uy_Uz_p": delta.abs().amax(dim=0).tolist(),
        "pre_physics_state_sha256": file_digest(args.pre_physics_state) if args.pre_physics_state else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stencil", type=Path, required=True, help="Existing field-free jet collocation.npz")
    parser.add_argument("--out", type=Path, required=True)
    base = "examples.navier_stokes_aorta.neural_mlp_jet:"
    parser.add_argument("--loader", default=base + "load_model")
    parser.add_argument("--off-loader", default=base + "load_without_network")
    parser.add_argument("--network", default="jet_mlp")
    parser.add_argument("--pre-physics-state", type=Path, help="Optional naked network state_dict before the PDE phase")
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--seed", type=int, default=221173)
    parser.add_argument("--dt", type=float, default=0.0002)
    parser.add_argument("--nu", type=float, default=3.365e-6)
    args = parser.parse_args()
    if args.count < 8 or not 0 < args.dt < .009 or args.nu <= 0:
        parser.error("Use at least eight points, 0 < dt < 0.009 seconds, and positive nu")
    if args.out.exists():
        parser.error(f"Choose a fresh verification output path: {args.out}")
    torch.set_num_threads(2)
    report = audit(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(f"Gradient and forward audit {'passed' if report['passed'] else 'failed'}: {args.out}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
