"""Probe trained neural dependencies and physical gradients on field-free geometry."""
import argparse
import json
from pathlib import Path

import torch

from ..neural10_data import sha
from ..neural_mlp_verify import physical_probes, sample_stencil
from .field import load_model


def verify(checkpoint, stencil, seed=731):
    torch.set_num_threads(2)
    model = load_model(checkpoint).train()
    heads = {"main": model.main, "slope": model.slope, "jet": model.jet_mlp}
    layers = [model.main.net[0].weight, model.slope.net[0].weight, model.jet_mlp.hidden[0].weight]
    for weight in layers:
        weight.requires_grad_(True)
    coords, h, rows = sample_stencil(stencil, 64, seed)
    coords[:, 3] += .00037  # avoid knots in the independently supplied inlet waveform
    complete, momentum, divergence = physical_probes(model, coords, h, 1.e-5, 3.365e-6)
    gradients = {}
    for name, loss in [("momentum", momentum.square().mean()), ("continuity", divergence.square().mean())]:
        grads = torch.autograd.grad(loss, layers, retain_graph=name == "momentum")
        gradients[name] = {key: float(g.double().norm()) for key, g in zip(heads, grads)}
    with torch.no_grad():
        def muted(module, inputs, output):
            return torch.zeros_like(output)
        deltas = {}
        for name, head in heads.items():
            handle = head.register_forward_hook(muted)
            delta = complete - model(coords).double()
            deltas[name] = delta.square().mean(0).sqrt().tolist()
            handle.remove()
        handles = [head.register_forward_hook(muted) for head in heads.values()]
        remaining = model(coords).abs().max().item()
        for handle in handles:
            handle.remove()
        nonlinear = {}
        for key, head in [("main", model.main), ("slope", model.slope)]:
            ids = torch.randperm(head.code.num_embeddings, generator=torch.Generator().manual_seed(seed))[:1024]
            a, b = head.code(ids).chunk(2)
            mid = head.net((a + b) / 2)
            deviation = (mid - (head.net(a) + head.net(b)) / 2).norm()
            nonlinear[key] = float(deviation / mid.norm().clamp_min(1.e-12))
    ok = remaining == 0 and all(v > 0 for family in gradients.values() for v in family.values())
    return dict(checkpoint_sha256=sha(checkpoint), stencil_sha256=sha(stencil), seed=seed,
                rows=rows.tolist(), passed=ok, all_neural_heads_muted_max_abs=remaining,
                hidden_matrix_gradient_norms=gradients, ablation_delta_rms_uvwp=deltas,
                decoder_midpoint_relative_nonlinearity=nonlinear,
                momentum_rms_m_s2=float(momentum.detach().square().mean().sqrt()),
                divergence_rms_per_s=float(divergence.detach().square().mean().sqrt()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stencil", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    record = verify(args.checkpoint, args.stencil)
    with args.out.open("x", encoding="utf-8") as writer:
        json.dump(record, writer, indent=2, allow_nan=False)
    if not record["passed"]:
        raise SystemExit("A field bypass or disconnected physical gradient was detected")
