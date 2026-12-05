import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .anchors import fit_anchors
from .model import AortaFlow
from .physics import (
    build_averages,
    build_operators,
    frame_quadrature,
    normalized_positions,
    physics_terms,
    training_fraction,
)
from .pressure import coarse_pressure
from .slopes import fit_slopes, project_slopes
from .spline_fit import spline_nodes


def save_checkpoint(path, data):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def fit_background(data, out, device):
    print("Fitting anchor fields", flush=True)
    with threadpool_limits(1):
        net, xyz, observed = fit_anchors(data)
        print("Fitting pressure", flush=True)
        pressure, _ = coarse_pressure(
            net, xyz, np.ascontiguousarray(observed[:, :, 3]), spline_nodes(net)[0], paired_order=True
        )
        with torch.no_grad():
            net.coefficients[1:, :, :, 3] = torch.from_numpy(pressure)[:, None, :]
    del observed, xyz
    net.to(device)
    print("Fitting temporal derivatives", flush=True)
    stencil = data / "slope_stencils.npz"
    with threadpool_limits(2):
        fit_slopes(net, stencil, device)
    print("Projecting temporal derivatives", flush=True)
    with threadpool_limits(1):
        project_slopes(net, stencil, device)
    net.cpu()
    save_checkpoint(out, {"kind": "neural10_spline", "config": net.config, "state": net.state_dict()})


def fit_decoder(data, background, out, steps, device, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    saved = torch.load(background, map_location="cpu", weights_only=True)
    if saved["kind"] != "neural10_spline" or saved["config"]["harmonics"] != 2:
        raise ValueError("Expected a fitted background")
    base, state = saved["config"], saved["state"]
    grid = {key: base["coarse_" + key] for key in ("origin", "shape", "spacing")}
    layout = json.loads((data / "jet_grid.json").read_text(encoding="utf-8"))
    cap = json.loads((data / "outlets.json").read_text(encoding="utf-8"))
    config = dict(base)
    config.update(layout, background_grid=grid, cap=cap, width=80, latent_size=20, slabs=12)
    with np.load(data / "jet_stencils.npz", allow_pickle=False) as sites:
        active, xyz, h = sites["active"].astype(np.int64), sites["xyz"], sites["h"]
    if np.min(xyz[:, 2] - h.ravel()) - np.max(np.asarray(cap["vertices"])[:, 2]) <= cap["width_m"]:
        raise ValueError("Training stencils intersect the outlet pressure gate")
    scale = torch.tensor([0.08, 0.08, 0.12, 0.015]).repeat(2 * (config["slabs"] - 1), 1)
    model = AortaFlow(
        config, state, torch.from_numpy(active), normalized_positions(active, config["coarse_shape"]), scale
    )
    with torch.no_grad():
        model.coefficients.copy_(state["coefficients"])
        model.background_weights.copy_(state["bubbles"])
    del saved, state
    model.to(device).train()
    print("Building physics operators", flush=True)
    operators = build_operators(model, xyz, h, active, device)
    smoothing = build_averages(xyz, operators[-1], 1.35, 8192, 96, seed, device, curl_weight=0.3)
    opt = torch.optim.Adam(model.jet_mlp.parameters(), lr=0.004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0006)
    for step in range(steps):
        pair, segment = divmod(step, 2)
        fraction = training_fraction(pair, rng)
        times = None
        if pair % 48 == 0:
            times = torch.as_tensor(frame_quadrature(segment), device=device, dtype=torch.float64)
        momentum, divergence, reg = physics_terms(
            model, operators, segment, fraction, 12, times, smoothing=smoothing, strong_fraction=0.1
        )
        loss = momentum + 0.8 * divergence + 0.005 * reg
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at step {step + 1}")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()
        if step == 0 or (step + 1) % 100 == 0 or step + 1 == steps:
            print(f"{step + 1}/{steps}  loss={loss.item():.6g}", flush=True)
    save_checkpoint(
        out, {"kind": "global_anchor_pinn", "config": config, "state": model.cpu().state_dict()}
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/train"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--background", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    background = args.background
    if background is None:
        background = args.out / "background.pt"
        fit_background(args.data, background, args.device)
    fit_decoder(args.data, background, args.out / "model.pt", args.steps, args.device, args.seed)


if __name__ == "__main__":
    main()
