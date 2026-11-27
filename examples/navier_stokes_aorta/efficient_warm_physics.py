"""Anchor-preserving velocity correction fitted on physics and analytic flow only.

The frozen warm model supplies p and the reference trajectory. The new
coefficients minimize continuity and all terms of incompressible momentum,
including advection of the correction by itself. Spatial feature derivatives
and frozen-model derivatives are computed once per collocation site.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .dataset_indices import load_index_splits, load_pde_points
from .efficient_warm import DATA, OUTPUT as WARM_OUTPUT, REPO, sha256, warm_model_from_payload
from .inlet_profile import ContinuousInletProfile
from .utils import BoundarySampler


OUTPUT = REPO / "artifacts/efficient_warm_physics"
SEED = 20261119
NU = 0.0035 / 1040


def smootherstep(z):
    z = z.clamp(0, 1)
    return z.pow(3) * (10 - 15 * z + 6 * z.square())


def interval(t):
    position = ((t.double() - 4.1) * 100).to(t.dtype).clamp(0, 10)
    # Preserve the analytic derivative while mapping float32 snapshot times
    # exactly to their knots. This gives identically zero anchor corrections.
    delta = position.round() - position
    position = position + torch.where(delta.abs() < 3e-5, delta, 0).detach()
    left = position.long().clamp(max=9)
    return left, position - left


class CorrectedFlow(nn.Module):
    def __init__(self, warm, omega):
        super().__init__()
        self.warm = warm.requires_grad_(False)
        self.register_buffer("omega", omega)
        self.coeff = nn.Parameter(omega.new_zeros(8, 1 + 2 * omega.shape[1], 3))

    def spatial(self, xyz, derivatives=False):
        distance = self.warm.distance(xyz)
        gate = smootherstep((distance - 0.0003) / 0.0010)
        gate = gate * smootherstep((-0.000499998 - xyz[:, 2]) / 0.003)
        phase = (xyz - self.warm.xmean[:3]) @ self.omega
        sin, cos = phase.sin(), phase.cos()
        base = torch.cat((torch.ones_like(phase[:, :1]), sin, cos), 1)
        f = gate[:, None] * base
        if not derivatives:
            return f
        dg = torch.autograd.grad(gate.sum(), xyz, create_graph=True)[0]
        lap_gate = sum(torch.autograd.grad(dg[:, i].sum(), xyz, retain_graph=True)[0][:, i] for i in range(3))
        bgrad = torch.cat((torch.zeros_like(xyz[:, None, :]), cos[:, :, None] * self.omega.T,
                           -sin[:, :, None] * self.omega.T), 1)
        square = self.omega.square().sum(0)
        blap = torch.cat((torch.zeros_like(phase[:, :1]), -sin * square, -cos * square), 1)
        grad = dg[:, None, :] * base[:, :, None] + gate[:, None, None] * bgrad
        lap = lap_gate[:, None] * base + 2 * (dg[:, None, :] * bgrad).sum(-1) + gate[:, None] * blap
        return f, grad, lap

    def nodes(self):
        zero = torch.zeros_like(self.coeff[:1])
        return torch.cat((zero, self.coeff[:4], zero, self.coeff[4:], zero), 0)

    def at_time(self, t):
        left, fraction = interval(t)
        nodes = self.nodes()
        first = nodes[left]
        change = nodes[left + 1] - first
        return first + fraction[:, None, None] * change, 100 * change

    def forward(self, xyzt):
        base = self.warm(xyzt)
        f = self.spatial(xyzt[:, :3])
        coeff, _ = self.at_time(xyzt[:, 3])
        velocity = base[:, :3] + (f[:, :, None] * coeff).sum(1)
        return torch.cat((velocity, base[:, 3:4]), 1)


def load_model(checkpoint, device="cpu"):
    stored = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if stored["version"] != 1:
        raise ValueError("Unsupported physics-correction checkpoint")
    model = CorrectedFlow(warm_model_from_payload(stored["warm"]), stored["omega"])
    model.coeff.data.copy_(stored["coeff"])
    return model.to(device).eval()


def collocations(ntrain, ndev):
    rng = np.random.default_rng(SEED)
    _, metadata, _ = load_index_splits(DATA)
    xyz = load_pde_points(DATA, metadata)
    with np.load(DATA / "near_wall_c/global_valid_mask.npz") as mask:
        permitted = np.flatnonzero(mask["valid"])
    ids = rng.choice(permitted, size=ntrain + ndev, replace=False)
    # Independent space and time samples, balanced across the ten inlet segments.
    def times(n):
        return 4.10 + (rng.permutation(np.arange(n)) % 10 + rng.uniform(0.03, 0.97, n)) * 0.01
    t = np.r_[times(ntrain), times(ndev)]
    return np.column_stack((xyz[ids], t)).astype(np.float32), ids


def prepare_pde(model, coords):
    """Cache exact warm derivatives and analytic feature derivatives in SI units."""
    out = []
    for chunk in coords.split(64):
        x = chunk.detach().clone().requires_grad_()
        fields = model.warm(x)
        jac = torch.stack([torch.autograd.grad(fields[:, j].sum(), x, create_graph=True)[0]
                           for j in range(4)], dim=1)
        lap = torch.stack([sum(torch.autograd.grad(jac[:, j, i].sum(), x, retain_graph=True)[0][:, i]
                               for i in range(3)) for j in range(3)], dim=1)
        u = fields[:, :3]
        ju = jac[:, :3, :3]
        momentum = jac[:, :3, 3] + (ju * u[:, None]).sum(-1) - NU * lap + jac[:, 3, :3]
        divergence = ju.diagonal(dim1=1, dim2=2).sum(1)
        feature = model.spatial(chunk[:, :3].detach().clone().requires_grad_(), derivatives=True)
        out.append([v.detach() for v in (u, ju, momentum, divergence, x[:, 3], *feature)])
    result = tuple(torch.cat(v) for v in zip(*out))
    if not all(torch.isfinite(v).all() for v in result):
        raise ValueError("Nonfinite PDE or feature derivative in collocations")
    return result


def pde_terms(model, data):
    u, ju, residual, divergence, t, f, grad, lap = data
    coeff, dt_coeff = model.at_time(t)
    du = torch.einsum("nk,nkc->nc", f, coeff)
    dt_u = torch.einsum("nk,nkc->nc", f, dt_coeff)
    j_du = torch.einsum("nkj,nkc->ncj", grad, coeff)
    lap_u = torch.einsum("nk,nkc->nc", lap, coeff)
    residual = residual + dt_u + (ju * du[:, None]).sum(-1) + (j_du * (u + du)[:, None]).sum(-1) - NU * lap_u
    divergence = divergence + j_du.diagonal(dim1=1, dim2=2).sum(1)
    return residual, divergence, du


@torch.no_grad()
def flux_quadrature(model, device, count=1536):
    law = ContinuousInletProfile(DATA / "inlet/cont_param/transportProperties")
    times = torch.linspace(4.105, 4.195, 10, device=device)
    desired = torch.as_tensor(law.flow(times.cpu().double().numpy()), device=device, dtype=times.dtype)
    target_area = law.area
    base_flux = -desired / target_area
    moment = 0
    xyz_sets = []
    for outlet in ("outlet1", "outlet2"):
        sampler = BoundarySampler(str(DATA / "outlet" / f"{outlet}_mesh.vtp"), torch.device(device))
        xyz, normals = sampler.sample(count)
        xyz_sets.append(xyz.cpu().numpy())
        ratio = float(sampler.total_area / target_area)
        f = model.spatial(xyz)
        moment = moment + (f.T @ normals) * (ratio / count)
        for i, t in enumerate(times):
            points = torch.cat((xyz, t.expand(len(xyz), 1)), 1)
            velocity = model.warm(points)[:, :3]
            base_flux[i] += (velocity * normals).sum(1).mean() * ratio
    return (times, base_flux, moment), xyz_sets


def robust(x, scale):
    return 2 * scale**2 * (torch.sqrt(1 + (x / scale).square()) - 1).mean()


def objective(model, pde, flux):
    momentum, div, du = pde_terms(model, pde)
    times, base_flux, moment = flux
    coeff, _ = model.at_time(times)
    outlet = base_flux + (coeff * moment).sum((1, 2))
    # 45/s penalizes velocity excursions; 200/s converts area-normalized flux
    # to acceleration units. Huber-like penalties limit isolated wall outliers.
    loss = robust(momentum, 12) + 3 * robust(div, 8) + (45 * du).square().mean() + (200 * outlet).square().mean()
    metrics = (momentum.square().sum(1).mean().sqrt(), div.square().mean().sqrt(),
               du.square().sum(1).mean().sqrt(), outlet.square().mean().sqrt())
    return loss, metrics


def fit(output, warm_path, device, steps=1600, ntrain=10000, ndev=2000):
    started = time.perf_counter()
    if min(steps, ntrain, ndev) < 1:
        raise ValueError("Counts must be positive")
    output.mkdir(parents=True, exist_ok=True)
    if any((output / f).exists() for f in ("model.pt", "fit.json", "physics_sites.npz")):
        raise FileExistsError(f"Choose a fresh output directory: {output}")
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    raw = torch.load(warm_path, map_location="cpu", weights_only=True)
    warm = warm_model_from_payload(raw)
    omega = torch.randn(3, 36) * torch.linspace(0.5, 5.0, 36) / warm.xstd[:3, None]
    model = CorrectedFlow(warm, omega).to(device)
    sites, ids = collocations(ntrain, ndev)
    pde = prepare_pde(model, torch.from_numpy(sites).to(device))
    fit_flux, fit_outlets = flux_quadrature(model, device)
    dev_flux, dev_outlets = flux_quadrature(model, device)
    np.savez_compressed(output / "physics_sites.npz", sites=sites, pde_reserve_id=ids, ntrain=ntrain,
                        train_outlets=np.stack(fit_outlets), dev_outlets=np.stack(dev_outlets))
    prepared = time.perf_counter()
    train_data = [v[:ntrain] for v in pde]
    dev_data = [v[ntrain:] for v in pde]
    optimizer = torch.optim.Adam([model.coeff], lr=0.00065)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00005)
    with torch.no_grad():
        initial, metrics = objective(model, dev_data, dev_flux)
        best = float(initial)
        initial_metrics = [float(v) for v in metrics]
    best_step = 0
    best_metrics = initial_metrics.copy()
    best_coeff = model.coeff.detach().cpu().clone()
    history = []
    for step in range(1, steps + 1):
        idx = torch.randint(ntrain, (512,), device=device)
        loss, _ = objective(model, [v[idx] for v in train_data], fit_flux)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % 100 == 0 or step == steps:
            with torch.no_grad():
                score, metrics = objective(model, dev_data, dev_flux)
                history.append([step, float(score), *[float(v) for v in metrics]])
                if score < best:
                    best, best_step = float(score), step
                    best_coeff = model.coeff.detach().cpu().clone()
                    best_metrics = [float(v) for v in metrics]
    torch.save(dict(version=1, warm=raw, coeff=best_coeff, omega=omega), output / "model.pt")
    report = dict(seed=SEED, inherited_warm_sha256=sha256(warm_path), ntrain=ntrain, ndev=ndev, steps=steps,
                  minibatch=512, selected_step=best_step, initial_dev_objective=float(initial), best_dev_objective=best,
                  metric_order=["momentum_vector_rms_m_s2", "divergence_rms_per_s", "velocity_change_vector_rms_m_s",
                                "outlet_minus_analytic_inlet_flux_rms_per_inlet_area_m_s"],
                  initial_dev_metrics=initial_metrics, selected_dev_metrics=best_metrics, dev_history=history,
                  base_derivative_and_flux_seconds=prepared-started, end_to_end_seconds=time.perf_counter()-started,
                  device=device, checkpoint_sha256=sha256(output / "model.pt"))
    (output / "fit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "dev_history"}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm", type=Path, default=WARM_OUTPUT / "model.pt")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=1600)
    args = parser.parse_args()
    fit(args.output, args.warm, args.device, args.steps)
