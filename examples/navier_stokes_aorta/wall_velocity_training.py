"""Continue the two PDE samples and the optimizer state of the C run."""
import csv
import random

import numpy as np
import torch

from multipinn import PINN
from multipinn.generation import Generator

from .wall_velocity_data import LABEL_SHA256, SOURCE_SHA256


LAYER_ALPHA = 0.001


class WallLayer:
    def __init__(self, pool, scaler, domain, checkpoint):
        device = scaler.device
        self.xyz = scaler.transform(torch.as_tensor(pool["points"], device=device))
        bands = torch.as_tensor(pool["band"], device=device)
        self.groups = [torch.where(bands == band)[0] for band in bands.unique(sorted=True)]
        self.domain = domain
        self.points = checkpoint["layer_points"].to(device)
        self.indices = checkpoint["layer_indices"].to(device)
        if not torch.allclose(self.xyz[self.indices], self.points[:, :3], atol=1e-6):
            raise ValueError("Saved layer indices and scaled pool coordinates disagree")

    def refresh(self):
        count = len(self.indices) // len(self.groups)
        device = self.xyz.device
        indices = torch.cat([rows[torch.randperm(len(rows), device=device)[:count]] for rows in self.groups])
        self.indices = indices[torch.randperm(len(indices), device=device)]
        times = self.xyz.new_empty((len(indices), 1)).uniform_(self.domain.tmin, self.domain.tmax)
        self.points = torch.cat((self.xyz[self.indices], times), dim=1)


def capture_rng():
    algorithm, keys, position, has_gauss, cached = np.random.get_state()
    return {
        "torch_cpu": torch.get_rng_state(), "torch_cuda": torch.cuda.get_rng_state_all(),
        "python": random.getstate(),
        "numpy": {"algorithm": algorithm, "keys": torch.from_numpy(keys.astype(np.int64)),
                  "position": position, "has_gauss": has_gauss, "cached_gaussian": cached},
    }


def restore_rng(state, cuda_seed=None):
    if cuda_seed is None:
        devices = torch.cuda.get_rng_state_all()
        if [x.numel() for x in devices] != [x.numel() for x in state["torch_cuda"]]:
            raise ValueError("CUDA RNG format differs from C. Use its training environment or explicitly set --cuda-seed.")
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    else:
        torch.cuda.manual_seed_all(cuda_seed)
    torch.set_rng_state(state["torch_cpu"])
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n["algorithm"], n["keys"].numpy().astype(np.uint32),
                         n["position"], n["has_gauss"], n["cached_gaussian"]))


def training_pinn(model, conditions, velocity, pressure, physics_state, mask, signature):
    inlet, wall, outlet, _, mass, domain = conditions
    geometry = domain.geometry
    geometry.points = geometry.points[torch.as_tensor(mask, device=geometry.points.device)]
    geometry.fixed_space = False
    physics = [inlet, wall, outlet, mass, domain]
    if len(physics_state) != len(physics):
        raise ValueError("Expected five non-supervised C conditions")
    for condition, state in zip(physics, physics_state):
        condition.points = state["points"].to(geometry.points.device)
        condition.geometry._spatial_indices = state["indices"].to(geometry.points.device)
        Generator(len(condition.points), signature["generator"]["sampler"]).use_for(condition)
    pinn = PINN(model, [inlet, wall, outlet, velocity, pressure, mass, domain])
    for condition in pinn.conditions:
        condition.set_batching(signature["num_batches"])
    return pinn


def update(pinn, layer, optimizer, weights, signature, absolute_epoch):
    inlet, wall, *_, domain = pinn.conditions
    inlet.update_points(pinn.model)
    if absolute_epoch % signature["refresh_period"] == 0:
        domain.update_points()
        wall.update_points()
        layer.refresh()

    optimizer.zero_grad()
    batches = signature["num_batches"]
    total = weights.new_zeros(())
    for batch in range(batches):
        pinn.select_batch(batch)
        base = (torch.stack(pinn.calculate_mean_losses()) * weights).sum() / batches
        base.backward()
        total += base.detach()
    for chunk in layer.points.split(signature["layer_batch_size"]):
        points = chunk.detach().requires_grad_()
        terms = pinn.condition_mean_losses_on_points(domain, points)
        loss = (torch.stack(terms) * weights[-4:]).sum() * (LAYER_ALPHA * len(chunk) / len(layer.points))
        loss.backward()
        total += loss.detach()
    torch.nn.utils.clip_grad_norm_(pinn.model.parameters(), 10.0)
    optimizer.step()
    return total.item()


def save_checkpoint(path, pinn, layer, optimizer, scheduler, rows, epoch):
    inlet, wall, outlet, _, _, mass, domain = pinn.conditions
    physics = [{"points": c.points.detach().cpu(), "indices": c.geometry._spatial_indices.cpu()}
               for c in (inlet, wall, outlet, mass, domain)]
    payload = {
        "source_sha256": SOURCE_SHA256, "labels_sha256": LABEL_SHA256, "alpha": LAYER_ALPHA,
        "replacement_rows": rows, "absolute_epoch": epoch,
        "model_state_dict": pinn.model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(), "physics_state": physics,
        "layer_points": layer.points.detach().cpu(), "layer_indices": layer.indices.cpu(),
        "rng_state": capture_rng(),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


@torch.no_grad()
def score_layer(path, epoch, model, fields, point_scaler, value_scaler, known_times):
    """Vector velocity RMS and relative L2 on the independent native vertices, per frame and band."""
    device = point_scaler.device
    xyz = torch.as_tensor(fields["points"], device=device)
    bands = torch.as_tensor(fields["band"], device=device)
    model.eval()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(("absolute_epoch", "time", "split", "band", "vertices", "u_rms_m_s", "u_rel_l2"))
        for time, values in zip(fields["times"], fields["values"]):
            xyzt = torch.cat((xyz, xyz.new_full((len(xyz), 1), float(time))), dim=1)
            predictions = [model(batch) for batch in point_scaler.transform(xyzt).split(1024)]
            velocity = value_scaler.inverse_transform(torch.cat(predictions))[:, :3]
            truth = torch.as_tensor(values[:, :3], device=device)
            split = "known" if np.isclose(time, known_times, rtol=0, atol=1e-6).any() else "hidden"
            for band in bands.unique(sorted=True):
                mask = bands == band
                error = (velocity[mask] - truth[mask]).double().norm()
                count = int(mask.sum())
                writer.writerow((epoch, float(time), split, int(band), count,
                                 float(error / count**0.5), float(error / truth[mask].double().norm())))
    model.train()
