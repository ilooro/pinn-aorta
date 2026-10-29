"""Shared machinery for observational, reproducible training diagnostics."""

import csv
import random
from contextlib import contextmanager

import numpy as np
import torch


def model_device(model):
    anchor = next(model.parameters(), None)
    if anchor is None:
        anchor = next(model.buffers(), None)
    return anchor.device if anchor is not None else torch.device("cpu")


@contextmanager
def diagnostic_state(model, seed):
    """Restore RNG, mixed module modes and buffers, including on an exception.

    Parameter .grad is never cleared; callers use autograd.grad, not backward.
    Seed only the CUDA generators whose state is included in fork_rng.
    """
    devices = sorted({t.device.index for t in (*model.parameters(), *model.buffers()) if t.is_cuda})
    modes = [(module, module.training) for module in model.modules()]
    buffers = [(buffer, buffer.detach().clone()) for buffer in model.buffers()]
    numpy_state, python_state = np.random.get_state(), random.getstate()
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        for device in devices:
            torch.cuda.default_generators[device].manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        model.eval()
        try:
            with torch.enable_grad():
                yield
        finally:
            with torch.no_grad():
                for buffer, value in buffers:
                    buffer.copy_(value)
            for module, training in modes:
                module.training = training
            np.random.set_state(numpy_state)
            random.setstate(python_state)


def sample_rows(points, n_points, seed):
    if n_points < 1 or len(points) < 1:
        raise ValueError("Diagnostic point counts must be positive")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randperm(len(points), generator=generator, device="cpu")[:min(n_points, len(points))]


def frozen_condition_data(condition, n_points, seed):
    if condition.points is None:
        raise RuntimeError("Initialize training points before evaluating diagnostics")
    rows = sample_rows(condition.points, n_points, seed)
    points = condition.points.detach().cpu()[rows].clone()
    values = getattr(condition.points, "vals", None)
    return points, values.detach().cpu()[rows].clone() if values is not None else None


def relative_time_masks(test_times, known_times, n_points, tolerance):
    times = torch.as_tensor(test_times, device="cpu", dtype=torch.float64).detach().numpy()
    known = np.asarray(known_times, dtype=float)
    if known.ndim != 1 or not len(known) or not np.isfinite(known).all():
        raise ValueError("known_times must be a nonempty finite sequence")
    if times.shape != (n_points,) or not np.isfinite(times).all() or tolerance < 0:
        raise ValueError("Expected one finite physical test time per point and nonnegative tolerance")
    inside = (times >= known.min() - tolerance) & (times <= known.max() + tolerance)
    matches = np.zeros(n_points, dtype=bool)
    for time in known:
        matches |= np.abs(times - time) <= tolerance
    return inside & matches, inside & ~matches


def append_csv(path, header, rows, first):
    with path.open("w" if first else "a", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        if first:
            writer.writerow(header)
        writer.writerows(rows)


def add_epoch_slider(fig, frames, epochs):
    fig.frames = frames
    fig.update_layout(sliders=[{
        "active": len(epochs) - 1, "currentvalue": {"prefix": "Epoch: "},
        "steps": [{"label": str(epoch), "method": "animate", "args": [[str(epoch)], {
            "mode": "immediate", "frame": {"duration": 0, "redraw": True},
            "transition": {"duration": 0},
        }]} for epoch in epochs],
    }])


def flat_gradient(loss, parameters):
    if loss.requires_grad:
        grads = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
    else:
        grads = [None] * len(parameters)
    return torch.cat([
        (g.detach().reshape(-1).to(device="cpu", dtype=torch.float64) if g is not None
         else torch.zeros(p.numel(), device="cpu", dtype=torch.float64))
        for p, g in zip(parameters, grads)
    ]).numpy()
