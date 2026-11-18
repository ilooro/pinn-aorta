"""Fixed velocity and pressure observations for the continuation from C."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from examples.navier_stokes_aorta.problem_norm_nn import Area
from multipinn.condition import Condition
from multipinn.generation import Generator


SOURCE_SHA256 = "14384228e2d1964bc2c73f4e9fc1a306552914af6720cbaf0e59ab47fcfd9594"
LABEL_FILE = "native_wall_interior_three_frames.npz"
LABEL_SHA256 = "31cfbeba828c4ce10d453899edf6c0007c360a053d8ad8597e81227c203cef49"
REPLACEMENT_SEED = 20261118
FRAME_SIZE = 26664


def verify_file(path, expected_hash):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_hash:
        raise ValueError(f"SHA-256 mismatch: {path}")


def load_native_labels(path):
    verify_file(path, LABEL_SHA256)
    with np.load(path, allow_pickle=False) as labels:
        return {name: torch.from_numpy(labels[name]) for name in ("vertex_ids", "points", "times", "U")}


def replacement_rows(points, frame_times, count):
    """Use a private CPU generator. Row j in each result frame gets native vertex j."""
    generator = torch.Generator(device="cpu").manual_seed(REPLACEMENT_SEED)
    result = []
    for time in frame_times:
        candidates = torch.where(points[:, 3] == time)[0]
        if len(candidates) < count:
            raise ValueError("Too few source observations at this time")
        permutation = torch.randperm(len(candidates), device="cpu", generator=generator)
        result.append(candidates[permutation[:count]])
    return torch.stack(result)


def velocity_residual(model, points):
    return (model(points)[:, :3] - points.vals[:, :3]).unbind(dim=1)


def pressure_residual(model, points):
    return [model(points)[:, 3] - points.vals[:, -1]]


def fixed_condition(function, points, values, device):
    points, values = points.to(device), values.to(device)
    condition = Condition(function, Area(points, values))
    Generator(n_points=len(points)).use_for(condition)
    condition.points = points
    condition.points.vals = values
    return condition


def observations(source, native, point_scaler, value_scaler, device, rows=None):
    """Keep all C pressure rows. Only the xyz and velocity of selected U rows change."""
    points, values = source["points"], source["values"]
    times, counts = points[:, 3].unique(sorted=True, return_counts=True)
    physical_times = times * point_scaler.std[3] + point_scaler.mean[3]
    if not (torch.all(counts == FRAME_SIZE) and physical_times.shape == native["times"].shape
            and torch.allclose(physical_times, native["times"].to(physical_times), atol=1e-6, rtol=0)):
        raise ValueError("The native frames do not match the balanced C observations")

    xyz = point_scaler.transform(native["points"].to(points))
    expected_rows = replacement_rows(points, times, len(xyz))
    if rows is not None and (rows.dtype != torch.long or not torch.equal(rows, expected_rows)):
        raise ValueError("Resume checkpoint changed the fixed velocity replacement rows")
    rows = expected_rows

    velocity_points = points.clone()
    velocity_values = values[:, :3].clone()
    for frame, slots in enumerate(rows):
        velocity_points[slots, :3] = xyz
        velocity_values[slots] = value_scaler.transform(native["U"][frame].to(values))

    velocity = fixed_condition(velocity_residual, velocity_points, velocity_values, device)
    pressure = fixed_condition(pressure_residual, points, values[:, 3:4], device)
    return velocity, pressure, rows
