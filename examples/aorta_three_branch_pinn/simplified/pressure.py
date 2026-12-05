"""Fit all three pressure readouts in one regularized solve on the coarse cubic basis."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ..neural10_data import sha, write_json
from ..neural10_model import load_model
from ..neural10_regular_fit import spline_nodes
from ..noisy_anchors import smooth_pressure as spline
from ..noisy_anchors.data import load_noisy


def coarse_pressure(model, xyz, values, nodes, factor=4, paired_order=False):
    grid, lookup, ix = spline.coarse_layout(model, nodes, factor)
    coordinates = grid.origin.numpy() + grid.spacing * ix
    if paired_order:
        # Preserve the published floating-point accumulation order for exact replay.
        # The two parts only contribute to the same normal system.
        order = np.random.default_rng(20261127).permutation(len(xyz))
        first, second = np.array_split(order, 2)
        gram, rhs = spline.normal_system(grid, lookup, xyz[first], values[first])
        other_gram, other_rhs = spline.normal_system(grid, lookup, xyz[second], values[second])
        gram, rhs = gram + other_gram, rhs + other_rhs
    else:
        gram, rhs = spline.normal_system(grid, lookup, xyz, values)
    prior = spline.prior(xyz, values, coordinates, grid.spacing)
    config = argparse.Namespace(ridge=.25, penalty=8., iterations=260)
    coeff, history = spline.solve(gram, rhs, spline.curvature(lookup), prior, config, 1.)
    return spline.refine(spline.dense_table(lookup, coeff), nodes, factor), history


def fit(data, source, out, paired_order=False):
    start = perf_counter()
    torch.set_num_threads(2)
    net = load_model(source)
    manifest_sha = sha(data / "manifest.json")
    if net.config.get("noisy_manifest_sha256") != manifest_sha:
        raise ValueError("Observation manifest mismatch")
    xyz, obs, _, _, _, _ = load_noisy(data)
    with threadpool_limits(1), torch.no_grad():
        pressure, history = coarse_pressure(net, xyz, np.ascontiguousarray(obs[:, :, 3]),
                                            spline_nodes(net)[0], paired_order=paired_order)
        net.coefficients[1:, :, :, 3] = torch.from_numpy(pressure)[:, None, :]
    net.config.update(pressure_anchor_spacing=4*net.grid.spacing,
                      pressure_anchor_fit="noisy_dyadic_cubic_hessian")
    out.mkdir(parents=True, exist_ok=False)
    net.save(out / "anchors.pt")
    write_json(out / "config.json", dict(source_sha256=sha(source), data_sha256=manifest_sha,
               pressure_factor=4, penalty=8., ridge=.25, iterations=260, half_sample_fits=0,
               paired_order=paired_order, history=history))
    write_json(out / "freeze.json", dict(model_sha256=sha(out / "anchors.pt"),
               noisy_manifest_sha256=manifest_sha, config_sha256=sha(out / "config.json"),
               elapsed_s=perf_counter()-start))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--paired-order", action="store_true")
    a = p.parse_args()
    fit(a.data, a.source, a.out, a.paired_order)
