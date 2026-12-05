"""Estimate the gated anchor readout in one local ridge regression per active knot."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
import torch

from ..neural10_data import sha, write_json
from ..neural10_regular_fit import INLET, Equations, curvature_penalty, design, grid_model, spline_nodes
from ..noisy_anchors.data import load_noisy
from ..noisy_anchors.fit import quadratic_prior
from examples.navier_stokes_aorta.inlet_profile import read_transport_properties


def refine(net, xyz, obs, depth, nodes, banks, steps):
    # The two closest measurements bound the local noise + unresolved spatial variation.
    sample = np.random.default_rng(20261201).choice(len(xyz), 16384, replace=False)
    nearest = cKDTree(xyz).query(xyz[sample], k=2, workers=2)[1][:, 1]
    diff = obs[sample] - obs[nearest]
    def relative_noise(channels):
        rms = np.sqrt(np.mean(obs[sample, :, channels]**2, axis=(0, 2)))
        return float(np.median(np.abs(diff[:, :, channels])/rms[None, :, None])/(.67449*np.sqrt(2)))
    ru, rp = relative_noise(slice(0,3)), relative_noise(slice(3,4))
    pu, pp = .002+ru**2, .003+1000*rp**2
    eq = Equations(design(net,xyz), curvature_penalty(net,nodes), depth, 3, pu, pp, .002, .12, False)
    y = np.column_stack((obs[:,:,:3].reshape(len(xyz),9),obs[:,:,3]))
    y[:,:9] *= eq.observation_scale[:,None]
    residual = eq.adjoint(y) + .002*banks - eq.normal(banks)
    direction = residual/eq.diag
    dot = (direction*residual).sum((0,1),dtype="f8")
    for _ in range(steps):
        image = eq.normal(direction)
        alpha = (dot/np.maximum((direction*image).sum((0,1),dtype="f8"),1e-35)).astype("f4")
        banks += direction*alpha
        residual -= image*alpha
        scaled = residual/eq.diag
        new_dot = (scaled*residual).sum((0,1),dtype="f8")
        direction = scaled + direction*(new_dot/np.maximum(dot,1e-35)).astype("f4")
        dot = new_dot
    banks[1,:,9:] = banks[0,:,9:]
    return dict(mad_u=ru,mad_p=rp,penalty_u=pu,penalty_p=pp,steps=steps)


def fit(data, out, neighbors=96, steps=0):
    start = perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    xyz, obs, depth, _, geom, frames = load_noisy(data)
    vertices = geom["wall_vertices"]
    spacing = .00057
    origin = np.minimum(xyz.min(0), vertices.min(0))-3*.0028
    shape = np.ceil((np.maximum(xyz.max(0), vertices.max(0))-origin)/.0028).astype(int)+4
    cfg = dict(frames=list(frames), velocity="flow", pressure="lagged_diameter",
               coarse_origin=origin.tolist(), coarse_spacing=.0028, coarse_shape=shape.tolist(),
               anchor_fit_kind="local_quadratic", noisy_manifest_sha256=sha(data/"manifest.json"))
    net = grid_model(xyz, spacing, vertices, geom["wall_faces"], read_transport_properties(INLET)[0], cfg)
    nodes, positions = spline_nodes(net)
    banks = quadratic_prior(positions, xyz, obs, depth, spacing, neighbors, True)
    refinement = refine(net, xyz, obs, depth, nodes, banks, steps) if steps else None
    params = net.coefficients.detach().numpy()
    params[:, :, :, :3] = banks[:, :, :9].transpose(1,0,2).reshape(len(params),2,3,3)
    params[:, :, :, 3] = banks[:, :, 9:].transpose(1,0,2)
    if not np.isfinite(params).all():
        raise ValueError("Nonfinite anchor fit")
    net.save(out/"anchors.pt")
    write_json(out/"config.json", dict(frames=frames, spacing=spacing, neighbors=neighbors,
               observations_per_frame=len(xyz), manifest_sha256=cfg["noisy_manifest_sha256"],
               refinement=refinement, inlet_sha256=sha(INLET), elapsed_s=perf_counter()-start, sha256=sha(out/"anchors.pt")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--neighbors", type=int, default=96)
    p.add_argument("--steps", type=int, default=0)
    a = p.parse_args()
    with threadpool_limits(1):
        fit(a.data, a.out, a.neighbors, a.steps)
