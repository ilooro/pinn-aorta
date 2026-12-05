"""Check spatial separation, physical time coverage and off-grid inference of a frozen candidate."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch

from examples.navier_stokes_aorta.target_evaluate import GEOMETRY, REGIONS, WALL
from ..neural10_data import sha, verify, write_json
from .field import load_model


def audit(run, data, output, sites=None, time_plan=None):
    torch.set_num_threads(2)
    m = load_model(run/"model.pt", "cpu").eval()
    weights_before = sha(run/"model.pt")
    obs_spec = json.loads((data/"manifest.json").read_text())
    verify(data/"spatial.npz", obs_spec["sha256"]["spatial.npz"])
    with np.load(data/"spatial.npz") as src:
        tree = cKDTree(src["xyz"])
        observed = src["point_id"]
    coarse = m.coarse
    lattice = np.stack(np.unravel_index(m.active.numpy(), coarse.shape), axis=1)
    centers = cKDTree(coarse.origin.numpy()+coarse.spacing*lattice)
    with np.load(time_plan or run/"collocation.npz") as src:
        times = src["time_s"].ravel()
    with np.load(sites or run/"collocation.npz") as src:
        colloc = cKDTree(src["xyz"])
    frame_counts = {f:int(np.count_nonzero(np.abs(times-f/100)<1e-10)) for f in range(410,421)}
    if min(frame_counts.values()) == 0 or min(times)<4.10-1e-12 or max(times)>4.20+1e-12:
        raise ValueError("Collocation time coverage failed")
    result = {}
    for name, path, key in (("native_lumen", GEOMETRY, "sites"), ("projected_test", REGIONS, "projected_xyz"),
                            ("native_wall", WALL, "points")):
        with np.load(path) as src:
            xyz = src[key]
            native_overlap = (len(np.intersect1d(src["ids" if name=="native_lumen" else "vertex_ids"], observed))
                              if name!="projected_test" else None)
        obs_dist = tree.query(xyz, workers=2)[0]
        center_dist = centers.query(xyz, workers=2)[0]
        pde_dist = colloc.query(xyz, workers=2)[0]
        if native_overlap or (obs_dist<=1e-7).any():
            raise ValueError(f"Observation and control overlap in {name}")
        with torch.inference_mode():
            support = []
            for arr in np.array_split(xyz, 1+len(xyz)//2048):
                inds, w = coarse(torch.from_numpy(arr).float())
                support.append(((m.node_lookup[inds]>0)*w).sum(1).numpy())
        support = np.concatenate(support)
        result[name] = dict(n=len(xyz), native_support_id_overlap=native_overlap, min_observation_distance_m=obs_dist.min(),
                            controls_within_100nm_of_code=int((center_dist<=1e-7).sum()),
                            controls_within_100nm_of_pde_site=int((pde_dist<=1e-7).sum()),
                            min_active_spline_weight=float(support.min()), median_active_spline_weight=float(np.median(support)))
    with np.load(data/"geometry.npz") as geom:
        wall, inlet, outlet = (geom[k] for k in ("wall_xyz", "inlet_xyz", "outlet_xyz"))
        profile = geom["inlet_shape"].reshape(-1)
    vertices = m.cap.vertices.detach().cpu().numpy()
    faces = m.cap.faces.detach().cpu().numpy()
    cap_points = np.vstack((vertices, vertices[faces].astype("f8").mean(1).astype("f4")))
    boundaries = {}
    with torch.inference_mode():
        for name, xyz in (("wall",wall[:4096]), ("inlet",inlet), ("outlet_probes",outlet), ("outlet_surface",cap_points)):
            vals = []
            for index in range(0,len(xyz),256):
                x = torch.as_tensor(xyz[index:index+256]).float()
                f = m.encode(x)
                at = []
                for frame in range(410,421):
                    t = torch.full((len(x),),frame/100.)
                    y = m.decode(f,t)
                    if name.startswith("outlet"):
                        error = y[:,3].abs()
                    else:
                        u = y[:,:3].clone()
                        if name == "inlet":
                            u[:,2] -= torch.as_tensor(profile[index:index+len(x)]) * m.temporal.signal(t)[0].float()
                        error = u.norm(dim=1)
                    at.append(error.numpy())
                vals.append(np.stack(at, axis=1))
            residuals=np.concatenate(vals)
            boundaries[name] = dict(n=len(xyz), max_abs=float(residuals.max()), rms_per_frame=np.sqrt((residuals**2).mean(0)).tolist())
    write_json(output, dict(model_sha256=weights_before, manifest_sha256=sha(data/"manifest.json"), controls=result,
               exact_time_query_counts=frame_counts, distinct_physics_times=len(np.unique(times)),
               boundaries=boundaries))
    if sha(run/"model.pt") != weights_before:
        raise ValueError("Frozen checkpoint changed")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sites", type=Path)
    p.add_argument("--time-plan", type=Path)
    a=p.parse_args()
    audit(a.run, a.data, a.output, a.sites, a.time_plan)
