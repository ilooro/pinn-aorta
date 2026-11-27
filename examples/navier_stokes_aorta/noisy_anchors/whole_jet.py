"""Build a full-lumen jet support exclusively from registered geometric stencils."""
import numpy as np
import torch

from ..neural10_model import CubicGrid


def resized_layout(layout, spacing_mm):
    spacing=spacing_mm*.001
    if not 0 < spacing <= layout["coarse_spacing"]:
        raise ValueError("Jet refinement must be positive and no coarser than the original grid")
    extent=(np.array(layout["coarse_shape"])-1)*layout["coarse_spacing"]
    return dict(layout,coarse_spacing=spacing,coarse_shape=(np.ceil(extent/spacing).astype(int)+1).tolist())


def active_stencils(conf, x, h):
    grid = CubicGrid(conf["coarse_origin"], conf["coarse_shape"], conf["coarse_spacing"])
    touched = np.zeros(grid.size, dtype=bool)
    dirs = np.concatenate((np.zeros((1,3)), np.eye(3), -np.eye(3))).astype("f4")
    with torch.no_grad():
        for start in range(0,len(x),512):
            positions = x[start:start+512,None,:] + h[start:start+512].reshape(-1,1,1)*dirs
            idx, _ = grid(torch.as_tensor(positions.reshape(-1,3),dtype=torch.float32))
            touched[idx.numpy().ravel()] = True
    return np.flatnonzero(touched)


def extend_support(layout, local_xyz, local_h, global_archive, budget, seed):
    with np.load(global_archive, allow_pickle=False) as sites:
        global_xyz, global_h = sites["xyz"], sites["h"].ravel()
    local_h = local_h.ravel()
    outside = np.flatnonzero((global_xyz[:,2] < layout["zlo"]) | (global_xyz[:,2] > layout["zhi"]))
    count = min(budget if budget else len(local_xyz)+len(outside), len(local_xyz)+len(outside))
    # Keep a dense sample in the original jet and cover both proximal and distal regions.
    n_local = min(max(round(.6*count),count-len(outside)),len(local_xyz))
    rng = np.random.default_rng(seed + 1547)
    li = rng.choice(len(local_xyz), n_local, replace=False)
    gi = rng.choice(outside, count-n_local, replace=False)
    x = np.concatenate((local_xyz[li],global_xyz[gi]))
    h = np.concatenate((local_h[li],global_h[gi]))
    conf = dict(layout, zlo=float(global_xyz[:,2].min()-.5*layout["coarse_spacing"]),
                         zhi=float(global_xyz[:,2].max()+.5*layout["coarse_spacing"]))
    # Spatial derivatives can involve nodes outside the 64-point central support.
    active = active_stencils(conf,x,h)
    audit = dict(cost_sites=len(x), original_jet=n_local, outside=len(gi), active_nodes=len(active),
                 seed=seed+1547, z_limits=[conf["zlo"],conf["zhi"]], local_rows=li, global_rows=gi)
    return conf, x, h, active, audit
