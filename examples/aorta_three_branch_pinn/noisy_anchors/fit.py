"""Estimate the three anchor profiles exclusively from noisy measurements."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch
from threadpoolctl import threadpool_limits

from ..neural10_data import sha, write_json
from examples.navier_stokes_aorta.inlet_profile import read_transport_properties
from ..neural10_regular_fit import INLET, Equations, curvature_penalty, design, grid_model, spline_nodes
from .data import load_noisy


def quadratic_prior(nodes, xyz, obs, depth, spacing, neighbours, wall_profile):
    """Local quadratic fit to physical velocity with the wall factor in its design."""
    tree = cKDTree(xyz)
    n_frames = obs.shape[1]
    u = obs[:, :, :3].reshape(len(xyz), 3*n_frames)
    p = obs[:, :, 3]
    wall = np.tanh(depth/.00045)
    surface = np.exp(-depth/.00045)
    prior = np.zeros((1+len(nodes),4*n_frames), dtype="f4")
    wall_prior = prior.copy()
    for row in range(0, len(nodes), 192):
        q = nodes[row:row+192]
        dist, ix = tree.query(q, k=neighbours, workers=3)
        r = np.maximum(dist[:, -1:], .35*spacing)
        delta = (xyz[ix] - q[:, None, :]) / r[:, :, None]
        dx, dy, dz = delta.transpose(2,0,1)
        basis = np.stack((np.ones_like(dx),dx,dy,dz,dx**2,dy**2,dz**2,dx*dy,dx*dz,dy*dz), -1)
        weights = np.exp(-2.5*(dist/r)**2)
        fi = basis*wall[ix,None]
        if wall_profile:
            fi = np.concatenate((fi, fi[:,:,:4]*surface[ix,None]), axis=2)
        fits, adjustments = [], []
        for features, values in ((fi,u), (basis,p)):
            adjoint = (features*weights[:,:,None]).transpose(0,2,1)
            gram = adjoint @ features
            reg = np.array([.00005,.0008,.0008,.0008,.003,.003,.003,.003,.003,.003])
            if features.shape[2]>10:
                reg = np.r_[reg,.0005,.003,.003,.003]
            diag = np.arange(features.shape[2])
            gram[:,diag,diag] += reg * np.maximum(gram[:,:1,:1].reshape(-1,1),.1)
            beta = np.linalg.solve(gram, adjoint @ values[ix])
            deblur = (spacing/r)**2/3 * np.exp(-3*(dist[:,:1]/r)**2)
            fits.append(beta[:,0]-deblur*beta[:,4:7].sum(1))
            adjustments.append(beta[:,10] if features.shape[2]>10 else np.zeros_like(beta[:,0]))
        prior[row+1:row+1+len(q)] = np.concatenate(fits, axis=1)
        wall_prior[row+1:row+1+len(q)] = prior[row+1:row+1+len(q)] + np.concatenate(adjustments,axis=1)
    return np.stack((prior,wall_prior))


def temporal_coordinates(obs, exponent):
    """Smooth the weaker spatial modes more using the three noisy frames only."""
    values = obs.copy()
    inverses, penalties, stats = [], [], []
    for channels in (slice(0,3),slice(3,4)):
        y = obs[:,:,channels].transpose(0,2,1)
        sample = y.reshape(-1, y.shape[-1]).astype("f8")
        rms = np.sqrt(np.mean(sample**2,axis=0))
        normalized = sample/rms
        gram = normalized.T @ normalized / len(normalized)
        power, axes = np.linalg.eigh(gram)
        axes = axes[:,::-1]
        power = power[::-1]
        noise_fraction = .25**2/(1+.25**2)
        signal = np.maximum(power-noise_fraction,.02)
        factor = (signal.max()/signal)**exponent
        transform = (axes/rms[:,None]).astype("f4")
        values[:,:,channels] = (y @ transform).transpose(0,2,1)
        inverses.append(np.linalg.inv(transform))
        penalties.append(factor)
        stats.append(dict(noisy_rms=rms.tolist(),noise_whitened_covariance_eigenvalues=power.tolist(),
                          relative_curvature_weights=factor.tolist(), inverse_from_modes=inverses[-1].tolist()))
    return values, inverses, penalties, stats


def estimate(a):
    start = perf_counter()
    a.out.mkdir(parents=True, exist_ok=False)
    kwargs = {k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items()}
    manifest_sha = sha(a.data/"manifest.json")
    cfgfile = dict(options=kwargs, source_sha256=sha(Path(__file__)),
        noisy_manifest_sha256=manifest_sha, checkpoint_inputs=[], frames=[410,415,420],
        hypothesis="Fit the wall-gated velocity in physical units; stronger spatial curvature smoothing for pressure stabilizes derivatives.",
        prior="Quadratic moving least squares with analytic no-slip factor in the design; all targets are noisy.")
    write_json(a.out/"config.json",cfgfile)
    torch.set_num_threads(2)
    xyz, obs, depth, ids, geom, frames = load_noisy(a.data)
    if tuple(frames)!=(410,415,420) or obs.shape!=(len(ids),3,4):
        raise ValueError("Unexpected noisy bundle")
    vertices, faces = geom["wall_vertices"], geom["wall_faces"]
    table = np.column_stack((geom["inlet_times_s"],geom["inlet_speed"]))
    if a.full_inlet:
        inlet_sha = sha(INLET)
        if inlet_sha != "83212ebc8de367ea5e1e37e14bb6bbd44e229af5b4d7412cc8efbdf7a8ce9e39":
            raise ValueError("The independent inlet law changed")
        full = read_transport_properties(INLET)[0]
        if not np.allclose(table[:,1],np.interp(table[:,0],full[:,0],full[:,1]),rtol=1e-10,atol=1e-10):
            raise ValueError("Local and full prescribed inlet speeds disagree")
        cfgfile["independent_inlet_sha256"] = inlet_sha
        table = full
    u_penalty, p_penalty = a.u_penalty, a.p_penalty
    inverses = None
    if a.temporal_exponent is not None:
        obs, inverses, penalties, stats = temporal_coordinates(obs, a.temporal_exponent)
        u_penalty = np.repeat(a.u_penalty*penalties[0],3)
        p_penalty = a.p_penalty*penalties[1]
        cfgfile["temporal_mode_estimates"] = stats
    write_json(a.out/"config.json",cfgfile)
    coarse = .0028
    origin = np.minimum(vertices.min(0), xyz.min(0)) - 3*coarse
    shape = np.ceil((np.maximum(vertices.max(0), xyz.max(0))-origin)/coarse).astype(int)+4
    cfg = dict(frames=list(map(int,frames)), coarse_origin=origin.tolist(), coarse_shape=shape.tolist(),
               coarse_spacing=coarse, velocity="flow", pressure="lagged_diameter",
               noisy_manifest_sha256=manifest_sha, anchor_fit_kind="noisy_gated_quadratic_pcg")
    model = grid_model(xyz,a.spacing,vertices,faces,table,cfg)
    nodes, positions = spline_nodes(model)
    print(f"{len(xyz)} observations per frame, {len(nodes)} active spatial knots", flush=True)
    c = quadratic_prior(positions, xyz, obs, depth, a.spacing, a.neighbours, a.wall_profile)
    print(f"Quadratic initialization in {perf_counter()-start:.1f}s", flush=True)
    eq = Equations(design(model,xyz), curvature_penalty(model,nodes), depth, len(frames),
                   u_penalty, p_penalty, a.ridge, a.wall_weight, False)
    div = None
    if a.divergence > 0:
        from .divergence import Divergence
        valid = np.flatnonzero(depth>5e-6)
        sample = np.random.default_rng(a.seed).choice(valid,min(len(valid),a.divergence_points),replace=False)
        div = Divergence(model,xyz[sample],a.divergence)
        div.add_diag(eq.diag)
        cfgfile["continuity_source_sha256"] = sha(Path(__file__).with_name("divergence.py"))
        write_json(a.out/"config.json",cfgfile)

    def normal(vector):
        output = eq.normal(vector)
        if div is not None:
            div.add_normal(output, vector)
        return output

    def inner(left,right):
        dots = np.sum(left*right,axis=(0,1),dtype="f8")
        if div is not None:
            # The continuity term couples all three spatial components of each time mode.
            grouped = dots[:eq.nu].reshape(-1,3)
            grouped[:] = grouped.sum(1,keepdims=True)
        return dots

    target = np.column_stack((obs[:,:,:3].reshape(len(xyz),-1),obs[:,:,3]))
    target[:,:eq.nu] *= eq.observation_scale[:,None]
    residual = eq.adjoint(target) + a.ridge*c - normal(c)
    direction = residual/eq.diag
    dot = inner(direction,residual)
    for step in range(1,a.steps+1):
        image = normal(direction)
        denominator = inner(direction,image)
        alpha = (dot/np.maximum(denominator,1e-35)).astype("f4")
        c += direction*alpha
        residual -= image*alpha
        scaled = residual/eq.diag
        new = inner(scaled,residual)
        direction = scaled + direction*(new/np.maximum(dot,1e-35)).astype("f4")
        dot = new
        if step%4==0 or step==a.steps:
            print(f"PCG {step:3d}/{a.steps}, {perf_counter()-start:.1f}s", flush=True)
    if not np.isfinite(c).all():
        raise ValueError("Nonfinite anchor parameters")
    params = model.coefficients.detach().numpy()
    u = c[:,:,:eq.nu].transpose(1,0,2).reshape(len(params),2,len(frames),3)
    p = c[0,:,eq.nu:]
    if inverses is not None:
        u = (u.transpose(0,1,3,2) @ inverses[0]).transpose(0,1,3,2)
        p = p @ inverses[1]
    params[:,:,:,:3] = u
    params[:,:,:,3] = p[:,None,:]
    model.config.update(fit_steps=a.steps,anchor_fit_observations=len(ids),anchor_fit_spacing=a.spacing)
    path = a.out/"anchors.pt"
    model.save(path)
    write_json(a.out/"freeze.json", dict(model_sha256=sha(path),config_sha256=sha(a.out/"config.json"),
        noisy_manifest_sha256=manifest_sha, nodes=len(nodes), observations_per_frame=len(xyz),
        elapsed_s=perf_counter()-start))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--spacing",type=float,default=.00057)
    ap.add_argument("--neighbours",type=int,default=144)
    ap.add_argument("--u-penalty",type=float,default=.65)
    ap.add_argument("--p-penalty",type=float,default=65.)
    ap.add_argument("--ridge",type=float,default=.04)
    ap.add_argument("--wall-weight",type=float,default=0.)
    ap.add_argument("--steps",type=int,default=24)
    ap.add_argument("--temporal-exponent",type=float,help="Curvature penalty exponent for the inverse power of noisy temporal modes")
    ap.add_argument("--wall-profile",action="store_true",help="Include a separate exponential wall profile in the local initialization")
    ap.add_argument("--full-inlet",action="store_true",help="Use the entire independent prescribed law including the history before 4.10 s")
    ap.add_argument("--divergence",type=float,default=0.,help="Weight of squared spacing-scaled physical divergence")
    ap.add_argument("--divergence-points",type=int,default=120000)
    ap.add_argument("--seed",type=int,default=20261127)
    a=ap.parse_args()
    if min(a.spacing,a.steps,a.ridge,a.u_penalty,a.p_penalty)<=0 or a.neighbours<12:
        ap.error("Expected positive regularization, spatial spacing and steps, and at least twelve neighbours")
    with threadpool_limits(1):
        estimate(a)
