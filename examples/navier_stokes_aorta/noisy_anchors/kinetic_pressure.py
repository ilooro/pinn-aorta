"""Estimate localized fine-scale pressure from predicted kinetic energy and noisy p."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from ..neural10_data import sha, write_json
from ..neural10_regular_fit import design, spline_nodes
from .data import load_noisy
from .hybrid_anchors import frozen
from .smooth_pressure import coarse_layout, curvature, dense_table, normal_system, prior, solve


@torch.no_grad()
def kinetic(model, xyz, depth=None):
    table, distances = [], []
    for row in range(0, len(xyz), 1024):
        x = torch.tensor(xyz[row:row+1024], dtype=torch.float32)
        d = model.depth(x) if depth is None else torch.from_numpy(depth[row:row+len(x)])
        idx,w = model.grid(x)
        spatial = model._combine(model.coefficients, model.lookup[idx], w)
        u = torch.lerp(spatial[:,0,:,:3], spatial[:,1,:,:3], torch.exp(-d/.00045)[:,None,None])
        u = u*torch.tanh(d/.00045)[:,None,None]
        table.append((.5*u.square().sum(2)).numpy())
        distances.append(d.numpy())
    return np.concatenate(table), np.concatenate(distances)


def taper(xyz, depth):
    # The jet interval coincides with the existing model's geometry window.
    # A smooth wall cutoff avoids imposing Bernoulli in the no-slip layer.
    z = xyz[:,2]
    core = ((z+.1)/.008).clip(0,1)*((-.047-z)/.008).clip(0,1)
    return (core**2*(3-2*core)*depth**2/(depth**2+.001**2))[:,None]


@torch.no_grad()
def evaluate(grid, table, xyz):
    value = []
    t = torch.tensor(table.reshape(-1,table.shape[-1]), dtype=torch.float32)
    for row in range(0,len(xyz),4096):
        ids,w = grid(torch.tensor(xyz[row:row+4096],dtype=torch.float32))
        value.append((t[ids]*w[:,:,None]).sum(1).numpy())
    return np.concatenate(value)


def pressure_regression(model, xyz, pressure, k, depth, nodes, args):
    grid, lookup, ix = coarse_layout(model, nodes)
    reg = curvature(lookup)
    sites = grid.origin.numpy()+grid.spacing*ix
    groups = np.array_split(np.random.default_rng(args.seed).permutation(len(xyz)),2)
    all_targets = np.column_stack((pressure,k))
    matrices, rhs, products, errors = [], [], [], []
    cross_signals = []
    for part,sample in enumerate(groups):
        x, y = xyz[sample], all_targets[sample]
        gram, right = normal_system(grid,lookup,x,y)
        coeff,_ = solve(gram,right,reg,prior(x,y,sites,grid.spacing),args,len(x)/len(xyz))
        opposite = groups[1-part]
        predicted = evaluate(grid,dense_table(lookup,coeff),xyz[opposite])
        signal = (predicted[:,3:]-k[opposite])*taper(xyz[opposite],depth[opposite])
        error = pressure[opposite]-predicted[:,:3]
        numerator = np.sum(signal*error, axis=0, dtype=np.float64)
        denominator = np.sum(signal**2, axis=0, dtype=np.float64)
        products.append((numerator,denominator))
        errors.append(error)
        cross_signals.append(signal)
        matrices.append(gram)
        rhs.append(right[:,3:])
    alpha_folds = np.stack([num/den for num,den in products])
    alpha = sum(v[0] for v in products)/sum(v[1] for v in products)
    alpha = alpha.clip(0.,1.)
    losses = []
    for part,(e,sig) in enumerate(zip(errors,cross_signals)):
        baseline = np.mean(e.astype(np.float64)**2,axis=0)
        with_kinetic = np.mean((e-sig*alpha_folds[1-part].clip(0.,1.))**2,axis=0,dtype=np.float64)
        losses.append((baseline-with_kinetic)/baseline)
    stable = (np.asarray(losses)>0).all(axis=0)
    alpha *= stable
    coeff,_ = solve(matrices[0]+matrices[1],rhs[0]+rhs[1],reg,prior(xyz,k,sites,grid.spacing),args,1.)
    diagnostic = dict(alpha_from_opposite_coarse_fit=alpha_folds.tolist(),
                      relative_mse_reduction_using_opposite_alpha=np.asarray(losses).tolist(),
                      alpha=alpha.tolist(), accepted=stable.tolist())
    return grid,dense_table(lookup,coeff),alpha.astype(np.float32),diagnostic


def project(model,xyz,depth,k,grid,coarse,alpha,positions,steps):
    target = (evaluate(grid,coarse,xyz)-k)*taper(xyz,depth)*alpha
    node_k,node_depth = kinetic(model, positions)
    c = np.zeros((len(positions)+1,3), dtype=np.float32)
    c[1:] = (evaluate(grid,coarse,positions)-node_k)*taper(positions,node_depth)*alpha
    matrix = design(model,xyz)
    adj = matrix.T.tocsr()
    ridge = .025
    diagonal = (np.asarray(matrix.power(2).sum(0)).ravel() + ridge)[:,None]
    residual = adj @ (target-matrix@c)
    direction = residual/diagonal
    old = (direction*residual).sum(0,dtype=np.float64)
    for _ in range(steps):
        image = adj @ (matrix@direction) + ridge*direction
        rate = old/np.maximum((image*direction).sum(0,dtype=np.float64),1.e-35)
        c += direction*rate
        residual -= image*rate
        z = residual/diagonal
        new = (z*residual).sum(0,dtype=np.float64)
        direction = z + direction*(new/np.maximum(old,1.e-35))
        old = new
    error = matrix@c-target
    diagnostics = []
    for lo,hi in ((0,.00005),(.00005,.0005),(.0005,np.inf)):
        use = (depth>=lo)&(depth<hi)
        diagnostics.append(dict(lower_m=lo,upper_m=hi if np.isfinite(hi) else None,sites=int(use.sum()),
                                target_rms=np.sqrt(np.mean(target[use]**2,axis=0,dtype=np.float64)).tolist(),
                                fine_projection_rms=np.sqrt(np.mean(error[use]**2,axis=0,dtype=np.float64)).tolist()))
    return c,diagnostics


def run(args):
    tic = perf_counter()
    args.out.mkdir(exist_ok=False,parents=True)
    freeze,model = frozen(args.start)
    if sha(args.data/"manifest.json") != freeze["noisy_manifest_sha256"]:
        raise ValueError("Expected the frozen model's noisy observations")
    opts = {k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(args).items()}
    write_json(args.out/"config.json",dict(options=opts,source_model_sha256=freeze["model_sha256"],
               source_code_sha256=sha(Path(__file__)),frames=[410,415,420],
               hypothesis="Within the jet lumen, total pressure can be smoother than static pressure.",
               correction="Per time alpha * geometry taper * [coarse(K)-K] with K from the noisy-trained PINN; cross-fit using noisy p only."))
    xyz,values,depth,_,_,_ = load_noisy(args.data)
    pressure = np.ascontiguousarray(values[:,:,3])
    del values
    nodes,positions = spline_nodes(model)
    k,_ = kinetic(model,xyz,depth)
    print(f"Predicted anchor kinetic energy in {perf_counter()-tic:.1f}s",flush=True)
    grid,coarse,alpha,diagnostics = pressure_regression(model,xyz,pressure,k,depth,nodes,args)
    print(f"Cross-fitted alpha {alpha.tolist()} after {perf_counter()-tic:.1f}s",flush=True)
    if alpha.any():
        c,diag = project(model,xyz,depth,k,grid,coarse,alpha,positions,args.fine_steps)
        if not np.isfinite(c).all():
            raise ValueError("Nonfinite pressure correction")
        with torch.no_grad():
            model.coefficients[:,:,:,3] += torch.from_numpy(c)[:,None,:]
        diagnostics["fine_projection"] = diag
    write_json(args.out/"diagnostics.json",diagnostics)
    model.config.update(kinetic_anchor_alpha=alpha.tolist())
    model.save(args.out/"anchors.pt")
    write_json(args.out/"freeze.json",dict(model_sha256=sha(args.out/"anchors.pt"),config_sha256=sha(args.out/"config.json"),
               noisy_manifest_sha256=freeze["noisy_manifest_sha256"],source_sha256=freeze["model_sha256"],
               alpha=alpha.tolist(),elapsed_s=perf_counter()-tic))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=20261127)
    parser.add_argument("--iterations",type=int,default=260)
    parser.add_argument("--fine-steps",type=int,default=24)
    parser.add_argument("--penalty",type=float,default=8.)
    parser.add_argument("--ridge",type=float,default=.25)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(1):
        run(args)
