"""Compress synthetic teacher trajectories into a single conditional neural field."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve_banded
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
import torch

from ..neural10_data import REPO, ROOT, SOURCE, read_json, sha, write_json
from ..neural_pinn.field import load_model as load_teacher
from .conditional import ConditionalField, clock_features


HERE = Path(__file__).resolve().parent
SCALE = np.array([.2, .2, .45, 1.2])


def transfer_axis(fine, coarse, axis, window=None):
    """Recover fine *controls* from samples of each coarse basis at fine knots."""
    n, m = fine.shape[axis], coarse.shape[axis]
    pts = float(fine.origin[axis]) + np.arange(n)*fine.spacing
    pos = (pts-float(coarse.origin[axis]))/coarse.spacing
    cell = np.floor(pos).astype(int)
    s = pos-cell
    b = np.stack(((1-s)**3, 4-6*s**2+3*s**3, 1+3*s+3*s**2-3*s**3, s**3), 1)/6
    if window is not None:
        lo, hi = window
        v = np.clip((pts-lo)/.008,0,1)*np.clip((hi-pts)/.008,0,1)
        b *= (v*v*(3-2*v))[:, None]
    sample = np.zeros((n,m))
    cols = np.clip(cell-1, 0, m-4)[:,None] + np.arange(4)
    np.put_along_axis(sample, cols, b, axis=1)
    # Reflect one exterior control at the padded boundary. Inside the lumen
    # each integer knot is weighted (1,4,1)/6 along each Cartesian axis.
    band = np.zeros((3,n))
    band[0,1:], band[1,:], band[2,:-1] = 1/6, 4/6, 1/6
    band[1,[0,-1]] = 5/6
    result = solve_banded((1,1), band, sample)
    result[np.abs(result)<5.e-8] = 0
    return csr_matrix(result.astype('f4'))


def project_modes(fine, coarse, values, lookup, target, coarse_ids=None, window=None):
    matrices = [transfer_axis(fine, coarse, i, window if i==2 else None) for i in range(3)]
    flat_ids = np.flatnonzero(lookup)
    rows = lookup[flat_ids]
    for k in range(values.shape[1]):
        field = values[:,k] if coarse_ids is None else values[coarse_ids,k]
        field = field.reshape(*coarse.shape, 4)
        for axis, matrix in enumerate(matrices):
            moved = np.moveaxis(field, axis, 0)
            expanded = matrix @ moved.reshape(moved.shape[0],-1)
            field = np.moveaxis(expanded.reshape(matrix.shape[0],*moved.shape[1:]), 0, axis)
        index = np.unravel_index(flat_ids, fine.shape)
        target[rows,k] = field[index]


def feature_indices(component, n_modes):
    start = 0 if component < 3 else 3
    return np.r_[np.arange(start,start+3), np.arange(start+6,start+9), np.arange(12,n_modes+6)]


def temporal_metric(teacher, n_modes, subdivisions):
    """Metric of physical trajectory discrepancies at 201 times and four depths."""
    t = torch.linspace(4.10,4.20,201,dtype=torch.float64)
    metric = np.zeros((4*n_modes,4*n_modes))
    for fraction, weight in ((0.,.5), (.2,.2),(.7,.15),(1.,.15)):
        f = clock_features(teacher.temporal,t, torch.full_like(t,fraction),subdivisions).numpy()
        for c in range(4):
            a = f[:,feature_indices(c,n_modes)] / SCALE[c]
            metric[c::4,c::4] += weight * (a.T @ a)/len(a)
    return metric


def compress(fields, cov_locations, gram, rank):
    """Low-rank PCA of synthetic time histories with a shared dense embedding."""
    n, modes = fields.shape[:2]
    base = fields[0].reshape(-1).astype('f8')
    width = len(base)
    covariance = np.zeros((width,width))
    for chunk in np.array_split(fields.reshape(n,width),max(1,n//8192)):
        delta = chunk.astype('f8')-base
        covariance += (delta.T @ delta)/n
    if len(cov_locations):
        delta = cov_locations.reshape(-1,width).astype('f8')-base
        covariance = .75*covariance + .25*(delta.T @ delta)/len(delta)
    value, vect = np.linalg.eigh(gram)
    keep = value>1.e-12*value.max()
    f = vect[:,keep]*np.sqrt(value[keep])
    power, axes = np.linalg.eigh(f.T @ covariance @ f)
    best = np.argsort(power)[::-1]
    if rank>len(best) or power[best[rank-1]]<1.e-15:
        raise ValueError(f'Rank {rank} exceeds resolved trajectory rank')
    best = best[:rank]
    encoder = (f @ axes[:,best])/np.sqrt(power[best])
    decoder = encoder.T @ covariance
    embedding = np.empty((n,rank),dtype='f4')
    for start in range(0,n,8192):
        X = fields[start:start+8192].reshape(-1,width).astype('f8')-base
        embedding[start:start+len(X)] = X @ encoder
    blocks = np.vstack((decoder,base)).reshape(rank+1,modes,4)
    weights = np.zeros((rank+1,4,modes+6),dtype='f4')
    for c in range(4):
        weights[:,c,feature_indices(c,modes)] = blocks[:,:,c]/SCALE[c]
    residual = max(0., 1.-power[best].sum()/power.sum())
    return embedding, weights, float(np.sqrt(residual))


@torch.no_grad()
def distill(args):
    tic = perf_counter()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True,exist_ok=False)
    protocol = read_json(HERE/'protocol.json')
    if sha(args.teacher) != protocol["reference_checkpoint_sha256"]:
        raise ValueError("Wrong registered synthetic teacher")
    teacher = load_teacher(args.teacher).eval()
    cfg = teacher.config
    subdivisions = cfg["slabs"]
    njet = 2*(subdivisions-1)
    modes = 10+njet
    lookup = teacher.lookup.numpy()
    config = dict(origin=cfg['origin'],shape=cfg['shape'],spacing=cfg['spacing'],
                  rank=args.rank, width=2*(modes+6), depth=1, features='forcing',
                  decoder_kind='conditional', subdivisions=subdivisions,
                  seed=args.seed, wall_width_m=.00045, outlet_width_m=teacher.outlet_gate.width)
    outlet = dict(vertices=teacher.outlet_gate.vertices,triangles=teacher.outlet_gate.faces,
                  width_m=config['outlet_width_m'])
    fields = np.zeros((int(lookup.max())+1,modes,4),dtype='f4')
    banks = teacher.main().numpy()
    fields[:,:3] = banks[:,0]
    fields[:,3:6] = banks[:,1]-banks[:,0]
    del banks
    print('Projecting smooth teacher modes onto the single cubic grid',flush=True)
    project_modes(teacher.grid,teacher.background_grid,teacher.slope().numpy(),lookup,fields[:,6:10])
    project_modes(teacher.grid,teacher.coarse,teacher.modes_table().numpy(),lookup,
                  fields[:,10:],teacher.node_lookup.numpy(),(cfg['zlo'],cfg['zhi']))
    geometry_path = SOURCE / 'dense/spatial_ids.npz'
    with np.load(geometry_path,allow_pickle=False) as g:
        rng = np.random.default_rng(args.seed)
        xyz = g['xyz']
        rows = rng.choice(len(xyz),args.cov_sites+args.check_sites,replace=False)
        x = torch.from_numpy(xyz[rows])
        ids = g['point_id'][rows]
    samples = []
    for pts in x[:args.cov_sites].split(256):
        i,w = teacher.grid(pts)
        samples.append(np.einsum('nk,nkmc->nmc',w.numpy(), fields[lookup[i.numpy()]]))
    print('Fitting weighted trajectory PCA and initializing nonlinear readout',flush=True)
    metric = temporal_metric(teacher,modes,subdivisions)
    embed, weights, residual = compress(fields,np.concatenate(samples),metric,args.rank)
    del fields
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed)
        model = ConditionalField(config,teacher.lookup,teacher.wall_vertices,teacher.wall_faces,teacher.table,outlet)
    model.embedding.weight.copy_(torch.from_numpy(embed))
    model.decoder.set_linear_start(torch.from_numpy(weights))
    model.eval()
    torch.save(dict(kind='direct_embedding',config=config,state=model.state_dict()),args.out/'model.pt')
    np.savez_compressed(args.out/'training_geometry_ids.npz',
                        covariance_point_ids=ids[:args.cov_sites],diagnostic_point_ids=ids[args.cov_sites:])
    write_json(args.out/'config.json',dict(model=config, mode='synthetic neural teacher transfer, no CFD targets',
                teacher=str(args.teacher.resolve()),teacher_sha256=sha(args.teacher),
                covariance_source=str(geometry_path),covariance_source_sha256=sha(geometry_path),
                seed=args.seed,threads=args.threads,training_frames=[410,415,420],
                covariance_population='75% compact nodes and 25% permitted native coordinates',
                samples=args.cov_sites,diagnostic_sites=args.check_sites,clock_samples=201,
                transfer='separable tridiagonal cubic projection and joint trajectory PCA',
                source_hashes={name:sha(HERE/name) for name in ('field.py','conditional.py','fit_conditional.py')}))
    write_json(args.out/'freeze.json',dict(model_sha256=sha(args.out/'model.pt'),
               config_sha256=sha(args.out/'config.json'),seconds=perf_counter()-tic,
               normalized_untruncated_trajectory_rms_fraction=residual))
    print('Frozen',args.out/'model.pt','PCA RMS fraction',residual,flush=True)
    times = np.unique(np.r_[np.arange(410,421)/100,4.10+np.arange(1,24)/240])
    sums = np.zeros((len(times),4))
    for pts in x[args.cov_sites:].split(128):
        tf = teacher.encode(pts)
        sf = model.encode(pts,distance=tf['depth'])
        for j,time in enumerate(times):
            t = torch.full((len(pts),),time,dtype=torch.float64)
            truth = teacher.decode(tf,t).double()
            err = model.decode(sf,t).double()-truth
            sums[j] += [err[:,:3].square().sum(),truth[:,:3].square().sum(),
                        err[:,3].square().sum(),truth[:,3].square().sum()]
    errors = 100*np.sqrt(sums[:,[0,2]]/sums[:,[1,3]])
    write_json(args.out/'teacher_agreement.json',dict(source='synthetic teacher, training geometry only',
               sites=args.check_sites,by_time=[dict(t=t,u_pct=u,p_pct=p) for t,(u,p) in zip(times,errors)],
               max_pct=errors.max(axis=0).tolist(),elapsed_seconds=perf_counter()-tic))
    print('Worst synthetic discrepancy %:',errors.max(axis=0),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--teacher',type=Path,default=ROOT/'results/neural_pinn_20261123/compact20_wall180/model.pt')
    parser.add_argument('--rank',type=int,default=48)
    parser.add_argument('--threads',type=int,default=3)
    parser.add_argument('--seed',type=int,default=271163)
    parser.add_argument('--cov-sites',type=int,default=8192)
    parser.add_argument('--check-sites',type=int,default=1024)
    options = parser.parse_args()
    with threadpool_limits(options.threads):
        distill(options)
