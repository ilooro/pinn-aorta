"""Fit smooth LocalFlow anchor neurons on the permitted native observations using CPU PCG."""
import argparse
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
import torch
from threadpoolctl import threadpool_limits

from examples.navier_stokes_aorta.inlet_profile import read_transport_properties
from .neural10_data import DEFAULT, ROOT, SOURCE, load, read_json, sha, write_json
from .neural10_model import CubicGrid, LocalFlow, load_model


INLET = ROOT / "data/Aorta_ryzhov_01_refined/inlet/cont_param/transportProperties"


def endpoint_guard(data_path,extra):
    # Enforce provenance before loading even the geometry or constructing the
    # network. No checkpoint, evaluator file or other observation is readable.
    inputs = {data_path.resolve(),INLET,SOURCE/"dense/native_410.npz",SOURCE/"dense/native_420.npz",
              SOURCE/"data/geometry.npz",SOURCE/"data/stencil_mask.npz"}
    if extra is not None:
        inputs.update((extra/name).resolve() for name in
                      ("manifest.json","spatial_ids.npz","frame_410.npz","frame_420.npz"))
    reads = set()
    def inspect(event, args):
        if event != "open" or not isinstance(args[0],(str,bytes,Path)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if args[2] & (os.O_WRONLY | os.O_RDWR) or not path.is_relative_to(ROOT):
            return
        if path.suffix in {".py",".pyc",".pyd",".dll"}:
            return
        if path not in inputs:
            raise PermissionError(f"Unexpected endpoint-only training input: {path}")
        reads.add(str(path.relative_to(ROOT)))
    sys.addaudithook(inspect)
    return reads


def grid_model(xyz,spacing,vertices,faces,table,previous):
    origin = np.minimum(vertices.min(0),xyz.min(0))-3*spacing
    shape = np.ceil((np.maximum(vertices.max(0),xyz.max(0))-origin)/spacing).astype(int)+4
    grid = CubicGrid(origin,shape,spacing)
    used = np.zeros(grid.size,bool)
    for start in range(0,len(xyz),4096):
        idx,_ = grid(torch.from_numpy(xyz[start:start+4096]))
        used[idx.numpy().ravel()] = True
    lookup = np.zeros(grid.size,"i4")
    lookup[used] = np.arange(1,used.sum()+1)
    cfg = dict(previous,origin=origin.tolist(),shape=shape.tolist(),spacing=spacing)
    return LocalFlow(cfg,vertices,faces,table,lookup,int(used.sum())+1)


def design(model, xyz):
    n, size = len(xyz), len(model.coefficients)
    ii, ww = np.empty((n,64),"i4"), np.empty((n,64),"f4")
    for start in range(0,n,4096):
        sl = slice(start,min(start+4096,n))
        idx, w = model.grid(torch.from_numpy(xyz[sl]))
        ii[sl], ww[sl] = model.lookup[idx].numpy(), w.numpy()
    return sparse.csr_matrix((ww.ravel(), ii.ravel(), np.arange(0,64*n+1,64,dtype="i4")),shape=(n,size))


def spline_nodes(model):
    lookup = model.lookup.numpy()
    active = np.flatnonzero(lookup)
    order = np.argsort(lookup[active])
    nodes = np.stack(np.unravel_index(active[order],model.grid.shape),axis=1)
    grid_xyz = model.grid.origin.numpy()+nodes*model.grid.spacing
    return nodes, grid_xyz


def curvature_penalty(model, nodes):
    lookup = model.lookup.numpy().reshape(model.grid.shape)
    size = len(model.coefficients)
    reg = sparse.csr_matrix((size,size),dtype="f4")
    for axis in range(3):
        step = np.eye(3,dtype=int)[axis]
        valid = (nodes[:,axis] > 0) & (nodes[:,axis] < model.grid.shape[axis]-1)
        loc = nodes[valid]
        triplets = np.stack([lookup[tuple(q.T)] for q in (loc-step,loc,loc+step)],axis=1)
        triplets = triplets[(triplets>0).all(1)]
        count = len(triplets)
        d2 = sparse.csr_matrix((np.tile(np.array([1,-2,1],"f4"),count),triplets.ravel(),
                                np.arange(0,3*count+1,3,dtype="i4")),shape=(count,size))
        reg += d2.T @ d2
    return reg.tocsr()


def local_prior(grid_xyz, xyz, targets, depth, h, k):
    # Quadratic moving least squares at each active spline knot. Work in a
    # local dimensionless frame with stabilised curvature in one-sided clouds.
    tree = cKDTree(xyz)
    n_f = targets.shape[1]
    g = np.tanh(depth/.00045).clip(.014)
    values = np.column_stack(((targets[:,:,:3]/g[:,None,None]).reshape(len(xyz),3*n_f), targets[:,:,3]))
    out = np.zeros((1+len(grid_xyz),4*n_f),"f4")
    for start in range(0,len(grid_xyz),256):
        q = grid_xyz[start:start+256]
        dist, ix = tree.query(q,k=k,workers=1)
        r = np.maximum(dist[:,-1:],h*.35)
        delta = (xyz[ix]-q[:,None,:])/r[:,:,None]
        dx,dy,dz = delta.transpose(2,0,1)
        basis = np.stack((np.ones_like(dx),dx,dy,dz,dx**2,dy**2,dz**2,dx*dy,dx*dz,dy*dz),axis=-1)
        weights = np.exp(-2.5*(dist/r)**2)
        adjoint = (basis*weights[:,:,None]).transpose(0,2,1)
        gram = adjoint @ basis
        ixdiag = np.arange(10)
        gram[:,ixdiag,ixdiag] += np.array([1e-8,.011,.011,.011,.08,.08,.08,.08,.08,.08])
        coeff = np.linalg.solve(gram, adjoint @ values[ix])
        # Cubic cardinal B-spline convolution adds h²/6 times the Laplacian.
        # Invert that term in well-supported neighborhoods before refinement.
        deblur = (h/r)**2 / 3 * np.exp(-3*(dist[:,:1]/r)**2)
        smoothed = coeff[:,0] - deblur*coeff[:,4:7].sum(1)
        lo,hi = values[ix].min(1),values[ix].max(1)
        out[1+start:1+start+len(q)] = smoothed.clip(lo-.35*(hi-lo),hi+.35*(hi-lo))
    return out


class Equations:
    def __init__(self, m, reg, depth, n_frames, u_penalty, p_penalty, ridge, wall_u_power, wall_p):
        self.m, self.mt, self.reg = m, m.T.tocsr(), reg
        self.nu = 3*n_frames
        g, s = np.tanh(depth/.00045), np.exp(-depth/.00045)
        self.observation_scale = np.maximum(g,.022)**(-wall_u_power)
        self.weights = [g*(1-s)*self.observation_scale,g*s*self.observation_scale]
        self.pressure_weights = [1-s,s] if wall_p else [np.ones_like(g),np.zeros_like(g)]
        self.wall_p = wall_p
        self.smooth = np.r_[np.full(self.nu,u_penalty),np.full(n_frames,p_penalty)].astype("f4")
        self.ridge = ridge
        squared = m.power(2).T
        prior_diag = reg.diagonal()[:,None]*self.smooth+ridge
        self.diag = []
        for bank,w in enumerate(self.weights):
            d = np.broadcast_to((squared @ (w*w))[:,None], (m.shape[1],4*n_frames)).copy()
            d[:,self.nu:] = (squared @ self.pressure_weights[bank]**2)[:,None]
            self.diag.append(d+prior_diag)
        self.diag = np.stack(self.diag)

    def predict(self, c):
        y = self.m @ c[0]
        y[:,:self.nu] *= self.weights[0][:,None]
        if self.wall_p:
            other = self.m @ c[1]
            y[:,self.nu:] *= self.pressure_weights[0][:,None]
            y[:,self.nu:] += other[:,self.nu:]*self.pressure_weights[1][:,None]
            y[:,:self.nu] += other[:,:self.nu]*self.weights[1][:,None]
        else:
            y[:,:self.nu] += (self.m @ np.ascontiguousarray(c[1,:,:self.nu]))*self.weights[1][:,None]
        return y

    def adjoint(self, y):
        data = y.copy()
        data[:,:self.nu] *= self.weights[0][:,None]
        data[:,self.nu:] *= self.pressure_weights[0][:,None]
        left = self.mt @ data
        if self.wall_p:
            data[:,:self.nu] = y[:,:self.nu]*self.weights[1][:,None]
            data[:,self.nu:] = y[:,self.nu:]*self.pressure_weights[1][:,None]
            right = self.mt @ data
        else:
            right = np.zeros_like(left)
            right[:,:self.nu] = self.mt @ (y[:,:self.nu]*self.weights[1][:,None])
        return np.stack([left,right])

    def normal(self,c):
        z = self.adjoint(self.predict(c))
        for i in (0,1):
            z[i] += (self.reg @ c[i])*self.smooth + self.ridge*c[i]
        return z


def fit(a):
    started = time.perf_counter()
    a.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    mode = read_json(a.data)["mode"]
    if mode == "two" and a.layout is not None:
        raise ValueError("The endpoint diagnostic requires a fresh geometry-only layout")
    trace = endpoint_guard(a.data,a.extra) if mode=="two" else None
    xyz, vals, depth, ids, geom, frames = load(a.data)
    if a.extra:
        from .neural10_extra import extra_rows
        add = extra_rows(a.extra,frames,ids)
        xyz,vals,depth,ids = (np.concatenate((v,extra)) for v,extra in zip((xyz,vals,depth,ids),add))
        del add
    if a.layout:
        model = load_model(a.layout,"cpu")
        if list(frames) != model.config["frames"]:
            raise ValueError("Layout is from a different training-frame set")
        if a.spacing is not None or a.extra:
            model = grid_model(xyz,a.spacing or model.grid.spacing,model.wall_vertices.numpy(),
                               model.wall_faces.numpy(),model.table.numpy(),model.config)
    else:
        vertices = geom["wall_vertices"]
        h = .0028
        origin = np.minimum(vertices.min(0),xyz.min(0))-3*h
        shape = np.ceil((np.maximum(vertices.max(0),xyz.max(0))-origin)/h).astype(int)+4
        cfg = dict(frames=list(frames),coarse_origin=origin.tolist(),coarse_shape=shape.tolist(),
                   coarse_spacing=h,velocity="flow",pressure="lagged")
        table = read_transport_properties(INLET)[0]
        model = grid_model(xyz,a.spacing or .00078,vertices,geom["wall_faces"],table,cfg)
    args = {k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    write_json(a.out/"config.json",dict(options=args,frames=frames,layout_sha256=sha(a.layout) if a.layout else None,data_sha256=sha(a.data),
               seed="deterministic CPU least squares; complete training set",observations_per_frame=len(ids),
               initialization="All banks refit from scratch with local quadratic prior. All temporal correction weights zeroed.",
               regularization="Squared second differences of active coefficient triplets along each axis and weak ridge to local prior.",
               source_sha256=sha(Path(__file__)),extra_manifest_sha256=sha(a.extra/"manifest.json") if a.extra else None))
    nodes,grid_xyz = spline_nodes(model)
    print(f"Fitting local quadratic prior at {len(nodes)} active knots",flush=True)
    prior = local_prior(grid_xyz,xyz,vals,depth,model.grid.spacing,a.neighbors)
    target = np.column_stack((vals[:,:,:3].reshape(len(xyz),-1),vals[:,:,3]))
    eq = Equations(design(model,xyz),curvature_penalty(model,nodes),depth,len(frames),a.u_penalty,
                   a.p_penalty,a.ridge,a.wall_u_power,a.wall_p)
    target[:,:eq.nu] *= eq.observation_scale[:,None]
    c = np.stack([prior,prior])
    rhs = eq.adjoint(target) + a.ridge*c
    residual = rhs - eq.normal(c)
    scaled = residual/eq.diag
    direction = scaled.copy()
    norm = np.sum(scaled*residual,axis=(0,1),dtype=np.float64)
    prep = time.perf_counter()-started
    print(f"Regularized fit ready in {prep:.1f}s",flush=True)
    def save_checkpoint(step):
        n_f = len(frames)
        model.config.update(anchor_fit_kind="regularized_local_quadratic",fit_steps=step,
                            anchor_fit_observations=len(ids),anchor_fit_spacing=model.grid.spacing)
        params = model.coefficients.detach().numpy()
        params[:,:,:,:3] = c[:,:,:3*n_f].transpose(1,0,2).reshape(len(prior),2,n_f,3)
        params[:,:,:,3] = c[:,:,3*n_f:].transpose(1,0,2) if a.wall_p else c[0,:,None,3*n_f:]
        with torch.no_grad():
            model.bubbles.zero_()
        path = a.out / f"anchors_{step:04d}.pt"
        model.save(path)
        print(f"{step} PCG iterations, {time.perf_counter()-started:.1f}s, {path}",flush=True)
    for step in range(1,a.steps+1):
        image = eq.normal(direction)
        alpha = norm/np.maximum(1e-40,np.sum(direction*image,axis=(0,1),dtype=np.float64))
        c += direction*alpha.astype("f4")
        residual -= image*alpha.astype("f4")
        scaled = residual/eq.diag
        new = np.sum(scaled*residual,axis=(0,1),dtype=np.float64)
        direction = scaled + direction*(new/np.maximum(1e-40,norm)).astype("f4")
        norm = new
        if step == a.steps or step in a.save_at:
            save_checkpoint(step)
    write_json(a.out/"stage.json",{"steps":a.steps,"setup_s":prep,"total_s":time.perf_counter()-started})
    if trace is not None:
        write_json(a.out/"endpoint_read_audit.json",{"frame_ids":list(frames),"checkpoint_loaded":False,
                   "workspace_data_files_read":sorted(trace)})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--layout",type=Path,help="Previous LocalFlow checkpoint supplying geometry and basis layout only")
    src.add_argument("--from-geometry",action="store_true",help="Build the complete network from scratch, without a checkpoint")
    p.add_argument("--data",type=Path,default=DEFAULT/"three.json")
    p.add_argument("--extra",type=Path,help="Optional disjoint observations produced by neural10_extra")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=42)
    p.add_argument("--spacing",type=float,help="Optionally construct new compact neurons from the allowed observations")
    p.add_argument("--neighbors",type=int,default=64)
    p.add_argument("--u-penalty",type=float,default=.002)
    p.add_argument("--p-penalty",type=float,default=.03)
    p.add_argument("--ridge",type=float,default=.0005)
    p.add_argument("--wall-u-power",type=float,default=0,help="Multiply velocity residual by max(tanh(depth/450um),.022)^(-power)")
    p.add_argument("--wall-p",action="store_true",help="Fit distinct pressure banks for the bulk and surface layer")
    p.add_argument("--save-at",nargs="*",type=int,default=[])
    a=p.parse_args()
    if min(a.steps,a.neighbors,a.u_penalty,a.p_penalty,a.ridge)<=0:
        p.error("Positive fit steps, support and regularization required")
    with threadpool_limits(1):
        fit(a)
