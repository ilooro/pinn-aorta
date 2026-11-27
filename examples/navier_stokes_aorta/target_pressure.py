"""Geometry-only pressure inertance and an anchored pressure reconstruction.

The harmonic solution is the instantaneous pressure response to a unit change
of the prescribed inlet acceleration. It has homogeneous Neumann wall data
and the same zero-pressure outlets as the CFD problem.
"""
import argparse
from collections import OrderedDict
import hashlib
import importlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyvista as pv
import torch
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg, LinearOperator
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from .efficient_evaluate import REPO, digest
from .inlet_profile import ContinuousInletProfile
from .three_frame_prepare import read_mesh


SERIES = REPO / "artifacts/aorta_20261119"
SOURCE = REPO.parent / "plots/source_dense_4.10_4.20"
INLET = REPO.parent / "data/Aorta_ryzhov_01_refined/inlet/cont_param/transportProperties"


def centers_and_flux(patch):
    tri = patch.triangulate()
    xyz = tri.points[tri.faces.reshape(-1, 4)[:, 1:]].astype(float)
    centers = xyz.mean(axis=1)
    area = np.linalg.norm(np.cross(xyz[:, 1]-xyz[:, 0], xyz[:, 2]-xyz[:, 0]), axis=1) / 2
    return centers, area


def image_domain(patches, spacing):
    surface = pv.merge(list(patches.values())).extract_surface().clean().triangulate()
    xyz = surface.points
    origin = xyz.min(axis=0).astype(float) - 2.37*spacing
    shape = np.ceil((xyz.max(axis=0)-origin)/spacing).astype(int) + 4
    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(surface)
    stencil.SetOutputOrigin(*origin)
    stencil.SetOutputSpacing(spacing, spacing, spacing)
    stencil.SetOutputWholeExtent(0, int(shape[0]-1), 0, int(shape[1]-1), 0, int(shape[2]-1))
    image = vtk.vtkImageStencilToImage()
    image.SetInputConnection(stencil.GetOutputPort())
    image.SetOutputScalarTypeToUnsignedChar()
    image.SetOutsideValue(0)
    image.SetInsideValue(1)
    image.Update()
    mask = vtk_to_numpy(image.GetOutput().GetPointData().GetScalars()).reshape(shape, order="F") != 0
    labels, n = ndimage.label(mask)
    if not n:
        raise ValueError("Empty native lumen image")
    mask = labels == np.bincount(labels.ravel())[1:].argmax()+1
    return origin, mask


def solve(spacing, output):
    tic = perf_counter()
    paths = {k: SOURCE / k / "source_4.10.vtp" for k in ("aortaWall","inlet","outlet1","outlet2")}
    patches = {k:read_mesh(p) for k,p in paths.items()}
    origin, mask = image_domain(patches, spacing)
    indices = np.argwhere(mask)
    xyz = origin + spacing*indices
    n = len(xyz)
    tree = cKDTree(xyz)
    ids = np.full(mask.shape, -1, dtype=np.int32)
    ids[mask] = np.arange(n)
    row, col = [], []
    for axis in range(3):
        left = np.take(ids, np.arange(ids.shape[axis]-1), axis=axis)
        right = np.take(ids, np.arange(1,ids.shape[axis]), axis=axis)
        inside = (left >= 0) & (right >= 0)
        l, r = left[inside], right[inside]
        row.extend((l,r))
        col.extend((r,l))
    row, col = np.concatenate(row), np.concatenate(col)
    weighted_degree = np.bincount(row, minlength=n).astype(float)
    rhs = np.zeros(n)
    bc_stats = {}
    profile = ContinuousInletProfile(INLET)
    for part in ("inlet","outlet1","outlet2"):
        center, area = centers_and_flux(patches[part])
        dd, idx = tree.query(center)
        if part == "inlet":
            shape = profile.factor * profile.shape(center[:,0], center[:,1])
            # Internal-face conductance is h, physical RHS has units of area.
            np.add.at(rhs, idx, -area*shape/spacing)
        else:
            # A cut boundary receives the true triangle area. Distance is
            # projected onto its normal, with a small-cell conditioning floor.
            normal = np.linalg.svd(center-center.mean(0), full_matrices=False)[2][-1]
            gap = np.maximum(np.abs((xyz[idx]-center) @ normal), .15*spacing)
            np.add.at(weighted_degree, idx, area/(spacing*gap))
        bc_stats[part] = dict(area_m2=float(area.sum()), sites=len(np.unique(idx)), max_gap_m=float(dd.max()))
    matrix = sparse.csr_matrix((-np.ones(len(row)), (row,col)), shape=(n,n))+sparse.diags(weighted_degree)
    # A constant-per-2x2x2-block coarse solve removes the slow axial modes.
    # Use additional coarse levels to keep the direct solve small.
    levels = []
    A, coords = matrix.tocsr(), indices
    while A.shape[0] > 2000:
        cells, group = np.unique(coords//2, axis=0, return_inverse=True)
        P = sparse.csr_matrix((np.ones(len(group)), (np.arange(len(group)),group)))
        levels.append((A, .7/A.diagonal(), P))
        coords, A = cells, (P.T@A@P).tocsr()
    coarse = sparse.linalg.factorized(A.tocsc())
    def cycle(i, r):
        if i == len(levels):
            return coarse(r)
        a, w, p = levels[i]
        z = w*r
        z += p @ cycle(i+1,p.T @ (r-a@z))
        return z + w*(r-a@z)
    preconditioner = LinearOperator(matrix.shape, matvec=lambda r:cycle(0,r))
    iterations = 0
    def count(_):
        nonlocal iterations
        iterations += 1
    with threadpool_limits(limits=2):
        phi, info = cg(matrix, rhs, M=preconditioner, rtol=2e-8, atol=0, maxiter=2500, callback=count)
    if info:
        raise RuntimeError(f"Potential solve failed, cg returned {info}")
    # Extend the scalar potential from the fluid to adjacent exterior grid
    # nodes for continuous boundary queries; use a zero normal extension.
    grid = np.zeros(mask.shape, dtype=np.float32)
    grid[mask] = phi.astype("f4")
    nearest = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    grid = grid[tuple(nearest)]
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    np.savez_compressed(output, origin=origin, spacing=spacing, phi=grid,
                        levels=len(levels), n=n, inlet_q_table=profile.temporal_np)
    record = dict(spacing_m=spacing, unknowns=n, iterations=iterations, shape=list(map(int,mask.shape)),
                  relative_residual=float(np.linalg.norm(matrix@phi-rhs)/np.linalg.norm(rhs)),
                  rhs_integral_m2=float(rhs.sum()*spacing), bc=bc_stats,
                  inputs={p.as_posix():digest(p) for p in [*paths.values(),INLET]},
                  potential_min=float(phi.min()), potential_max=float(phi.max()),
                  seconds=perf_counter()-tic, sha256=digest(output))
    output.with_suffix(".json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in record.items() if k!="inputs"}),flush=True)


class Pressure:
    def __init__(self, potential, frames):
        self.frames = np.asarray(frames,dtype=float)/100
        self.origin = potential["origin"]
        self.spacing = float(potential["spacing"])
        self.phi = potential["phi"]
        self.table = potential["inlet_q_table"]
        self.q_a,self.dq_a = self.wave(self.frames)
        self.phase_cache={}

    def wave(self,t):
        knots,q = self.table.T
        t = np.asarray(t, dtype=float)
        # Match the discretization of the prescribed inlet forcing at a knot.
        rounded = np.round(t, 2)
        t = np.where(np.abs(t-rounded) < 3e-7, rounded, t)
        i = (np.searchsorted(knots,t)-1).clip(0,len(q)-2)
        rate = (q[i+1]-q[i])/(knots[i+1]-knots[i])
        return q[i]+(t-knots[i])*rate,rate

    def spatial(self, xyz):
        return ndimage.map_coordinates(self.phi, ((xyz-self.origin)/self.spacing).T,
                                       order=1, prefilter=False, mode="nearest")

    def lagged_phase(self, t, diameters):
        # Convective pressure adjusts to the inlet waveform over a transit
        # time. Use a prescribed diameter/peak-velocity time, independent of
        # internal pressure labels. Integrate the history of q|q| from t=0.
        if diameters not in self.phase_cache:
            knots,q = self.table.T
            within = (knots>=4.10) & (knots<=4.20)
            diameter = 2*np.sqrt(.000124809864588571/np.pi)
            tau = diameters*diameter/np.max(np.abs(q[within]))
            clock = np.linspace(0.,4.21,4211)
            signal = np.interp(clock,knots,q)
            forcing = signal*abs(signal)
            phase = np.empty_like(forcing)
            phase[0] = forcing[0]
            dt = clock[1]
            decay=np.exp(-dt/tau)
            for i in range(1,len(clock)):
                slope=(forcing[i]-forcing[i-1])/dt
                phase[i]=decay*phase[i-1]+(1-decay)*forcing[i-1]+slope*(dt-tau*(1-decay))
            self.phase_cache[diameters]=(clock,phase)
        return np.interp(t,*self.phase_cache[diameters])

    def predict(self, phi, anchors, t, mode="q2"):
        t = np.broadcast_to(t,(len(phi),))
        q,dq = self.wave(t)
        seg = np.clip(np.searchsorted(self.frames,t)-1,0,len(self.frames)-2)
        if mode == "time":
            s = (t-self.frames[seg])/(self.frames[seg+1]-self.frames[seg])
        elif mode == "q2":
            scale = self.q_a*abs(self.q_a)
            s = (q*abs(q)-scale[seg])/(scale[seg+1]-scale[seg])
        elif mode == "stroke":
            # Accumulated flow volume since the preceding anchor is a smooth
            # phase for convection of the axial velocity profile.
            knots, values = self.table.T
            integ = np.r_[0., np.cumsum(.5*(values[:-1]+values[1:])*np.diff(knots))]
            def primitive(times):
                j = np.clip(np.searchsorted(knots,times)-1,0,len(knots)-2)
                qt,_ = self.wave(times)
                return integ[j] + .5*(values[j]+qt)*(times-knots[j])
            a = primitive(self.frames)
            s = (primitive(t)-a[seg])/(a[seg+1]-a[seg])
        elif mode in ("lag1r","lag1d","lag2d"):
            distance={"lag1r":.5,"lag1d":1.,"lag2d":2.}[mode]
            a=self.lagged_phase(self.frames,distance)
            s=(self.lagged_phase(t,distance)-a[seg])/(a[seg+1]-a[seg])
        else:
            raise ValueError(mode)
        residual = anchors - phi[:,None]*self.dq_a[None,:]
        idx = np.arange(len(phi))
        return phi*dq + (1-s)*residual[idx,seg] + s*residual[idx,seg+1]


def anchor_points(dense, frames):
    xyz = ids = None
    pressures = []
    for f in frames:
        with np.load(dense/f"native_{f}.npz", allow_pickle=False) as z:
            if xyz is None:
                xyz, ids = z["xyz"], z["point_id"]
            if (not np.array_equal(ids,z["point_id"]) or not np.array_equal(xyz,z["xyz"])
                    or not np.all(z["frame_id"]==f)):
                raise ValueError(f"Unmatched native training pairs at {f}")
            pressures.append(z["p"])
    return xyz, np.column_stack(pressures)


class PressureField:
    """Predict physical kinematic pressure from the self-contained npz payload."""
    def __init__(self, payload):
        self.approx = Pressure(payload,payload["frames"])
        self.mode = str(payload["mode"])
        self.xyz = payload["xyz"]
        self.anchor_p = payload["anchor_p"]
        self.tree = cKDTree(self.xyz)
        self.cap_planes = payload.get("cap_planes")

    def cap_factor(self,xyz):
        if self.cap_planes is None:
            return np.ones(len(xyz),dtype="f4")
        factor=np.ones(len(xyz))
        for plane in self.cap_planes:
            center, normal, radius = plane[:3],plane[3:6],plane[6]
            d=xyz-center
            gap=np.abs(d@normal)
            nearby=np.linalg.norm(d,axis=1)<radius+self.approx.spacing
            # Resolve the physical Dirichlet plane through the half-cell
            # omitted by the cell-centred harmonic solve.
            s=np.clip(gap/(.5*self.approx.spacing),0.,1.)
            factor[nearby]=np.minimum(factor[nearby],(s*(2-s))[nearby])
        return factor

    def anchors(self, points):
        result=[]
        for offset in range(0,len(points),2048):
            xyz = points[offset:offset+2048]
            r, idx = self.tree.query(xyz,k=40)
            radius = np.maximum(r[:,-1:],1e-7)
            x,y,z = ((self.xyz[idx]-xyz[:,None])/radius[:,:,None]).transpose(2,0,1)
            a = np.stack((np.ones_like(x),x,y,z,x*x,y*y,z*z,x*y,x*z,y*z),axis=-1)
            r2 = (r/radius)**2
            atw = (a*(np.exp(-3*r2)/(.04+r2))[:,:,None]).swapaxes(1,2)
            normal = atw@a
            j = np.arange(10)
            normal[:,j,j] += [0]+[1e-5]*3+[.001]*6
            result.append(np.linalg.solve(normal,atw@self.anchor_p[idx])[:,0])
        return np.concatenate(result)

    def predict(self, xyz, t):
        return self.cap_factor(xyz)*self.approx.predict(self.approx.spatial(xyz), self.anchors(xyz), t, self.mode)


def load_pressure(checkpoint):
    with np.load(checkpoint,allow_pickle=False) as z:
        return PressureField(dict(z))


class FlowWithPressure(torch.nn.Module):
    """Combine a frozen velocity predictor with the harmonic pressure head."""
    def __init__(self, velocity, pressure):
        super().__init__()
        self.velocity=velocity
        self.pressure=pressure
        self.cache=OrderedDict()

    def forward(self,xyzt):
        velocity=self.velocity(xyzt)[:,:3]
        xyz=np.ascontiguousarray(xyzt[:,:3].detach().cpu().numpy())
        key=(xyz.shape,hashlib.blake2b(xyz,digest_size=16).digest())
        if key not in self.cache:
            self.cache[key]=(self.pressure.approx.spatial(xyz),self.pressure.anchors(xyz),self.pressure.cap_factor(xyz))
            if len(self.cache)>64:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        phi,anchors,cap=self.cache[key]
        out=cap*self.pressure.approx.predict(phi,anchors,xyzt[:,3].detach().cpu().numpy(),self.pressure.mode)
        return torch.column_stack((velocity,torch.as_tensor(out,dtype=xyzt.dtype,device=xyzt.device)))


def load_model(checkpoint, device="cpu"):
    """Read a JSON with velocity_loader, velocity_checkpoint and pressure_checkpoint (repo-relative)."""
    spec=json.loads(Path(checkpoint).read_text(encoding="utf-8-sig"))
    mod,fn=spec["velocity_loader"].split(":")
    velocity=getattr(importlib.import_module(mod),fn)(REPO/spec["velocity_checkpoint"],device)
    if hasattr(velocity,"eval"):
        velocity.eval()
    return FlowWithPressure(velocity,load_pressure(REPO/spec["pressure_checkpoint"])).to(device).eval()


def pack(potential,dense,frames,mode,output):
    if output.exists():
        raise FileExistsError(output)
    with np.load(potential,allow_pickle=False) as z:
        data = dict(z)
    xyz, p = anchor_points(dense,frames)
    planes=[]
    for part in ("outlet1","outlet2"):
        vertices=read_mesh(SOURCE/part/"source_4.10.vtp").points.astype(float)
        center=vertices.mean(0)
        normal=np.linalg.svd(vertices-center,full_matrices=False)[2][-1]
        planes.append(np.r_[center,normal,np.max(np.linalg.norm(vertices-center,axis=1))])
    np.savez_compressed(output, **data, xyz=xyz, anchor_p=p, frames=frames, mode=mode, cap_planes=planes)
    rec = dict(mode=mode,frames=frames,phi_sha256=digest(potential),checkpoint_sha256=digest(output),
               frames_sha256={str(f):digest(dense/f"native_{f}.npz") for f in frames})
    output.with_suffix(".json").write_text(json.dumps(rec,indent=2),encoding="utf-8")


def proxy(potential, output):
    with np.load(potential, allow_pickle=False) as z:
        payload = dict(z)
    xyz, p = anchor_points(SERIES/"dense",(410,420))
    field = PressureField(dict(**payload, frames=(410,420), mode="time", xyz=xyz, anchor_p=p))
    approx = field.approx
    rows = []
    for kind in ("projected", "native"):
        with np.load(SERIES/"data/midpoint"/f"dev_{kind}_415.npz",allow_pickle=False) as z:
            truth = z["p"].astype(float)
            xyz = z["xyz"]
        phi = approx.spatial(xyz)
        pred_anchor = field.anchors(xyz)
        q,dq = approx.wave([4.15])
        for mode in ("time","q2","stroke","lag1r","lag1d","lag2d","linear_time","two_anchor_acceleration"):
            if mode not in ("linear_time","two_anchor_acceleration"):
                predicted = approx.predict(phi,pred_anchor,4.15,mode)
            elif mode == "linear_time":
                predicted = pred_anchor.mean(1)
            else:
                frac=(dq[0]-approx.dq_a[0])/(approx.dq_a[1]-approx.dq_a[0])
                predicted=(1-frac)*pred_anchor[:,0]+frac*pred_anchor[:,1]
            error = predicted-truth
            rows.append(dict(dataset=kind,mode=mode, pressure_relative_pct=100*np.linalg.norm(error)/np.linalg.norm(truth),
                             p_rmse=float(np.sqrt(np.mean(error**2))), p_bias=float(error.mean()), n=len(xyz),
                             phi_mean_m=float(phi.mean())))
    output.write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print(json.dumps(rows),flush=True)


def validate(checkpoint,output):
    field=load_pressure(checkpoint)
    frames=tuple(np.rint(field.approx.frames*100).astype(int))
    if frames==(410,420):
        pairs=[(415,SERIES/"data/midpoint")]
    elif frames==(410,415,420):
        pairs=[(f,SERIES/"data/three") for f in frames]
    else:
        raise ValueError("Unexpected pressure anchors")
    rows=[]
    for f,directory in pairs:
        for kind in ("projected","native"):
            with np.load(directory/f"dev_{kind}_{f}.npz",allow_pickle=False) as z:
                xyz,truth=z["xyz"],z["p"]
            pred=field.predict(xyz,f/100)
            diff=pred-truth
            rows.append(dict(frame=int(f),dataset=kind,relative_pct=float(100*np.linalg.norm(diff)/np.linalg.norm(truth)),
                             rms_m2_s2=float(np.sqrt(np.mean(diff**2)))))
    with np.load(SERIES/"data/geometry.npz") as z:
        xyz=z["outlet_xyz"][::4]
    # Only the independently supplied zero Dirichlet condition at random times.
    t=np.random.default_rng(14192).uniform(4.1,4.2,len(xyz))
    p=field.predict(xyz,t)
    summary=dict(frames=[int(f) for f in frames],rows=rows,outlet_rms_m2_s2=float(np.sqrt(np.mean(p**2))),
                 outlet_abs_max_m2_s2=float(np.max(abs(p))),sha256=digest(checkpoint))
    output.write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="cmd",required=True)
    grid=sub.add_parser("solve")
    grid.add_argument("--spacing",type=float,required=True)
    grid.add_argument("--output",type=Path,required=True)
    probe=sub.add_parser("proxy")
    probe.add_argument("--potential",type=Path,required=True)
    probe.add_argument("--output",type=Path,required=True)
    build=sub.add_parser("pack")
    build.add_argument("--potential",type=Path,required=True)
    build.add_argument("--dense",type=Path,default=SERIES/"dense")
    build.add_argument("--frames",choices=("two","three"),default="three")
    build.add_argument("--mode",choices=("time","q2","stroke","lag1r","lag1d","lag2d"),required=True)
    build.add_argument("--output",type=Path,required=True)
    v=sub.add_parser("validate")
    v.add_argument("--checkpoint",type=Path,required=True)
    v.add_argument("--output",type=Path,required=True)
    opt=p.parse_args()
    if opt.cmd=="solve":
        solve(opt.spacing,opt.output)
    elif opt.cmd=="proxy":
        proxy(opt.potential,opt.output)
    elif opt.cmd=="pack":
        pack(opt.potential,opt.dense,(410,420) if opt.frames=="two" else (410,415,420),opt.mode,opt.output)
    else:
        validate(opt.checkpoint,opt.output)
