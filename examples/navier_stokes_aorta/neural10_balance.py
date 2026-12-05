"""Train neural temporal-mode weights on integral NS balances of body-fitted volumes.

Only geometry is taken from the OpenFOAM agglomeration. Face fluxes, temporal
derivatives and pressure are computed from the coordinate PINN. A Jacobian
optimizer adjusts the network coefficients directly, without time-marching
flow fields, projecting velocities, solving for CFD pressures or using a
solver trajectory as labels.
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.ndimage import convolve1d
from scipy.sparse.linalg import LinearOperator, lsmr
from scipy.spatial import cKDTree
import torch
from threadpoolctl import threadpool_limits

from .inlet_profile import ContinuousInletProfile
from .neural10_data import ROOT, SOURCE, sha, write_json
from .neural10_gauss_newton import NU, Objective, field, spatial, tensor, time_features
from .neural10_model import CubicGrid, load_model
from .neural10_time import TemporalBasis
from .paths import resolve_source


class Composed:
    """Apply two thin sparse operators in sequence without expanding their stencil."""
    def __init__(self, outer, inner):
        self.outer, self.inner = outer, inner
        self.shape = (outer.shape[0], inner.shape[1])

    def __matmul__(self, values):
        return self.outer @ (self.inner @ values)

    @property
    def T(self):
        return Composed(self.inner.T, self.outer.T)


def geometry_ops(z, profile):
    """Oriented surface and viscous flux tests, fitted pressure gradients."""
    cc, vol, i, j, sf, fc = (z[k] for k in ("cc", "volume", "i", "j", "sf", "fc"))
    bo, bs, bx, patch = (z[k] for k in ("boundary_owner", "boundary_sf", "boundary_fc", "boundary_patch"))
    n = len(cc)
    rows, cols = np.r_[i, j], np.r_[j, i]
    inlet, wall, out = patch == 0, patch == 1, patch >= 2
    axis_shape = profile.factor*profile.shape(*bx[inlet, :2].T)
    d = cc[j]-cc[i]
    face_area = np.linalg.norm(sf, axis=1).clip(1e-15)
    face_gap = (sf*d).sum(1)/face_area
    diff = face_area/np.maximum(face_gap, .5*np.linalg.norm(d, axis=1)).clip(1e-8)
    inv_vol = 1/vol
    sum_by = lambda row, w: np.bincount(row, weights=w, minlength=n)
    ba = np.linalg.norm(bs, axis=1).clip(1e-15)
    bn = bs/ba[:, None]
    bd = bx-cc[bo]
    bh = np.maximum(abs((bd*bn).sum(1)), .06*np.linalg.norm(bd, axis=1)).clip(2e-6)
    bk = ba/bh
    wj = np.linalg.norm(cc[i]-fc, axis=1)
    wj /= (wj+np.linalg.norm(cc[j]-fc, axis=1)).clip(1e-15)
    wi = 1-wj
    D = []
    for k in range(3):
        left, right = sf[:, k]*wi, sf[:, k]*wj
        diag = sum_by(i,left)-sum_by(j,right)+sum_by(bo[out],bs[out,k])
        mat = sparse.coo_matrix((np.r_[right, -left], (rows, cols)), shape=(n,n)).tocsr()
        D.append((sparse.diags(inv_vol) @ (sparse.diags(diag)+mat)).tocsr())
    inner_in = sum_by(bo[inlet], bs[inlet,2]*axis_shape)*inv_vol
    conv_in = sum_by(bo[inlet], bs[inlet,2]*axis_shape**2)*inv_vol
    neighbors = sparse.coo_matrix((np.r_[diff,diff],(rows,cols)),shape=(n,n)).tocsr()
    dd = sum_by(i,diff)+sum_by(j,diff)+sum_by(bo[~out],bk[~out])
    lap = (sparse.diags(inv_vol) @ (neighbors-sparse.diags(dd))).tocsr()
    visc_in = sum_by(bo[inlet], bk[inlet]*axis_shape)*inv_vol
    # Distance/area-weighted local linear pressure reconstruction. Outlet
    # faces prescribe absolute p=0. Other boundaries prescribe no normal
    # extrapolation in this gradient, while exterior p is never queried.
    wt = face_area/np.maximum((d*d).sum(1),1e-18)
    gram = np.zeros((n,3,3))
    for a in range(3):
        for b in range(3):
            v = wt*d[:,a]*d[:,b]
            gram[:,a,b] = sum_by(i,v)+sum_by(j,v)+sum_by(bo,ba*bn[:,a]*bn[:,b])
    gram += np.eye(3)*np.maximum(gram.trace(axis1=1,axis2=2)[:,None,None]*1e-7,1e-17)
    inverse = np.linalg.inv(gram)
    xi = np.einsum("nab,nb->na",inverse[i],wt[:,None]*d)
    xj = np.einsum("nab,nb->na",inverse[j],wt[:,None]*d)
    xb = np.einsum("nab,nb->na",inverse[bo[out]],bk[out,None]*bn[out])
    grad = []
    for a in range(3):
        diag = -sum_by(i,xi[:,a])+sum_by(j,xj[:,a])-sum_by(bo[out],xb[:,a])
        off = sparse.coo_matrix((np.r_[xi[:,a], -xj[:,a]], (rows,cols)), shape=(n,n)).tocsr()
        grad.append((sparse.diags(diag)+off).tocsr())
    return D, grad, lap, (inner_in, conv_in, visc_in)


def cross_section_tests(cc, vol, divergence, inlet_div, area, n):
    """Mass flux through oriented faces cutting upstream subvolumes.

    For all cuts placed between the inlet and the first outlet the prescribed
    inflow is the only open boundary of the upstream region. Wall flux is zero.
    The telescoping sum of individual cell face balances leaves the internal
    faces that cross each cut, including all three components of their normals.
    """
    cuts = np.linspace(-.128,-.004,n)
    mask = sparse.csr_matrix((cc[None,:,2]>cuts[:,None])*vol[None,:]/area)
    ops = [(mask @ d).tocsr() for d in divergence]
    for op in ops:
        op.data[abs(op.data)<1e-13]=0
        op.eliminate_zeros()
    return ops,mask @ inlet_div


def face_tests(z):
    """Coordinates and signed measures for direct network surface quadrature."""
    i,j,fc,sf = (z[k] for k in ("i","j","fc","sf"))
    owner,patch,bc,bs = (z[k] for k in ("boundary_owner","boundary_patch","boundary_fc","boundary_sf"))
    vol=z["volume"]
    # Compress boundary triangles sharing an owner and a patch. Keep the true
    # oriented surface measure and the area-weighted centroid of each group.
    group,inv=np.unique(owner.astype("i8")*4+patch,return_inverse=True)
    bo,bp=group//4,group%4
    ba=np.linalg.norm(bs,axis=1)
    area=np.bincount(inv,ba)
    bx=np.column_stack([np.bincount(inv,bc[:,k]*ba)/area for k in range(3)])
    surface=np.column_stack([np.bincount(inv,bs[:,k]) for k in range(3)])
    points=np.concatenate((fc,bx))
    edges=np.arange(len(i))
    bord=np.arange(len(bo))+len(i)
    uv,pv=[],[]
    for k in range(3):
        # Prescribed wall and inlet velocities enter through the explicit
        # boundary forcing. The pressure is prescribed only at the outlets.
        for lst,keep in ((uv,bp>=2),(pv,bp<2)):
            value=np.r_[sf[:,k]/vol[i],-sf[:,k]/vol[j],surface[keep,k]/vol[bo[keep]]]
            mat=sparse.coo_matrix((value,(np.r_[i,j,bo[keep]],np.r_[edges,edges,bord[keep]])),
                                  shape=(len(vol),len(points))).tocsr()
            lst.append(mat)
    return points,uv,pv


def train(args):
    start = perf_counter()
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    model = load_model(args.checkpoint, "cpu")
    cfg = model.config
    if args.refine:
        old=model.coarse
        shape=(np.asarray(old.shape)*2-1).tolist()
        fine=np.zeros((*shape,*model.bubbles.shape[1:]),dtype="f4")
        fine[::2,::2,::2]=model.bubbles.detach().numpy().reshape(*old.shape,*model.bubbles.shape[1:])
        for axis in range(3):
            fine=convolve1d(fine,np.array([1,4,6,4,1])/8,axis=axis,mode="constant")
        model.coarse=CubicGrid(old.origin.numpy(),shape,old.spacing/2)
        cfg.update(coarse_origin=old.origin.tolist(),coarse_shape=shape,coarse_spacing=old.spacing/2)
        model.bubbles=torch.nn.Parameter(torch.from_numpy(fine.reshape(model.coarse.size,*fine.shape[3:])))
    if args.spacing is not None and args.spacing != model.coarse.spacing:
        if torch.count_nonzero(model.bubbles):
            raise ValueError("Preserve a trained modal lattice when continuing from a checkpoint")
        lower = model.coarse.origin.numpy()+3*model.coarse.spacing
        upper = model.coarse.origin.numpy()+(np.asarray(model.coarse.shape)-4)*model.coarse.spacing
        origin = lower-3*args.spacing
        shape = (np.ceil((upper-origin)/args.spacing).astype(int)+4).tolist()
        model.coarse = CubicGrid(origin, shape, args.spacing)
        cfg.update(coarse_origin=origin.tolist(), coarse_shape=shape, coarse_spacing=args.spacing)
        model.bubbles = torch.nn.Parameter(torch.zeros(model.coarse.size, *model.bubbles.shape[1:]))
    if args.pressure:
        model.temporal = TemporalBasis(cfg["frames"],model.table,cfg["velocity"],args.pressure)
        cfg["pressure"] = args.pressure
    model.extend_bubbles(args.harmonics)
    if args.wave_mode:
        if args.harmonics < 2 or (not cfg.get("wave_mode") and torch.count_nonzero(model.bubbles.reshape(model.coarse.size,-1,args.harmonics,4)[:,:,-1])):
            raise ValueError("The prescribed-wave departure needs one independent empty modal slot")
        cfg["wave_mode"] = True
    args.output.mkdir(parents=True, exist_ok=False)
    inlet_path = ROOT/"data/Aorta_ryzhov_01_refined/inlet/cont_param/transportProperties"
    geometry = SOURCE/"data/geometry.npz"
    sources = ("neural10_balance.py","neural10_balance_cuda.py","neural10_gauss_newton.py",
               "neural10_model.py","neural10_time.py","neural10_data.py","inlet_profile.py")
    write_json(args.output/"config.json",dict(arguments={k:str(v) if isinstance(v,Path) else v
                 for k,v in vars(args).items()}, source_sha256=sha(Path(__file__)),
                 dependencies={name: sha(resolve_source(Path(__file__).with_name(name))) for name in sources},
                 initial_weights_sha256=sha(args.checkpoint), mesh_sha256=sha(args.mesh),
                 geometry_sha256=sha(geometry), inlet_sha256=sha(inlet_path), nu=NU,
                 hypothesis="Enforce control-volume mass and vector momentum against trainable coordinate PINN modes",
                 spatial_collocation="all body-fitted volumes; inlet and outlet subsamples saved in collocation.npz"))
    profile = ContinuousInletProfile(inlet_path)
    with np.load(args.mesh) as z:
        # Explicit allowlist prevents loading any external fields or solution state.
        schema = {"cc","volume","i","j","sf","fc","boundary_owner","boundary_patch",
                  "boundary_sf","boundary_fc","wall_depth","spacing"}
        if set(z.files) != schema:
            raise ValueError("The balance trainer requires the geometry-only mesh schema")
        cc, vol, depth = (z[k] for k in ("cc","volume","wall_depth"))
        D, G, L, (in_div, in_conv, in_lap) = geometry_ops(z, profile)
        face = face_tests(z) if args.face_points else None
    if face is not None and args.device!="cuda":
        raise ValueError("The direct surface quadrature uses the GPU optimizer")
    original_h = None
    flux = None
    if args.flux_tol:
        if args.device!="cuda":
            raise ValueError("Cross-section tests require the GPU optimizer")
        flux,inflow = cross_section_tests(cc,vol,D if face is None else face[1],in_div,profile.area,args.sections)
    if args.upwind_gain:
        if args.device != "cuda":
            raise ValueError("The paired physical and stabilized losses use the GPU optimizer")
        location = args.mesh.parent/"original"
        # Only original cell geometry enters the truncation scale. A nearest
        # original-cell volume gives a length at each coarse integration site.
        orig_centers = np.load(location/"cc.npy",mmap_mode="r")
        orig_vol = np.load(location/"vol.npy",mmap_mode="r")
        nearest = cKDTree(orig_centers).query(cc,k=1)[1]
        original_h = np.cbrt(orig_vol[nearest])
        write_json(args.output/"native_length.json",dict(centers_sha256=sha(location/"cc.npy"),
                   volumes_sha256=sha(location/"vol.npy"),length_quantiles_m=np.quantile(original_h,[0,.25,.5,.75,1]).tolist()))
    ids = {}
    with np.load(geometry) as g:
        for name in ("inlet","outlet"):
            ids[name] = rng.choice(len(g[name+"_xyz"]), args.boundary, replace=False)
        inlet, outlet = [g[name+"_xyz"][ids[name]] for name in ("inlet","outlet")]
        shape = g["inlet_shape"][ids["inlet"]]
    B, anchor, initial, gate = spatial(model, cc)
    im, ia, ib, ig = spatial(model, inlet)
    om, oa, ob, og = spatial(model, outlet)
    im = sparse.diags(ig) @ im
    used=[B.indices,im.indices,om.indices]
    if face is not None:
        bf,fa,fb,fg=spatial(model,face[0])
        used.append(bf.indices)
    active = np.unique(np.concatenate(used))
    im, om, B = [m[:,active].tocsr() for m in (im,om,B)]
    a = (sparse.diags(gate) @ B).tocsr()
    if face is not None:
        bf=bf[:,active].tocsr()
        af=(sparse.diags(fg) @ bf).tocsr()
    if len(cc)>50000 or args.device=="cuda":
        j = [Composed(o,a) for o in D]
        jp = [Composed(o,B) for o in G]
        l = Composed(L,a)
    else:
        j = [(o @ a).tocsr() for o in D]
        jp = [(o @ B).tocsr() for o in G]
        l = (L @ a).tocsr()
    hist = []
    times = np.asarray(cfg["frames"])/100
    support = np.asarray(a.power(2).sum(0)).ravel()
    weight = np.sqrt(vol/vol.mean())
    near = np.clip(depth/.001,0,1)
    if args.jet_weight != 1:
        weight *= np.where((cc[:,2]>-.09)&(cc[:,2]<-.06),args.jet_weight,1)
    sm = (weight/(args.wall_momentum*(1-near)+args.bulk_momentum*near))[:,None,None]
    sd = (weight/(args.wall_div*(1-near)+args.bulk_div*near))[:,None,None]
    for seg,(lo,hi) in enumerate(zip(times,times[1:])):
        t = np.unique(np.r_[np.arange(round(lo*100),round(hi*100)+1)/100,
                            rng.uniform(lo,hi,args.times)])
        ids["time_"+str(seg)] = t
        tf = time_features(model,t,lo,hi,args.knot_derivative=="left")
        selected = slice(seg*args.harmonics,(seg+1)*args.harmonics)
        w,dw = tf[2][:,selected],tf[4][:,selected]
        u,p,ut = field(anchor,initial,gate,tf)
        q = model.temporal.signal(torch.as_tensor(t))[0].numpy()
        jac = np.stack([Objective.on_space(d,u) for d in D],2)
        jac[:,:,2,2] += in_div[:,None]*q
        lap = Objective.on_space(L,u)
        lap[:,:,2] += in_lap[:,None]*q
        gradp = np.stack([d @ p for d in G],2)
        # The inlet pressure force is encoded by G; explicit boundary
        # advective flux is independent of all unknown network weights.
        gradp[:,:,2] += in_conv[:,None]*q**2
        if face is not None:
            uf,pf,_ = field(fa,fb,fg,tf)
        bu = field(ia,ib,ig,tf)[0]
        bu[:,:,2] -= shape[:,None]*q
        bp = field(oa,ob,og,tf)[1][...,None]
        scale = np.ones((len(active),args.harmonics,4))*(.1/np.sqrt(support.clip(.12)))[:,None,None]
        scale[...,3] *= args.pressure_scale
        if args.jet_only:
            knot_z=model.coarse.origin.numpy()[2]+(active%model.coarse.shape[2])*model.coarse.spacing
            taper=np.minimum(np.clip((knot_z+.095)/.005,0,1),np.clip((-.055-knot_z)/.005,0,1))
            scale *= taper[:,None,None]
        # With imperfect spatial resolution, model defects may grow from the
        # left observation. The endpoint observation still constrains every
        # candidate exactly via the cardinal temporal basis.
        clock = np.exp(-args.causal*(t-lo)/(hi-lo))[None,:,None]
        for ep in range(args.outer):
            obj = Objective((a,j,l,jp),jac,lap,gradp,(u,ut),im,om,bu,bp,
                            (w,dw),(sm*clock,sd),(1/.1,1/.16),D,args.robust)
            if face is not None:
                _,fu,fp=face
                obj.face=(af,bf,fu,fp,uf)
                mass=sum(d @ uf[...,ax] for ax,d in enumerate(fu))+in_div[:,None]*q
                surface_conv=sum(Objective.on_space(d,uf[...,ax:ax+1]*uf) for ax,d in enumerate(fu))
                surface_conv[...,2]+=in_conv[:,None]*q**2
                pg=np.stack([m @ pf for m in fp],2)
                mom=ut+surface_conv+pg-NU*lap
                obj.sm=sm*clock
                obj.sd=sd
                if args.robust:
                    obj.sm=obj.sm/(1+(obj.sm*mom/args.robust)**2)**.25
                    obj.sd=obj.sd/(1+(obj.sd*mass[...,None]/args.robust)**2)**.25
                obj.res=obj.pack(mom*obj.sm,mass*obj.sd[...,0],bu*obj.ibc,bp*obj.obc)
            # Include physical NS directly. The additional residual tests the
            # leading isotropic numerical-viscosity approximation to upwinding
            # on the original mesh, evaluated from the current neural velocity.
            obj.center_rate = args.center_rate
            obj.stabilization_mix = args.stabilization_mix if original_h is not None else 0.
            momentum_size = len(cc)*len(t)*3
            raw = obj.res[:momentum_size].reshape(len(cc),len(t),3)/obj.sm
            def centered(r):
                return r-args.center_rate*r.mean(1,keepdims=True)
            obj.res[:momentum_size] = (centered(raw)*obj.sm*(1-obj.stabilization_mix)**.5).ravel()
            if original_h is not None:
                obj.extra_viscosity = args.upwind_gain*.5*original_h[:,None,None]*np.linalg.norm(u,axis=2,keepdims=True)
                secondary = centered(raw-obj.extra_viscosity*lap)*obj.sm*obj.stabilization_mix**.5
                obj.res = np.r_[obj.res,secondary.ravel()]
            if flux is not None:
                obj.flux=flux
                obj.flux_weight=np.sqrt(len(cc)/args.sections)/args.flux_tol
                velocity=u if face is None else uf
                netflow=sum(m @ velocity[...,ax] for ax,m in enumerate(flux))+inflow[:,None]*q
                obj.res=np.r_[obj.res,(netflow*obj.flux_weight).ravel()]
                print("section mean U mismatch rms m/s",float(np.mean(netflow**2)**.5),flush=True)
            if args.center_rate and args.device!="cuda":
                raise ValueError("Temporal residual centering uses the GPU optimizer")
            right = scale.ravel()
            if args.device=="cuda":
                from .neural10_balance_cuda import solve
                update,it,value = solve(obj,B,D,G,L,scale,args.ridge,args.iterations)
            else:
                op = LinearOperator((len(obj.res),len(right)),matvec=lambda v:obj.apply(right*v),
                                    rmatvec=lambda v:obj.adjoint(v)*right,dtype="float64")
                res = lsmr(op,-obj.res,damp=args.ridge,maxiter=args.iterations,atol=2e-5,btol=2e-5)
                update,it,value = (res[0]*right).reshape(scale.shape),int(res[2]),float(res[3])
            step = args.step*update
            with torch.no_grad():
                model.bubbles[torch.as_tensor(active.astype("i8")),selected] += tensor(step)
            def add(mat,c,clock=w):
                y = (mat @ c.reshape(len(active),-1)).reshape(mat.shape[0],args.harmonics,-1)
                return np.einsum("nmc,tm->ntc",y,clock)
            u += add(a,step[...,:3])
            ut += add(a,step[...,:3],dw)
            jac += np.stack([add(m,step[...,:3]) for m in j],2)
            lap += add(l,step[...,:3])
            gradp += np.concatenate([add(m,step[...,3:]) for m in jp],2)
            bu += add(im,step[...,:3])
            bp += add(om,step[...,3:])
            if face is not None:
                uf+=add(af,step[...,:3])
                pf+=add(bf,step[...,3:])[...,0]
            row = dict(segment=seg,epoch=ep+1,krylov_iterations=it,residual_before=float(np.linalg.norm(obj.res)),
                       linearized_after=value,delta_weights=float(np.linalg.norm(step)),elapsed_s=perf_counter()-start)
            hist.append(row)
            print(row,flush=True)
    model.save(args.output/"model.pt")
    np.savez_compressed(args.output/"collocation.npz",**ids)
    write_json(args.output/"history.json",hist)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint","mesh","output"):
        ap.add_argument(key,type=Path)
    ap.add_argument("--pressure",choices=["lagged","lagged_diameter","linear","q2"])
    ap.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    ap.add_argument("--spacing",type=float)
    ap.add_argument("--wave-mode",action="store_true")
    ap.add_argument("--knot-derivative",choices=["left","centered"],default="left")
    ap.add_argument("--sections",type=int,default=44)
    ap.add_argument("--flux-tol",type=float,default=0.,help="Section flow residual scale in m/s using the inlet area")
    ap.add_argument("--face-points",action="store_true",help="Evaluate the neural velocity and pressure at actual face quadrature points")
    ap.add_argument("--refine",action="store_true",help="Initialize a twofold finer departure grid by exact cubic-spline subdivision")
    ap.add_argument("--jet-only",action="store_true",help="Confine weight updates to the expansion between -95 and -55 mm")
    for key,v in dict(seed=201134,harmonics=3,boundary=768,times=6,iterations=32,outer=1).items():
        ap.add_argument("--"+key,type=int,default=v)
    for key,v in dict(ridge=2.,step=1.,pressure_scale=.1,robust=1.,causal=0.,center_rate=0.,upwind_gain=0.,
                      stabilization_mix=.75,wall_momentum=60.,bulk_momentum=12.,
                      wall_div=100.,bulk_div=36.,jet_weight=1.).items():
        ap.add_argument("--"+key.replace("_","-"),type=float,default=v)
    with threadpool_limits(limits=2): train(ap.parse_args())
