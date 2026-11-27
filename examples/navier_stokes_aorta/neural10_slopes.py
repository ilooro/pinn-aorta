"""Fit temporal Hermite neurons to the momentum equation on the known snapshots."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from .neural10_data import SOURCE, sha, write_json
from .neural10_model import load_model, CubicGrid
from .neural10_time import TemporalBasis
from .neural10_slabs import encode
from .neural10_stencil import validate_stencils


def fit(a):
    tic=perf_counter()
    a.out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(a.seed)
    net=load_model(a.start,a.device)
    torch.set_num_threads(2)
    cfg=net.config
    cfg["pressure"]="lagged_diameter"
    net.temporal=TemporalBasis(cfg["frames"],net.table,cfg["velocity"],cfg["pressure"]).to(a.device)
    cfg["harmonics"]=2
    origin=(np.array(cfg["origin"])-2*a.spacing).tolist()
    shape=(np.ceil((np.array(cfg["origin"])+np.array(cfg["shape"])*cfg["spacing"]-origin)/a.spacing).astype(int)+4).tolist()
    cfg.update(coarse_origin=origin,coarse_spacing=a.spacing,coarse_shape=shape)
    net.coarse=CubicGrid(origin,shape,a.spacing).to(a.device)
    net.bubbles=torch.nn.Parameter(torch.zeros(net.coarse.size,(len(cfg["frames"])-1)*2,4,device=a.device))
    options={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}
    write_json(a.out/"config.json",dict(options=options,source_sha256=sha(Path(__file__)),start_sha256=sha(a.start),
                                     hypothesis="Constrain the one-sided endpoint time derivatives of the complete neural velocity to Navier-Stokes"))
    stencil_path = getattr(a, "stencil", None)
    if stencil_path is None:
        with np.load(SOURCE/"dense/spatial_ids.npz") as g, np.load(SOURCE/"data/geometry.npz") as geo:
            idx=rng.choice(len(g["point_id"]),a.sites,replace=False)
            x=np.vstack((g["xyz"][idx],geo["bulk_xyz"]))
            inlet=geo["inlet_xyz"]
    else:
        expected_sha = "a1097b7f928a1e25404b4485cb6285ae71bc929e617ed1060f1e074afa552f3f"
        if sha(stencil_path) != expected_sha:
            raise ValueError("Expected the registered field-free slope stencils")
        with np.load(stencil_path, allow_pickle=False) as sites:
            x, h = sites["xyz"], sites["h"]
        stencils = dict(geometry_sha256=expected_sha, geometry_source=str(stencil_path.resolve()),
                        accepted_sites=len(x), arrays_read=["xyz", "h"])
    with torch.inference_mode():
        d=torch.cat([net.depth(torch.as_tensor(z,device=a.device)) for z in np.array_split(x,len(x)//1024+1)]).cpu().numpy()
    if stencil_path is None:
        h=np.clip(.4*np.minimum(d,np.minimum(abs(x[:,2]-inlet[:,2].mean()),np.maximum(2e-6,x[:,2]+.1323))),2e-7,a.h)
        valid,h,stencils=validate_stencils(x,h)
        x,h,d=x[valid],h[valid],d[valid]
    write_json(a.out/"stencil_audit.json",stencils)
    _,B,f=encode(net,x,a.device)
    accel=np.zeros_like(f[:,:,:3])
    div=np.zeros_like(f[:,:,0])
    for axis in range(3):
        shift=np.zeros_like(x)
        shift[:,axis]=h
        _,_,p=encode(net,x+shift,a.device)
        _,_,m=encode(net,x-shift,a.device)
        grad=(p-m)/(2*h[:,None,None])
        accel-=f[:,:,axis,None]*grad[:,:,:3]
        accel[:,:,axis]-=grad[:,:,3]
        accel+=3.365e-6*((p[:,:,:3]-f[:,:,:3])+(m[:,:,:3]-f[:,:,:3]))/h[:,None,None]**2
        div+=grad[:,:,axis]
    at=net.temporal.anchors
    with torch.inference_mode():
        # Pressure at the table knots is associated with the left inlet slope.
        w=net.temporal(at)[0]
        lower=torch.maximum(at-1.e-5,at[0])
        upper=torch.where(at==at[0],at+1.e-5,at)
        dw=((net.temporal(upper)[0]-net.temporal(lower)[0])/(upper-lower)[:,None]).cpu().numpy()
    raw=accel-np.einsum("nac,ta->ntc",f[:,:,:3],dw)
    amp=np.linalg.norm(raw,axis=2,keepdims=True)
    raw*=a.limit/np.maximum(a.limit,amp)
    if getattr(a, "accel_radius_mm", 0):
        from .noisy_anchors.smooth import local_acceleration
        raw, smoothing = local_acceleration(x, d, raw, a.accel_radius_mm/1000,
                                            getattr(a, "accel_depth_mm", .8)/1000)
        smoothing["code_sha256"] = sha(Path(__file__).parent/"noisy_anchors/smooth.py")
        write_json(a.out/"acceleration_smoothing.json", smoothing)
    weights=(np.clip(d/.00035,.015,1.)**.45).astype("f4")
    used=np.unique(B.indices)
    B=(sparse.diags(weights)@B[:,used]).tocsr()
    bt=B.T.tocsr()
    diag=np.asarray(B.power(2).sum(0)).ravel()
    ridge=.002+a.ridge*np.maximum(diag,.1)
    dt=np.diff(np.asarray(cfg["frames"])/100)
    targets=np.stack([dt[None,:,None]*(raw[:,:-1]-raw[:,1:])/8,
                      -dt[None,:,None]*(raw[:,:-1]+raw[:,1:])/8],2)
    rhs=bt@(targets.reshape(len(x),-1)*weights[:,None]).astype("f4")
    c=np.zeros_like(rhs)
    r=rhs.copy()
    scale=1/(diag+ridge)[:,None]
    p=scale*r
    dot=(r*p).sum(0,dtype="f8")
    for _ in range(a.iterations):
        op=bt@(B@p)+ridge[:,None]*p
        rate=dot/np.maximum((p*op).sum(0,dtype="f8"),1e-30)
        c+=p*rate
        r-=op*rate
        z=scale*r
        nxt=(r*z).sum(0,dtype="f8")
        p=z+p*nxt/np.maximum(dot,1e-30)
        dot=nxt
    net.bubbles.data[torch.as_tensor(used.astype("i8"),device=a.device),:,:3]=torch.tensor(
        (c*a.gain).reshape(len(used),-1,3),device=a.device)
    net.save(a.out/"model.pt")
    np.savez_compressed(a.out/"collocation.npz",xyz=x,h=h,known_times=at.cpu().numpy())
    write_json(a.out/"history.json",dict(sites=len(x),elapsed_s=perf_counter()-tic,divergence_rms=np.sqrt((div**2).mean(0)).tolist(),
                                      acceleration_rms=np.sqrt((accel**2).mean((0,2))).tolist()))
    if "noisy_manifest_sha256" in cfg:
        write_json(a.out/"freeze.json", dict(model_sha256=sha(a.out/"model.pt"), config_sha256=sha(a.out/"config.json"),
            noisy_manifest_sha256=cfg["noisy_manifest_sha256"], source_sha256=sha(a.start),
            elapsed_s=perf_counter()-tic))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("start",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--stencil",type=Path,default=argparse.SUPPRESS,
                   help="Reuse the registered geometry-only native spatial stencil archive")
    p.add_argument("--accel-radius-mm",type=float,default=argparse.SUPPRESS,
                   help="Smooth clipped corrections to endpoint accelerations before the slope fit")
    p.add_argument("--accel-depth-mm",type=float,default=argparse.SUPPRESS,
                   help="Wall-depth bandwidth for local acceleration smoothing, in mm")
    for k,v in dict(h=.0006,spacing=.0016,limit=40.,gain=.72,ridge=.12).items():
        p.add_argument("--"+k,type=float,default=v)
    for k,v in dict(seed=201145,sites=24000,iterations=35).items():
        p.add_argument("--"+k,type=int,default=v)
    with threadpool_limits(2):
        fit(p.parse_args())
