"""Initialize Hermite modes from time integrals of the network's momentum residual."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from ..neural10_data import read_json, sha, verify, write_json
from ..neural10_model import load_model
from ..neural10_slabs import encode
from .solenoidal import solve
from .train import SLOPE_GEOM, GEOMETRY_HASHES, guard_reads


def temporal_weights(net, segment):
    # Gauss integration per 10 ms interval resolves the independently supplied
    # changes in inlet slope. All quadrature abscissas lie inside each interval.
    knots=np.linspace(4.10+segment*.05,4.15+segment*.05,6)
    q,w=np.polynomial.legendre.leggauss(3)
    t=((knots[:-1,None]+knots[1:,None])/2+np.diff(knots)[:,None]*q/2).ravel()
    weights=(np.diff(knots)[:,None]*w/2).ravel()
    x=torch.tensor(t,device=net.bubbles.device)
    vu,wp=net.temporal(x)
    h=net.bubble_weights(x)
    step=1e-6
    dh=((net.bubble_weights(x+step)-net.bubble_weights(x-step))/(2*step))[:,2*segment:2*segment+2]
    du=(net.temporal(x+step)[0]-net.temporal(x-step)[0])/(2*step)
    u=torch.cat((vu,h),dim=1).detach().cpu().numpy()
    p=torch.cat((wp,h),dim=1).detach().cpu().numpy()
    rate=du.detach().cpu().numpy()
    dh=dh.detach().cpu().numpy()
    adj=dh.T*weights
    inv=np.linalg.solve(adj@dh,adj)
    products=np.einsum("jt,ti,tk->jik",inv,u,u)
    return tuple(v.astype("f4") for v in (inv@u,inv@p,inv@rate,products)),t.tolist()


def fit(a):
    tic=perf_counter()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    src=a.source.resolve()
    freeze=src.with_name("freeze.json")
    reads=guard_reads([src,freeze,SLOPE_GEOM],out)
    parent=read_json(freeze)
    verify(src,parent["model_sha256"])
    verify(SLOPE_GEOM,GEOMETRY_HASHES[SLOPE_GEOM])
    torch.set_num_threads(2)
    net=load_model(src,a.device)
    if parent["noisy_manifest_sha256"]!=net.config["noisy_manifest_sha256"] or net.config["harmonics"]!=2:
        raise ValueError("Expected four noisy-only Hermite modes")
    quadrature=[temporal_weights(net,j) for j in range(2)]
    write_json(out/"config.json",dict(source=str(src),source_sha256=parent["model_sha256"],
        noisy_manifest_sha256=parent["noisy_manifest_sha256"],geometry_sha256=GEOMETRY_HASHES[SLOPE_GEOM],
        quadrature_times_s=[t for _,t in quadrature],code_sha256=sha(Path(__file__)),
        divergence_mm=a.divergence_mm,smoothness_mm=a.smoothness_mm,gain=a.gain,steps=a.steps,
        ridge=.001,regularization="fit the four signed time moments of the full momentum equation with spatial divergence and first-gradient penalties"))
    with np.load(SLOPE_GEOM,allow_pickle=False) as f:
        xyz,h=f["xyz"],f["h"]
    modes=net.bubbles.detach().cpu().numpy().reshape(net.coarse.size,-1)
    def spatial(x):
        _,mat,anchors=encode(net,x,a.device)
        hermite=(mat@modes).reshape(len(x),4,4)
        return mat,np.concatenate((anchors,hermite),axis=1)
    mass,b=spatial(xyz)
    lap=np.zeros_like(b[:,:,:3])
    grad=[]
    slopes_grad=[]
    for axis in range(3):
        shift=np.zeros_like(xyz)
        shift[:,axis]=h
        bp,fp=spatial(xyz+shift)
        bm,fm=spatial(xyz-shift)
        grad.append((fp-fm)/(2*h[:,None,None]))
        lap+=((fp[:,:,:3]-b[:,:,:3])+(fm[:,:,:3]-b[:,:,:3]))/h[:,None,None]**2
        slopes_grad.append(sparse.diags(.5/h)@(bp-bm))
    old=net.bubbles.detach().cpu().numpy()
    pieces=[]
    for (wu,wp,dwu,pair),_ in quadrature:
        y=3.365e-6*np.einsum("km,nmc->nkc",wu,lap) - np.einsum("km,nmc->nkc",dwu,b[:,:3,:3])
        for j in range(3):
            y[:,:,j]-=np.einsum("km,nm->nk",wp,grad[j][:,:,3])
            for k in range(2):
                # At each time U_j and grad_j(U) belong to the same predicted
                # field. Keep all cross terms in their quadratic product.
                weights=b[:,:,j]@pair[k]
                y[:,k,:]-=np.einsum("nm,nmc->nc",weights,grad[j][:,:,:3])
        pieces.append(y)
    true=np.concatenate(pieces,axis=1)
    ids=np.unique(np.concatenate([m.indices for m in [mass,*slopes_grad]]))
    mat=mass[:,ids].tocsr()
    gradients=[m[:,ids].tocsr() for m in slopes_grad]
    # Fit the time-integrated physical targets in the same global cubic basis.
    # Weights at the central stencil are the no-slip factor times basis values.
    prior=old[ids,:,:3].copy()
    c,before,after=solve(mat,gradients,prior,a.divergence_mm/1000,a.smoothness_mm/1000,
                         .001,a.steps,observations=true)
    fit=(1-a.gain)*prior+a.gain*c
    if not np.isfinite(fit).all():
        raise ValueError("Nonfinite time-integrated modes")
    with torch.no_grad():
        net.bubbles[torch.as_tensor(ids.astype("i8"),device=a.device),:,:3]=torch.tensor(fit,device=a.device)
    net.save(out/"model.pt")
    write_json(out/"freeze.json",dict(stage="momentum_integral_slopes",source_sha256=parent["model_sha256"],
        config_sha256=sha(out/"config.json"),model_sha256=sha(out/"model.pt"),noisy_manifest_sha256=parent["noisy_manifest_sha256"],
        before_div_rms=before,after_div_rms=after,elapsed_s=perf_counter()-tic,numerical_files_read=sorted(reads)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=95)
    p.add_argument("--divergence-mm",type=float,default=8.)
    p.add_argument("--smoothness-mm",type=float,default=.8)
    p.add_argument("--gain",type=float,default=.75)
    p.add_argument("--device",default="cuda")
    with threadpool_limits(1):
        fit(p.parse_args())
