"""Train additional temporal neurons on differentiated momentum at the permitted endpoints."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from .neural10_data import SOURCE, sha, write_json
from .neural10_model import load_model


def clock(net,t):
    wu,wp=net.temporal(t)
    b=net.bubble_weights(t)
    return torch.cat((wu,b),1),torch.cat((wp,b),1)


def features(net,points,dev,spatial_weights=False):
    vel,pres,indices,w=[],[],[],[]
    with torch.no_grad():
        for i in range(0,len(points),1024):
            x=torch.as_tensor(points[i:i+1024],device=dev,dtype=torch.float32)
            f=net.encode(x)
            anchor,b,gate=net.spatial(f)
            modes=torch.cat((anchor,b),1)
            vel.append((modes[:,:,:3]*gate[:,None,None]).cpu().numpy())
            pres.append(modes[:,:,3].cpu().numpy())
            if spatial_weights:
                w.append((gate[:,None]*f["cw"]).cpu().numpy())
                indices.append(f["ci"].cpu().numpy())
    B=None
    if spatial_weights:
        B=sparse.csr_matrix((np.concatenate(w).ravel(),np.concatenate(indices).ravel(),
            np.arange(0,len(points)*64+1,64,dtype="i4")),shape=(len(points),net.coarse.size))
    return np.concatenate(vel),np.concatenate(pres),B


def train(opt):
    tic=perf_counter()
    rng=np.random.default_rng(opt.seed)
    torch.set_num_threads(2)
    net=load_model(opt.start,opt.device)
    if net.config.get("harmonics")!=2:
        raise ValueError("Expected two endpoint Hermite modes per segment")
    opt.out.mkdir(parents=True,exist_ok=False)
    write_json(opt.out/"config.json",dict(options={k:str(v) if isinstance(v,Path) else v for k,v in vars(opt).items()},
             start_sha256=sha(opt.start),source_sha256=sha(Path(__file__)),hypothesis="Endpoint curvature from the time derivative of Navier-Stokes; preserve endpoint values and slopes"))
    anchors=net.temporal.anchors
    ts=torch.stack((anchors[:-1]+.00035,anchors[1:]-.00035),1).flatten()
    weights,pw=clock(net,ts)
    htime=.00013
    up,pp=clock(net,ts+htime)
    um,pm=clock(net,ts-htime)
    deriv=(up-um)/(2*htime)
    dp=(pp-pm)/(2*htime)
    second=(up-2*weights+um)/htime**2
    # The table primitive has one-millisecond linear segments. Restore the
    # smooth second derivative of the prescribed within-knot squared speed.
    if len(anchors)==3 and net.config["velocity"]=="flow":
        q,dq=net.temporal.signal(ts)
        second[:,:3]=(40*q*dq)[:,None]*net.temporal.uinv[2]
    W,A,P,AA=[y.detach().cpu().numpy().astype("f4") for y in (weights,deriv,dp,second)]
    with np.load(SOURCE/"dense/spatial_ids.npz") as dense,np.load(SOURCE/"data/geometry.npz") as g:
        x=np.vstack((g["bulk_xyz"],dense["xyz"][rng.choice(len(dense["xyz"]),opt.sites,replace=False)]))
    vel,_,B=features(net,x,opt.device,True)
    u=np.einsum("nac,ta->ntc",vel,W)
    acc=np.einsum("nac,ta->ntc",vel,A)
    target=-np.einsum("nac,ta->ntc",vel,AA)
    with torch.no_grad():
        d=torch.cat([net.depth(torch.as_tensor(xx,device=opt.device)) for xx in np.array_split(x,len(x)//1024+1)]).cpu().numpy()
    h=np.clip(.38*np.minimum(d,np.minimum(abs(x[:,2]+.0005),np.maximum(2e-6,x[:,2]+.1323))),2e-7,opt.h)
    for j in range(3):
        off=np.zeros_like(x)
        off[:,j]=h
        vp,pp,_=features(net,x+off,opt.device)
        vm,pm,_=features(net,x-off,opt.device)
        grad=(vp-vm)/(2*h[:,None,None])
        uj=np.einsum("nac,ta->ntc",grad,W)
        aj=np.einsum("nac,ta->ntc",grad,A)
        target-=u[:,:,j,None]*aj+acc[:,:,j,None]*uj
        target[:,:,j]-=((pp-pm)/(2*h[:,None]))@P.T
        target+=3.365e-6*np.einsum("nac,ta->ntc",((vp-vel)+(vm-vel))/h[:,None,None]**2,A)
    norm=np.linalg.norm(target,axis=2)
    target*=np.minimum(1,opt.limit/np.maximum(norm,1e-8))[:,:,None]
    target=target.reshape(len(x),len(anchors)-1,2,3)
    # Represent s²(1-s)³/2 and s³(1-s)²/2 in the network's Legendre bubble basis.
    sf=np.linspace(.1,.9,6)
    features_t=4*sf[:,None]*(1-sf[:,None])*np.polynomial.legendre.legvander(2*sf-1,3)
    scale_t=np.linalg.lstsq(features_t,np.stack((.5*sf**2*(1-sf)**3,.5*sf**3*(1-sf)**2),1),rcond=None)[0]
    dt=np.diff(anchors.cpu().numpy())
    rhs_fields=np.einsum("nsac,ma,s->nsmc",target,scale_t,dt**2).reshape(len(x),-1)
    weight=np.clip(d/.0004,.01,1.)**.5
    used=np.unique(B.indices)
    B=(sparse.diags(weight)@B[:,used]).tocsr()
    bt=B.T.tocsr()
    diag=np.asarray(B.power(2).sum(0)).ravel()
    ridge=.004+opt.ridge*np.maximum(diag,.15)
    residual=bt@(weight[:,None]*rhs_fields).astype("f4")
    c=np.zeros_like(residual)
    precond=1/(diag+ridge)[:,None]
    p=precond*residual
    dot=(residual*p).sum(0,dtype="f8")
    for _ in range(32):
        op=bt@(B@p)+ridge[:,None]*p
        alpha=dot/np.maximum((p*op).sum(0,dtype="f8"),1e-30)
        c+=p*alpha
        residual-=op*alpha
        z=precond*residual
        nxt=(z*residual).sum(0,dtype="f8")
        p=z+p*nxt/np.maximum(dot,1e-30)
        dot=nxt
    net.extend_bubbles(4)
    with torch.no_grad():
        net.bubbles[torch.as_tensor(used.astype("i8"),device=opt.device),:,:3]+=torch.as_tensor(
            (opt.gain*c).reshape(len(used),-1,3),device=opt.device)
    net.save(opt.out/"model.pt")
    write_json(opt.out/"history.json",dict(sites=len(x),seed=opt.seed,seconds=perf_counter()-tic,
                                          raw_curvature_percentiles=np.quantile(norm,[.25,.5,.75,.9,.99],axis=0).tolist()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("start",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--seed",type=int,default=201145)
    p.add_argument("--sites",type=int,default=20000)
    for k,v in dict(h=.0006,limit=5000.,gain=.8,ridge=.12).items():
        p.add_argument("--"+k,type=float,default=v)
    with threadpool_limits(limits=2):
        train(p.parse_args())
