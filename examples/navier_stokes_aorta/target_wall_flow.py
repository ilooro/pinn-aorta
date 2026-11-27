"""Solve the tangential boundary-layer momentum balance in fine wall-normal columns."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from .target_anchor import Anchors, OLD
from .target_native_mesh import accumulate, index3
from .target_native_model import Trajectory, REPO
from .target_pressure import load_pressure

ROOT=REPO/"artifacts/target10"
NU=3.365e-6
DEPTH=np.array([0,.025,.050,.075,.105,.14,.18,.23,.29,.37,.46,.56,.68,.82,.98,1.16,1.35,1.55])*1e-3


def surface(spacing):
    base=ROOT/"native/original"
    patch=np.load(base/"patch.npy",mmap_mode="r")
    fc=np.load(base/"fc.npy",mmap_mode="r")[-len(patch):][patch==1]
    sf=np.load(base/"sf.npy",mmap_mode="r")[-len(patch):][patch==1]
    area=np.linalg.norm(sf,axis=1)
    _,group=np.unique(index3(fc,spacing),return_inverse=True)
    n=group.max()+1
    middle=accumulate(group,fc*area[:,None],n)/accumulate(group,area,n)[:,None]
    # Project each aggregate back to the actual wall.
    x=fc[cKDTree(fc).query(middle)[1]].astype(float)
    norm=accumulate(group,sf,n)
    norm/=np.linalg.norm(norm,axis=1)[:,None]
    return x,norm


def derivatives(x,normal):
    # Local first-order tangent derivatives. Nearby points across a bend
    # carry little weight when their normals are inconsistent.
    tree=cKDTree(x)
    dist,ids=tree.query(x,k=20)
    off=x[ids]-x[:,None]
    off-=normal[:,None]*np.sum(off*normal[:,None],axis=2,keepdims=True)
    h=np.maximum(dist[:,-1:],1e-6)
    design=np.concatenate((np.ones_like(dist)[:,:,None],off/h[:,:,None]),axis=2)
    align=np.maximum(np.einsum("nik,nk->ni",normal[ids],normal),0)**6
    weights=align*np.exp(-3*(dist/h)**2)
    at=(weights[:,:,None]*design).transpose(0,2,1)
    lhs=at@design
    j=np.arange(4);lhs[:,j,j]+=np.array([1e-6,.015,.015,.015])
    coeff=np.linalg.solve(lhs,at)[:,1:]/h[:,:,None]
    rows=np.broadcast_to(np.arange(len(x))[:,None],ids.shape)
    return [coo_matrix((c.ravel(),(rows.ravel(),ids.ravel())),shape=(len(x),len(x))).tocsr()
            for c in coeff.transpose(1,0,2)]


def normal_solve(dt):
    dx=np.diff(DEPTH)
    left=2*NU*dt/((dx[:-1]+dx[1:])*dx[:-1])
    right=2*NU*dt/((dx[:-1]+dx[1:])*dx[1:])
    n=len(DEPTH)
    mat=np.eye(n)
    ix=np.arange(1,n-1)
    mat[ix,ix]+=left+right
    mat[ix,ix-1]=-left
    mat[ix,ix+1]=-right
    return np.linalg.inv(mat)


def evaluate_prior(model, weight, time, length):
    shape=(length,len(DEPTH),3)
    out=[]
    for w in weight:
        out.append(model.at(w,time)[:,:3])
    return np.concatenate(out).reshape(shape)


def integrate(args):
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    clock=perf_counter()
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    frames=[410,420] if args.two else [410,415,420]
    if args.first not in frames or args.end not in frames or args.end<=args.first:
        raise ValueError("Invalid segment")
    t0,t1=args.first/100,args.end/100
    dt=(t1-t0)/args.steps
    if args.steps%2==0 or args.steps%5==0: raise ValueError("The solve needs off-lattice time nodes")
    x,norm=surface(args.spacing)
    n=len(x)
    points=(x[:,None]-DEPTH[None,:,None]*norm[:,None]).reshape(-1,3)
    d=np.broadcast_to(DEPTH,(n,len(DEPTH))).ravel()
    grad=derivatives(x,norm)
    anchor=Anchors([args.first])
    start=anchor.predict(points,d)[:,0,:3].reshape(n,len(DEPTH),3)
    del anchor
    pres=load_pressure(ROOT/("pressure/pressure_two.npz" if args.two else "pressure/pressure_three.npz"))
    # Wall pressure varies little across the thickness. Tangential slopes
    # from wall values avoid normal errors at the staircase image boundary.
    phi=pres.approx.spatial(x)
    p_anchors=pres.anchors(x); cap=pres.cap_factor(x)
    raw=Trajectory(args.run)
    weights=[raw.weights(points[i:i+2048],d[i:i+2048]) for i in range(0,len(d),2048)]
    def tangent(u):
        return u-norm[:,None,:]*(u*norm[:,None,:]).sum(2,keepdims=True)
    def advect(u):
        v=tangent(u)
        adv=np.zeros_like(u)
        for k,g in enumerate(grad):
            dv=(g@u.reshape(n,-1)).reshape(u.shape)
            adv+=v[:,:,k:k+1]*dv
        un=(u*norm[:,None,:]).sum(2,keepdims=True)
        return adv-un*np.gradient(u,DEPTH,axis=1,edge_order=1)
    inverse=normal_solve(dt)
    outer=evaluate_prior(raw,weights,t0,n)
    u=tangent(start)
    times=[t0]; hist=[u.astype("f4")]
    print(f"Wall columns {n}, nodes {len(d)}, init {perf_counter()-clock:.1f}s",flush=True)
    for i in range(1,args.steps+1):
        t=t0+i*dt
        new=evaluate_prior(raw,weights,t,n)
        avg=.5*(new+outer)
        advection=advect(avg)
        p=cap*pres.approx.predict(phi,p_anchors,t-.5*dt,pres.mode)
        pressure_force=-np.column_stack([g@p for g in grad])
        outer_force=(new[:,-1]-outer[:,-1])/dt+advection[:,-1]
        force=(1-args.pressure)*outer_force+args.pressure*pressure_force
        rhs=u+dt*tangent(force[:,None,:]-advection)
        rhs[:,0]=0; rhs[:,-1]=tangent(new)[:,-1]
        u=(inverse@rhs).astype("f4")
        if i%args.stride==0 or i==args.steps:
            times.append(t);hist.append(u)
        outer=new
        if i%15==0: print(f"Wall step {i}/{args.steps}, elapsed {perf_counter()-clock:.1f}s",flush=True)
    np.save(out/"times.npy",times)
    np.save(out/"fields.npy",np.stack(hist))
    np.savez_compressed(out/"sites.npz",xyz=x,norm=norm,depth=DEPTH)
    (out/"summary.json").write_text(json.dumps(dict(seconds=perf_counter()-clock,columns=n),indent=2))


class WallTrajectory:
    def __init__(self,directory):
        d=Path(directory)
        self.t=np.load(d/"times.npy")
        self.v=np.load(d/"fields.npy",mmap_mode="r")
        with np.load(d/"sites.npz") as s:
            self.x=s["xyz"];self.n=s["norm"];self.d=s["depth"]
        self.tree=cKDTree(self.x)

    def weights(self,x,d):
        _,nearest=self.tree.query(x)
        foot=x+d[:,None]*self.n[nearest]
        dist,idx=self.tree.query(foot,k=8)
        w=np.exp(-3*(dist/np.maximum(dist[:,-1:],1e-7))**2)/(.05+(dist/.0008)**2)
        w/=w.sum(1,keepdims=True)
        k=(np.searchsorted(self.d,d)-1).clip(0,len(self.d)-2)
        a=((d-self.d[k])/(self.d[k+1]-self.d[k])).clip(0,1)
        return idx,w,k,a

    def at(self,weights,t):
        ix,w,k,a=weights
        t=np.broadcast_to(t,len(k))
        j=(np.searchsorted(self.t,t)-1).clip(0,len(self.t)-2)
        b=((t-self.t[j])/(self.t[j+1]-self.t[j])).clip(0,1)
        def read(ii):
            lo=self.v[ii[:,None],ix,k[:,None]]
            hi=self.v[ii[:,None],ix,k[:,None]+1]
            return np.einsum("nk,nkc->nc",w,lo*(1-a[:,None,None])+hi*a[:,None,None])
        return read(j)*(1-b[:,None])+read(j+1)*b[:,None]


def diagnose(args):
    run=WallTrajectory(args.output)
    anchors=Anchors([410,420])
    with np.load(OLD/"data/midpoint/dev_native_415.npz") as rows:
        x,d,truth=rows["xyz"],rows["distance_m"],rows["U"]
    f=anchors.predict(x,d)[:,:,:3]
    w=run.weights(x,d)
    a,b,mid=[run.at(w,t) for t in (4.10,4.20,4.15)]
    stats={}
    for p in (0,1,2,3,4):
        pred=mid if not p else mid+(1-.5**p)*(f[:,0]-a)+(.5**p)*(f[:,1]-b)
        stats[p]=float(np.linalg.norm(truth-pred)/np.linalg.norm(truth))
    (args.output/"proxy.json").write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["solve","diagnose"])
    p.add_argument("--run",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--first",type=int,default=410)
    p.add_argument("--end",type=int,default=420)
    p.add_argument("--two",action="store_true")
    p.add_argument("--spacing",type=float,default=.0011)
    p.add_argument("--steps",type=int,default=53)
    p.add_argument("--stride",type=int,default=2)
    p.add_argument("--pressure",type=float,default=.65)
    args=p.parse_args()
    with threadpool_limits(limits=2):
        if args.action=="solve": integrate(args)
        else: diagnose(args)
