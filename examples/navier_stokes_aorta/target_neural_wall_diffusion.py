"""Resolve the unsteady viscous layer along wall normals inside a native FVM field."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_banded
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from .target_anchor import Anchors,OLD
from .target_native_model import Trajectory
from .interval_training import NU
from .interval_select import read_dev


def closest(wall,xyz):
    surf=np.empty_like(xyz,dtype="f8")
    for i,x in enumerate(xyz):
        dest=[0.,0.,0.]
        wall.distance.EvaluateFunctionAndGetClosestPoint(x,dest)
        surf[i]=dest
    delta=xyz-surf
    depth=np.linalg.norm(delta,axis=1)
    return surf,delta/np.maximum(depth[:,None],1e-10),depth


def flow_schedule(run,x,d):
    w=run.weights(x,d)
    return np.stack([run.at(w,t)[:,:3] for t in run.times])


def pressure_force(run,face,norm):
    tree=cKDTree(run.xyz)
    dist,ix=tree.query(face+.00030*norm,k=64)
    scale=np.maximum(dist[:,-1],.0005)
    diff=(run.xyz[ix]-face[:,None])/scale[:,None,None]
    w=np.exp(-2*(dist/scale[:,None])**2)
    design=np.concatenate((np.ones_like(dist)[:,:,None],diff),2)
    at=(w[:,:,None]*design).transpose(0,2,1)
    gram=at@design
    diag=np.arange(4)
    gram[:,diag,diag]+=np.array([0,.02,.02,.02])
    coeff=np.linalg.solve(gram,at)[:,1:]/scale[:,None,None]
    return -np.stack([np.einsum("nck,nk->nc",coeff,v[ix,3]) for v in run.field])


def tangent(v,n):
    return v-(v*n).sum(axis=-1,keepdims=True)*n


def profiles(anchor,run,x,radius):
    wall,normal,depth=closest(anchor.wall,x)
    ny=24;y=np.linspace(0,radius,ny+1)
    loc=wall[:,None]+normal[:,None]*y[None,:,None]
    d=np.tile(y,len(x))
    obs=np.concatenate([anchor.predict(loc.reshape(-1,3)[i:i+1024],d[i:i+1024]) for i in range(0,len(d),1024)])
    obs=obs.reshape(len(x),len(y),len(anchor.frames),4)
    r=np.full(len(x),radius)
    outer=flow_schedule(run,loc[:,-1],r)
    width=.00020
    high=flow_schedule(run,loc[:,-1]+width*normal,r+width)
    low=flow_schedule(run,loc[:,-1]-width*normal,r-width)
    curvature=(high+low-2*outer)/width**2
    grad=pressure_force(run,wall,normal)
    return obs,depth,normal,outer,curvature,grad,y


def evolve(run,fields,mode):
    obs,d,n,outer,curv,press,y=fields
    start=run.times[0];end=run.times[-1];nsteps=250
    dt=(end-start)/nsteps;dy=y[1]-y[0];a=NU*dt/dy**2
    band=np.full((3,len(y)-2),-a)
    band[1]=1+2*a
    profile=obs[:,:,0,:3].astype("f8")
    profile[:,0]=0;profile[:,-1]=outer[0]
    ti=np.interp(np.arange(nsteps+1)*dt+start,run.times,np.arange(len(run.times)))
    results={}
    def tab(arr,k):
        j=int(np.floor(ti[k]).clip(0,len(run.times)-2));s=ti[k]-j
        return (1-s)*arr[j]+s*arr[j+1]
    for k in range(nsteps):
        u0=tab(outer,k);u1=tab(outer,k+1)
        outer_acc=(u1-u0)/dt
        outer_force=outer_acc-NU*.5*(tab(curv,k)+tab(curv,k+1))
        pforce=tangent(.5*(tab(press,k)+tab(press,k+1)),n)
        if mode=="pressure": force=pforce[:,None]
        elif mode=="outer": force=outer_acc[:,None]
        else:
            blend=(y[1:-1]/y[-1])[None,:,None]
            if mode=="quadratic": blend=blend**2
            if mode=="local":
                denom=np.linalg.norm(.5*(u1+u0),axis=-1)[:,None,None]
                blend=np.clip(np.linalg.norm(profile[:,1:-1],axis=-1,keepdims=True)/np.maximum(denom,.03),0,1.25)**2
            force=(1-blend)*pforce[:,None]+blend*outer_force[:,None]
        rhs=profile[:,1:-1]+dt*force
        rhs[:,-1]+=a*u1
        sol=solve_banded((1,1),band,rhs.transpose(1,0,2).reshape(len(y)-2,-1),check_finite=False)
        profile[:,1:-1]=sol.reshape(len(y)-2,len(d),3).transpose(1,0,2)
        profile[:,-1]=u1
        if k+1 in (nsteps//2,nsteps):
            di=np.clip(d/dy,0,len(y)-1-1e-10)
            j=di.astype(int);s=(di-j)[:,None];idx=np.arange(len(d))
            results[k+1]=(1-s)*profile[idx,j]+s*profile[idx,j+1]
    return results[nsteps//2],results[nsteps]


def test(runpath,out):
    if json.loads((runpath/"config.json").read_text())["first"]!=410:
        raise ValueError("Diagnostic starts at frame 410")
    out.mkdir(parents=True,exist_ok=False)
    run=Trajectory(runpath);anchor=Anchors([410,420]);all_scores={}
    for kind in ("native","projected"):
        x,truth=read_dev(OLD/"data/midpoint",kind,415)
        d=anchor.wall.depths(x);w=run.weights(x,d)
        raw=run.at(w,4.15)[:,:3]
        v0=run.at(w,4.10)[:,:3];v1=run.at(w,4.20)[:,:3]
        obs=anchor.predict(x,d)[:,:,:3]
        steady=(1-.5**4)*(obs[:,0]-v0)+.5**4*(obs[:,1]-v1)
        baseline=raw+steady
        def rel(v):return float(np.linalg.norm(v-truth[:,:3])/np.linalg.norm(truth[:,:3]))
        scored={"forecast":rel(raw),"fixed4":rel(baseline)}
        arrays={"xyz":x,"baseline":baseline}
        for rad in (.0008,.0013):
            near=np.flatnonzero(d<rad*.8)
            f=profiles(anchor,run,x[near],rad)
            fade=np.minimum(1.,(rad*.8-d[near])/(rad*.3))[:,None]
            for mode in ("pressure","outer","linear","quadratic","local"):
                pred,end=evolve(run,f,mode)
                for power in (1,2,4,8):
                    calc=baseline.copy()
                    wall=pred+(.5**power)*(obs[near,1]-end)
                    calc[near]+=fade*(wall-baseline[near])
                    key=f"r{int(rad*1e6)}_{mode}_p{power}"
                    scored[key]=rel(calc);arrays[key]=calc
            print(kind,rad,sorted(scored.items(),key=lambda a:a[1])[:6],flush=True)
        np.savez_compressed(out/(kind+".npz"),**arrays)
        all_scores[kind]=scored
        (out/"midpoint.json").write_text(json.dumps(all_scores,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    with threadpool_limits(limits=2):test(a.run,a.output)
