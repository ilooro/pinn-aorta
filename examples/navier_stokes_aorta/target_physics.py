"""Evaluate a frozen candidate on new independent spacetime residual and boundary samples in SI."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from .efficient_evaluate import digest
from .efficient_reduced import Wall
from .inlet_profile import ContinuousInletProfile
from .target_anchor import OLD
from .target_evaluate import path_for
from .target_pressure import INLET

SEED=620701
DT=.00016
NU=.0035/1040.


def time_draw(n,rng):
    forbidden=np.arange(410,421,dtype="f4")/100
    t=np.zeros(n,"f4")
    bad=np.ones(n,bool)
    while np.any(bad):
        t[bad]=rng.uniform(4.1002,4.1998,bad.sum())
        arms=t[:,None]+np.asarray([-DT,0,DT],"f4")
        bad=(abs(arms[:,:,None]-forbidden)<1e-6).any((1,2))
    return t


def rms(v):
    if v.ndim==1: return float(np.sqrt(np.mean(v*v)))
    return float(np.sqrt(np.mean(np.sum(v*v,axis=1))))


def audit(args):
    args.output.mkdir(parents=True,exist_ok=False)
    spec=json.loads(args.freeze.read_text(encoding="utf-8-sig"))
    path=path_for(spec["checkpoint"])
    for entry in [spec["config"],*spec["dependencies"]]: path_for(entry)
    module,fn=spec["loader"].split(":")
    model=getattr(importlib.import_module(module),fn)(path,args.device)
    @torch.inference_mode()
    def predict(x,t):
        v=np.column_stack((x,t)).astype("f4")
        return model(torch.as_tensor(v,device=args.device)).detach().cpu().numpy().astype(float)
    rng=np.random.default_rng(SEED)
    coords={}
    report=dict(seed=SEED,freeze_sha256=digest(args.freeze),nu_m2_s=NU,temporal_arm_s=DT)
    with np.load(OLD/"data/geometry.npz") as g:
        f=g["wall_faces"]
        wall=Wall(g["wall_vertices"],np.column_stack((np.full(len(f),3),f)).ravel())
        caps=cKDTree(np.vstack((g["inlet_xyz"],g["outlet_xyz"])))
        for tag,key in (("volume","bulk_xyz"),("layer","layer_xyz")):
            source=g[key]
            ix=rng.choice(len(source),args.n*3,replace=False)
            x=source[ix].astype(float)
            d=wall.depths(x)
            keep=(d>.000018)&(caps.query(x)[0]>.0015)
            x,d,ix=x[keep][:args.n],d[keep][:args.n],ix[keep][:args.n]
            if len(x)!=args.n: raise ValueError("Insufficient independent interior sites")
            # An isotropic offset bounded by the local depth gives new spatial
            # points in the lumen in addition to independently drawn times.
            v=rng.normal(size=x.shape); v/=np.linalg.norm(v,axis=1)[:,None]
            x+=v*(rng.uniform(.03,.15,len(x))*np.minimum(d,.0005))[:,None]
            t=time_draw(len(x),rng)
            h=np.minimum(.00030,.28*wall.depths(x))
            y=predict(x,t)
            plus,minus=[],[]
            for k in range(3):
                off=np.zeros_like(x);off[:,k]=h
                plus.append(predict(x+off,t));minus.append(predict(x-off,t))
            plus,minus=np.stack(plus,axis=1),np.stack(minus,axis=1)
            grad=(plus-minus)/(2*h[:,None,None])
            lap=(plus[:,:,:3]+minus[:,:,:3]-2*y[:,None,:3]).sum(1)/h[:,None]**2
            up=predict(x,t+DT)[:,:3];um=predict(x,t-DT)[:,:3]
            ut=(up-um)/((t+DT)-(t-DT))[:,None]
            adv=(grad[:,:,:3]*y[:,:3,None]).sum(1)
            momentum=ut+adv+grad[:,:,3]-NU*lap
            div=grad[:,:,:3].trace(axis1=1,axis2=2)
            report[tag]=dict(n=len(t),depth_range_um=(1e6*np.array([wall.depths(x).min(),wall.depths(x).max()])).tolist(),
                             momentum_rms_m_s2=rms(momentum),divergence_rms_s=rms(div),
                             acceleration_rms_m_s2=rms(ut),advection_rms_m_s2=rms(adv),
                             pressure_gradient_rms_m_s2=rms(grad[:,:,3]),diffusion_rms_m_s2=rms(NU*lap))
            coords.update({tag+"_xyz":x,tag+"_times":t,tag+"_h":h,tag+"_source_ids":ix})
        for key in ("wall","inlet","outlet"):
            a=g[key+"_xyz"];ids=rng.choice(len(a),args.n,replace=False);x=a[ids]
            t=time_draw(len(x),rng);y=predict(x,t)
            coords.update({key+"_xyz":x,key+"_times":t,key+"_source_ids":ids})
            if key=="wall": report["wall"]=dict(velocity_rms_m_s=rms(y[:,:3]),max_speed_m_s=float(np.linalg.norm(y[:,:3],axis=1).max()))
            if key=="outlet": report["outlet"]=dict(pressure_rms_m2_s2=rms(y[:,3]),max_abs_m2_s2=float(abs(y[:,3]).max()))
            if key=="inlet":
                u=ContinuousInletProfile(INLET).velocity_np(x[:,0],x[:,1],t)
                report["inlet"]=dict(velocity_rms_error_m_s=rms(y[:,:3]-u),relative_l2=rms(y[:,:3]-u)/rms(u))
    np.savez_compressed(args.output/"sites.npz",**coords)
    report["sites_sha256"]=digest(args.output/"sites.npz")
    (args.output/"metrics.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--n",type=int,default=384)
    with threadpool_limits(2): audit(p.parse_args())
