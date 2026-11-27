"""Endpoint-only diagnostic of a harmonic lift with Stokes wall memory."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import fftconvolve
from scipy.special import erf
from threadpoolctl import threadpool_limits
import torch

from .efficient_evaluate import REPO
from .interval_training import load_model
from .target_pressure import Pressure, SERIES


class StokesLift:
    def __init__(self,potential,frames):
        self.pressure=Pressure(potential,frames)
        spacing=float(potential["spacing"])
        # Nearest-fluid normal extension of the harmonic potential gives all
        # three velocity components on a common Cartesian derivative stencil.
        smooth=gaussian_filter(potential["phi"],sigma=.8)
        self.velocity=np.stack(np.gradient(-smooth,spacing))
        self.clock=np.arange(0.,4.211,.0005)
        q=np.interp(self.clock,*self.pressure.table.T)
        dq=np.diff(q,prepend=q[0])
        # An initially steady contribution cancels between the bracketing
        # anchors. Duhamel's formula integrates the known acceleration history.
        depths=np.r_[0.,np.geomspace(.3e-6,.04,160)]
        kernel_time=(np.arange(len(q))+.5)*.0005
        step=erf(depths[:,None]/np.sqrt(4*3.365e-6*kernel_time))
        response=fftconvolve(step,dq[None,:],axes=1)[:,:len(q)]
        keep=self.clock>=4.085
        self.wall_phase=response[:,keep].astype("f4")
        self.clock=self.clock[keep]
        self.depths=depths

    def spatial(self,xyz):
        coord=((xyz-self.pressure.origin)/self.pressure.spacing).T
        return np.column_stack([map_coordinates(g,coord,order=1,prefilter=False,mode="nearest") for g in self.velocity])

    def signal(self,d,t,kind):
        t=np.broadcast_to(t,d.shape)
        if kind=="core":
            return self.pressure.wave(t)[0]
        if kind=="stokes":
            ti=np.interp(t,self.clock,np.arange(len(self.clock)))
            di=np.interp(d,self.depths,np.arange(len(self.depths)))
            return map_coordinates(self.wall_phase,np.stack((di,ti)),order=1,prefilter=False,mode="nearest")
        raise ValueError(kind)

    def fraction(self,t,kind):
        a=self.pressure.frames
        j=np.maximum(0,np.minimum(np.searchsorted(a,t)-1,len(a)-2))
        if kind=="time":
            s=(t-a[j])/(a[j+1]-a[j])
        elif kind=="stroke":
            knots,q=self.pressure.table.T
            integral=np.r_[0.,np.cumsum(np.diff(knots)*.5*(q[:-1]+q[1:]))]
            def f(times):
                i=np.clip(np.searchsorted(knots,times)-1,0,len(q)-2)
                v=np.interp(times,knots,q)
                return integral[i]+.5*(v+q[i])*(times-knots[i])
            s=(f(t)-f(a[j]))/(f(a[j+1])-f(a[j]))
        elif kind=="flow":
            q,_=self.pressure.wave(t)
            s=(q-self.pressure.q_a[j])/(self.pressure.q_a[j+1]-self.pressure.q_a[j])
        return j,s

    def apply(self,xyz,d,u,t,kind,frac):
        j,s=self.fraction(t,frac)
        ulinear=(1-s)*u[:,j]+s*u[:,j+1]
        if kind=="none":
            return ulinear
        f=self.signal(d,t,kind)
        a=self.pressure.frames
        deltas=f-((1-s)*self.signal(d,a[j],kind)+s*self.signal(d,a[j+1],kind))
        return ulinear + self.spatial(xyz)*deltas[:,None]


def diagnostic(potential,output):
    model=load_model(SERIES/"runs/v2_dense_two_linear/model_000120.pt","cpu")
    if tuple(model.base["frames"])!=(410,420):
        raise ValueError("Proxy requires clean two-anchor reconstruction")
    with np.load(potential,allow_pickle=False) as z:
        lift=StokesLift(dict(z),(410,420))
    torch.set_num_threads(2)
    rows=[]
    for dataset in ("projected","native"):
        with np.load(SERIES/"data/midpoint"/f"dev_{dataset}_415.npz") as z:
            xyz,truth=z["xyz"],z["U"]
        d=model.wall.depths(xyz)
        points=torch.as_tensor(xyz,dtype=torch.float32)
        with torch.inference_mode():
            uv=np.stack([model(torch.column_stack((points,torch.full((len(xyz),),t))))[:,:3].numpy()
                         for t in model.anchors],axis=1)
        for k in ("none","core","stokes"):
            for f in ("time","stroke","flow"):
                pred=lift.apply(xyz,d,uv,4.15,k,f)
                err=pred-truth
                rows.append(dict(dataset=dataset,lift=k,phase=f,velocity_relative_pct=100*np.linalg.norm(err)/np.linalg.norm(truth),
                                 rmse=float(np.sqrt((err**2).sum(1).mean()))))
    output.write_text(json.dumps(rows,indent=2),encoding="utf-8")
    print(json.dumps(rows),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--potential",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    cmd=p.parse_args()
    with threadpool_limits(2):
        diagnostic(cmd.potential,cmd.output)
