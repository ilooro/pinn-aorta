"""Carry endpoint observation defects along numerical velocity characteristics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from threadpoolctl import threadpool_limits

from .solver_lift import Lift
from .target_neural import OLD
from .three_frame_prepare import REPO,sha
from .interval_select import read_dev


class Characteristics:
    def __init__(self,mac):
        self.mac=mac
        self.h=float(mac.h)
        index=mac.id_table
        _,nn=distance_transform_edt(index<0,return_indices=True)
        self.padded=index[tuple(nn)]
        self.mask=index>=0
        self.offset=mac.interp_offset
        self.grid=[g[:,:,:3].transpose(1,0,2) for g in mac.grid]
        self.clock=[v.cpu().numpy() for v in mac.times]

    def interp(self,pos):
        floor=np.floor(pos).astype(int)
        frac=pos-floor
        ids=np.clip(floor[:,None]+self.offset,0,self.mac.shape-1).transpose(2,0,1)
        w=np.prod(np.where(self.offset[None],frac[:,None],1-frac[:,None]),axis=2)
        return self.padded[tuple(ids)],w

    @staticmethod
    def apply(v,lookup):
        idx,w=lookup
        return np.einsum("nk,nkc->nc",w,v[idx])

    def velocity(self,seg,pos,t):
        times=self.clock[seg];arr=self.grid[seg]
        i=np.clip(np.searchsorted(times,t)-1,0,len(times)-2)
        frac=(t-times[i])/(times[i+1]-times[i])
        lookup=self.interp(pos)
        f0=self.apply(arr[i],lookup);f1=self.apply(arr[i+1],lookup)
        return f0+(f1-f0)*frac

    def displaced(self,seg,pos,start,end,factor):
        steps=max(1,int(np.ceil(abs(end-start)/.002)))
        dt=(end-start)/steps
        new=pos.copy()
        active=np.ones(len(pos),bool)
        for i in range(steps):
            t=start+i*dt
            v=self.velocity(seg,new,t)*factor
            vm=self.velocity(seg,new+v*(.5*dt/self.h),t+.5*dt)*factor
            proposed=new+(dt/self.h)*vm
            near=np.clip(np.rint(proposed).astype(int),0,self.mac.shape-1)
            active&=self.mask[tuple(near.T)]
            new=np.where(active[:,None],proposed,new)
        return new

    def update(self,xyz,t,seg,factor):
        lo,hi=self.mac.frames[seg:seg+2]
        s=np.clip((t-lo)/(hi-lo),0,1)
        pos=(xyz-self.mac.origin)/self.h
        weights=self.interp(pos)
        correction=np.zeros((len(xyz),3),"f4")
        for end,b,j,k in ((lo,1-s,seg,0),(hi,s,seg+1,-1)):
            moved=self.displaced(seg,pos,t,end,factor)
            delta=self.mac.coarse_anchor[:,j,:3]-self.grid[seg][k]
            correction+=b*(self.apply(delta,self.interp(moved))-self.apply(delta,weights))
        return correction


def trial(macpath,out):
    mac=Lift(macpath)
    if tuple(np.rint(mac.frames*100).astype(int))!=(410,420):
        raise ValueError("Only the endpoint diagnostic is allowed at 4.15")
    corr=Characteristics(mac)
    results={}
    for kind in ("projected","native"):
        xyz,truth=read_dev(OLD/"data/midpoint",kind,415)
        x=torch.tensor(np.column_stack((xyz,np.full(len(xyz),4.15))),dtype=torch.float32)
        field=mac(x).numpy()[:,:3];depth=mac.anchor.wall.depths(xyz)
        # The transported defect lives on coarse cells. Fade it in from the
        # no-slip wall with the locally observed anchor-speed ratio.
        exact,_,_,_,coarse,_=mac.properties(xyz)
        mag=exact[:,:,:3].square().sum(2).mean(1).sqrt()
        c=coarse[:,:,:3].square().sum(2).mean(1).sqrt()
        ratio=(mag/c.clamp_min(.04)).clamp(0,1.8).numpy()
        scale=(1+np.maximum(1-depth/(1.3*corr.h),0)*(ratio-1))*np.tanh(depth/.00002)
        res={}
        def rel(p): return float(np.linalg.norm(p-truth[:,:3])/np.linalg.norm(truth[:,:3]))
        res["plain"]=rel(field)
        for f in (.25,.5,1.):
            delta=corr.update(xyz,4.15,0,f)*scale[:,None]
            for a in (.5,1.):
                res[f"advect_{f}_gain_{a}"]=rel(field+a*delta)
        results[kind]=res
    body=dict(mac=macpath.resolve().relative_to(REPO).as_posix(),sha256=sha(macpath),midpoint=results)
    with out.open("x") as f: json.dump(body,f,indent=2)
    print(results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mac",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode(),threadpool_limits(limits=2): trial(a.mac,a.output)
