"""Lift coarse staggered-grid dynamics onto clean observed anchor fields.

The locally averaged endpoint defects are removed before interpolation onto the
native field. The pressure decomposition uses the potential response to the
independently prescribed inlet acceleration. Only permitted anchor model
outputs and forward numerical pressure/velocity states are used.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from .efficient_evaluate import REPO
from .interval_training import load_model as load_anchor
from .interval_select import read_dev


class Lift(nn.Module):
    def __init__(self,path,device="cpu"):
        super().__init__()
        self.spec=json.loads(Path(path).read_text(encoding="utf8"))
        self.anchor=load_anchor(REPO/self.spec["anchor"],device)
        z=np.load(REPO/self.spec["grid"])
        self.origin,self.h,self.shape,self.ijk=(z[k] for k in ("origin","h","shape","ijk"))
        self.frames=z["frames"]/100
        self.anchors=np.asarray(self.frames)
        self.device_=torch.device(device)
        if tuple(np.rint(self.frames*100).astype(int)) != tuple(self.anchor.base["frames"]):
            raise ValueError("Prior/anchor mismatch")
        self.id_table=np.full(self.shape,-1,np.int32)
        self.id_table[tuple(self.ijk.T)]=np.arange(len(self.ijk))
        self.tree=cKDTree(self.ijk)
        phi=z["phi"] if "phi" in z.files else np.zeros(len(self.ijk),"f4")
        self.times=[];self.grid=[]
        self.speed=self.anchor.table[:,1]; self.knots=self.anchor.table[:,0]
        for s in range(len(self.frames)-1):
            t,v=z[f"t{s}"],z[f"v{s}"]
            vv=v.copy()
            if "phi" in z.files:
                acc=self.dq(t)
                vv[:,:,3]-=acc[:,None]*phi
                vv[0,:,3]=vv[1,:,3]
            self.times.append(torch.as_tensor(t,dtype=torch.float64,device=device))
            self.grid.append(np.ascontiguousarray(vv.transpose(1,0,2)))
        self.rev_times=[];self.rev=[]
        if self.spec.get("reverse_grid"):
            with np.load(REPO/self.spec["reverse_grid"]) as reverse:
                if not np.array_equal(reverse["ijk"], self.ijk): raise ValueError("Reverse geometry mismatch")
                for k in range(len(self.frames)-1):
                    self.rev_times.append(torch.from_numpy(reverse[f"t{k}"]).double().to(device))
                    self.rev.append(np.ascontiguousarray(reverse[f"v{k}"][:,:,:3].transpose(1,0,2)))
        self.phi=phi
        self.cache=OrderedDict()
        self.interp_offset=np.array([[x,y,z0] for x in (0,1) for y in (0,1) for z0 in (0,1)])
        self.coarse_anchor=z["anchors"]
        z.close()

    def dq(self,t):
        t=np.asarray(t,float)
        t=np.where(abs(t-np.round(t,2))<3e-7,np.round(t,2),t)
        i=np.clip(np.searchsorted(self.knots,t,side="left")-1,0,len(self.knots)-2)
        return np.diff(self.speed)[i]/np.diff(self.knots)[i]

    def properties(self,xyz):
        prop=self.anchor.properties(xyz)
        n,k=len(xyz),len(self.frames)
        ts=torch.tensor(self.frames,device=self.device_,dtype=prop.dtype)
        # Fields zero the learned velocity increment at anchors.
        with torch.no_grad():
            exact=torch.stack([self.anchor.fields(prop,t.expand(n)) for t in ts],dim=1)
        fractional=(xyz-self.origin)/self.h
        origin=np.floor(fractional).astype(int)
        delta=fractional-origin
        coords=origin[:,None,:]+self.interp_offset
        coords=np.clip(coords,0,self.shape-1)
        idx=self.id_table[tuple(coords.transpose(2,0,1))]
        w=np.where(self.interp_offset,delta[:,None,:],1-delta[:,None,:]).prod(2)*(idx>=0)
        missing=w.sum(1)<1e-6
        if missing.any():
            ii=self.tree.query(fractional[missing])[1]
            idx[missing,0]=ii;w[missing,0]=1.
        w=(w/w.sum(1,keepdims=True)).astype("f4")
        idx=idx.clip(0)
        def interp(f):
            # Limit peak memory by accumulating only one corner at a time.
            v=f[idx[:,0]]*w[:,0].reshape((-1,)+(1,)*(f.ndim-1))
            for j in range(1,8):
                v+=f[idx[:,j]]*w[:,j].reshape((-1,)+(1,)*(f.ndim-1))
            return torch.as_tensor(v,device=self.device_)
        return exact,prop[:,3],interp(self.phi),[interp(g) for g in self.grid],interp(self.coarse_anchor),[interp(g) for g in self.rev]

    def forward(self,xyzt):
        xyz=np.ascontiguousarray(xyzt[:,:3].detach().cpu().numpy())
        key=(xyz.shape,hashlib.blake2b(xyz,digest_size=16).digest())
        if key not in self.cache:
            self.cache[key]=self.properties(xyz)
            if len(self.cache)>24:self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        exact,depth,phi,segs,coarse,rev=self.cache[key]
        t=xyzt[:,3].double()
        # Align float32 representations of INPUT waveform knots, including anchor times.
        nearest=torch.round(t*100)/100
        t=torch.where(abs(nearest-t)<3e-7,nearest,t)
        out=xyzt.new_empty((len(xyz),4))
        for s,(lo,hi) in enumerate(zip(self.frames,self.frames[1:])):
            use=(t<=hi) if s==0 else (t>lo)
            if s==0 and len(self.frames)==2:use=torch.ones_like(t,dtype=torch.bool)
            i=torch.nonzero(use).ravel()
            if len(i)==0:continue
            tv=t[i].contiguous()
            a=((tv-lo)/(hi-lo)).clamp(0,1).float()[:,None]
            nodes=self.times[s]; field=segs[s]
            ix=(torch.searchsorted(nodes,tv)-1).clamp(0,len(nodes)-2)
            b=((tv-nodes[ix])/(nodes[ix+1]-nodes[ix])).float().clamp(0,1)[:,None]
            pred=torch.lerp(field[i,ix],field[i,ix+1],b)
            anchor=torch.lerp(exact[i,s],exact[i,s+1],a)
            chord=torch.lerp(field[i,0],field[i,-1],a)
            corr=pred[:,:3]-chord[:,:3]
            if rev:
                tr=self.rev_times[s];rv=rev[s]
                j=(torch.searchsorted(tr,tv)-1).clamp(0,len(tr)-2)
                b=((tv-tr[j])/(tr[j+1]-tr[j])).float().clamp(0,1)[:,None]
                rp=torch.lerp(rv[i,j],rv[i,j+1],b)
                corr=(1-a)*(pred[:,:3]-field[i,0,:3])+a*(rp-rv[i,-1])
            # At the no-slip surface the subgrid temporal amplitude vanishes.
            # If the first fluid cell is off-wall, scale by local anchor speed.
            mag=exact[i,s:s+2,:3].square().sum(2).mean(1).sqrt()
            gridmag=coarse[i,s:s+2,:3].square().sum(2).mean(1).sqrt()
            gate=(mag/gridmag.clamp_min(.04)).clamp(0,1.8)
            shell=(1-depth[i]/(1.3*float(self.h))).clamp(0,1)
            scale=(1+shell*(gate-1))*torch.tanh(depth[i]/.00002)
            amp=self.spec.get("amplitude",1.)
            up=anchor[:,:3]+amp*scale[:,None]*corr
            # At subgrid resolution use the time variation of retained interior
            # pressure plus the instantaneous acceleration potential.
            dq=torch.as_tensor(self.dq(tv.detach().cpu().numpy()),device=t.device,dtype=a.dtype)
            dq0,dq1=self.dq([lo,hi])
            dp=pred[:,3]-chord[:,3]+phi[i]*(dq-((1-a[:,0])*dq0+a[:,0]*dq1))
            out[i]=torch.cat((up,anchor[:,3:4]+dp[:,None]),1)
        return out


def load_model(path,device="cpu"):
    return Lift(path,device).eval()


def setup(args):
    folder=args.grid.resolve().parent
    with np.load(args.grid) as z: frames=list(z["frames"])
    run="v2_dense_two_linear" if len(frames)==2 else "v2_dense_linear"
    anchor=REPO/"artifacts/aorta_20261119/runs"/run/"model_000120.pt"
    spec=dict(anchor=anchor.relative_to(REPO).as_posix(),grid=args.grid.resolve().relative_to(REPO).as_posix(),
              amplitude=1.,method="MAC forward plus endpoint defects")
    if args.reverse_grid:
        spec["reverse_grid"]=args.reverse_grid.resolve().relative_to(REPO).as_posix()
    fn=folder/("model_bidir.json" if args.reverse_grid else "model.json");fn.write_text(json.dumps(spec,indent=2),encoding="utf8")
    if args.midpoint:
        if frames!=[410,420]:raise ValueError("midpoint is only a proxy for endpoint-only solution")
        model=load_model(fn)
        metrics={}
        for kind in ("projected","native"):
            xyz,ref=read_dev(REPO/"artifacts/aorta_20261119/data/midpoint",kind,415)
            x=torch.tensor(np.column_stack((xyz,np.full(len(xyz),4.15))),dtype=torch.float32)
            with torch.no_grad(): pred=model(x).numpy()
            metrics[kind]={"U":float(np.linalg.norm(pred[:,:3]-ref[:,:3])/np.linalg.norm(ref[:,:3])),
                           "p":float(np.linalg.norm(pred[:,3]-ref[:,3])/np.linalg.norm(ref[:,3]))}
        (folder/("midpoint_bidir.json" if args.reverse_grid else "midpoint.json")).write_text(json.dumps(metrics,indent=2),encoding="utf8")
        print(metrics)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reverse-grid",type=Path)
    p.add_argument("--grid",type=Path,required=True);p.add_argument("--midpoint",action="store_true")
    setup(p.parse_args())
