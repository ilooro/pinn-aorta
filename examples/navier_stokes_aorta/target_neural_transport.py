"""Deformable spatial-transformer interpolation of allowed velocity snapshots.

Bidirectional neural deformation lattices register normalized vector fields
on the native lumen mask. No source frame is queried between anchors.
"""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

from .three_frame_prepare import REPO, sha
from .interval_training import load_model as load_anchor
from .interval_select import collect


def padded(ijk,shape):
    mask=np.zeros(shape,bool);mask[tuple(ijk.T)]=True
    _,nearest=ndimage.distance_transform_edt(~mask,return_indices=True)
    index=np.full(shape,-1,np.int32);index[tuple(ijk.T)]=np.arange(len(ijk))
    return mask,index[tuple(nearest)]


def trilerp(vol,pt,shape):
    pos=2*pt/(shape-1)-1
    val=F.grid_sample(vol,pos[:,None,None],mode="bilinear",padding_mode="border",align_corners=True)
    return val[:,:,0,0].transpose(1,2)


def register(ijk,shape,velocity,q,spacing,frames,device):
    mask,ext=padded(ijk,shape)
    depth=ndimage.distance_transform_edt(mask).astype("f4")*spacing
    signed=depth-ndimage.distance_transform_edt(~mask).astype("f4")*spacing
    gridshape=torch.tensor(shape,device=device).float()
    coordinates=torch.as_tensor(ijk,device=device).float().unsqueeze(0)
    histories=[];maps=[]
    for half in range(len(frames)-1):
        volumes=[]
        for phase in (half,half+1):
            u=velocity[:,phase]/max(abs(q[phase]),.05)
            # Normalize amplitude contrast while retaining the jet direction.
            spatial=np.concatenate((u[ext],np.tanh(signed[...,None]/.0025)*.65),axis=-1)
            volumes.append(spatial.transpose(3,2,1,0))
        volumes=torch.as_tensor(np.stack(volumes),dtype=torch.float32,device=device)
        ref=trilerp(volumes,coordinates.expand(2,-1,-1),gridshape)
        field=None; loss_hist=[]
        span=(frames[half+1]-frames[half])/100
        maxshift=min(20.,.18*span/spacing)
        for cell,updates in ((8,65),(4,75),(2,60)):
            size=tuple(np.maximum(3,np.ceil((shape[::-1]-1)/cell).astype(int)+1))
            init=(torch.zeros((2,3,*size),device=device) if field is None else
                  F.interpolate(field.detach(),size=size,mode="trilinear",align_corners=True))
            field=torch.nn.Parameter(init)
            opt=torch.optim.Adam([field],lr=.32 if cell==8 else .15 if cell==4 else .075)
            for i in range(updates):
                shift=trilerp(field,coordinates.expand(2,-1,-1),gridshape)
                moved=coordinates+shift
                pred=trilerp(volumes.flip([0]),moved,gridshape)
                back=trilerp(field.flip([0]),moved,gridshape)
                mse=((pred-ref).square()+.0025).sqrt().mean()
                reg=sum(field.diff(dim=axis).square().mean() for axis in (2,3,4))/(cell*cell)
                inverse=((shift+back)/maxshift).square().mean()
                loss=mse+.085*reg+.2*inverse+.01*(shift/maxshift).square().mean()
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                with torch.no_grad():
                    field.clamp_(-maxshift,maxshift)
            loss_hist.append(dict(cell=int(cell),steps=updates,loss=float(loss),match=float(mse),
                                  smooth=float(reg),inverse=float(inverse)))
        maps.append(field.detach().cpu().numpy())
        histories.append(loss_hist)
    return maps,histories


def fit(args):
    start=time.perf_counter()
    with np.load(args.mac) as z:
        shape=z["shape"]; ijk=z["ijk"]; velocity=z["anchors"][:,:,:3]
        origin=z["origin"]; spacing=float(z["h"]); frames=z["frames"]
    metadata=json.loads(args.mac.with_name("config.json").read_text())
    if list(frames)!=metadata["frames"] or tuple(frames) not in ((410,420),(410,415,420)):
        raise ValueError("Expected isolated two- or three-frame geometry and labels")
    with np.load(REPO/"artifacts/aorta_20261119/data/geometry.npz") as z:
        table=np.column_stack((z["inlet_times_s"],z["inlet_speed"]))
    q=np.interp(frames/100,table[:,0],table[:,1])
    maps,hist=register(ijk,shape,velocity,q,spacing,frames,args.device)
    args.output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.output/"registration.npz",ijk=ijk,shape=shape,velocity=velocity,
        frames=frames,origin=origin,spacing=spacing,table=table,
        **{f"map_{i}":m for i,m in enumerate(maps)})
    cfg=dict(seed=0,anchor=str(args.anchor.resolve().relative_to(REPO)),anchor_sha256=sha(args.anchor),
             mac_sha256=sha(args.mac),mac_config=metadata,frames=frames.tolist(),history=hist,
             seconds=time.perf_counter()-start,device=args.device,code_sha256=sha(Path(__file__)))
    (args.output/"fit.json").write_text(json.dumps(cfg,indent=2))
    return cfg


class Transport(torch.nn.Module):
    def __init__(self,path,device):
        super().__init__()
        self.spec=json.loads(Path(path).read_text())
        self.anchor=load_anchor(REPO/self.spec["anchor"],device)
        with np.load(Path(path).parent/"registration.npz") as z:
            self.frames=z["frames"]/100;self.table=z["table"]
            self.ijk=z["ijk"];self.origin=z["origin"];self.shape=z["shape"];self.spacing=float(z["spacing"])
            self.maps=[z[f"map_{i}"] for i in range(len(self.frames)-1)]
            _,ext=padded(self.ijk,self.shape)
            self.vel=z["velocity"][ext]
        self.q=np.interp(self.frames,self.table[:,0],self.table[:,1]);self.cache=OrderedDict()

    def exact(self,xyz):
        key=hashlib.blake2b(np.ascontiguousarray(xyz),digest_size=12).digest()
        if key not in self.cache:
            prop=self.anchor.properties(xyz)
            k=len(self.frames)
            d=prop[:,3]
            r=((d-.00006)/.00014).clamp(0,1)
            r=r**3*(10+r*(-15+6*r))
            core=prop[:,4:4+4*k].reshape(-1,k,4)
            native=prop[:,4+4*k:4+7*k].reshape(-1,k,3)
            u=torch.lerp(native,core[:,:,:3],r[:,None,None])
            self.cache[key]=(u.cpu().numpy(),core[:,:,3],d.cpu().numpy())
            if len(self.cache)>64: self.cache.popitem(last=False)
        return self.cache[key]

    def shift(self,position,segment,direction):
        lattice=self.maps[segment][direction]
        coords=(position/(self.shape-1)*(np.array(lattice.shape[1:][::-1])-1))[:,::-1].T
        return np.stack([ndimage.map_coordinates(c,coords,order=1,prefilter=False,mode="nearest")
                         for c in lattice],axis=1)

    def value(self,position,phase):
        return np.stack([ndimage.map_coordinates(self.vel[...,phase,c],position.T,order=1,mode="nearest",
                                                 prefilter=False) for c in range(3)],axis=1)

    def wall_u(self,xyz,depth,phase):
        features=np.column_stack((xyz*1000,1.7*np.log1p(depth/.00005)))
        ds,idx=self.anchor.native_tree.query(features,k=16)
        r=ds/np.maximum(ds[:,-1:],1e-8)
        w=(1-r)**4*(1+4*r)/(.15**2+ds**2)
        w/=np.maximum(w.sum(1,keepdims=True),1e-20)
        return np.einsum("nk,nkc,n->nc",w,self.anchor.shear[idx,phase],depth)

    def forward(self,xyzt):
        xyz=np.ascontiguousarray(xyzt[:,:3].detach().cpu().numpy())
        t=xyzt[:,3].detach().cpu().numpy().astype(float)
        u,p,d=self.exact(xyz)
        weight=self.anchor.time_weights(xyzt[:,3])[2]
        pressure=(weight*p).sum(1,keepdim=True)
        result=np.empty((len(t),3),"f4")
        segments=np.searchsorted(self.frames,t).clip(1,len(self.frames)-1)-1
        q=np.interp(t,self.table[:,0],self.table[:,1])
        for i in range(len(self.frames)-1):
            ids=np.flatnonzero(segments==i)
            if not len(ids): continue
            s=((t[ids]-self.frames[i])/(self.frames[i+1]-self.frames[i])).clip(0,1)[:,None]
            pos=(xyz[ids]-self.origin)/self.spacing
            fields=[]
            for side,fraction in ((0,s),(1,1-s)):
                j=i+side
                moved=pos.copy()
                for _ in range(3):
                    moved=pos-fraction*self.shift(moved,i,side)*self.spec["motion"]
                corr=self.value(moved,j)-self.value(pos,j)
                near=d[ids]<.0006
                if near.any():
                    current=xyz[ids][near]; shifted=(moved[near]*self.spacing+self.origin)
                    depth=d[ids][near]
                    sc=self.wall_u(shifted,depth,j)-self.wall_u(current,depth,j)
                    blend=np.clip((depth-.00019)/.0004,0,1)[:,None]
                    corr[near]=(1-blend)*sc+blend*corr[near]
                fields.append(u[ids,j]+corr)
            # Both pressure-driven and unmodulated endpoint fields obey all anchors.
            raw=(1-s)*fields[0]+s*fields[1]
            gain=q[ids,None]/((1-s)*self.q[i]+s*self.q[i+1])
            result[ids]=raw*(1+self.spec["gain"]*(gain-1))
        return torch.cat((torch.as_tensor(result,device=xyzt.device),pressure),1)


def load_model(checkpoint,device="cpu"):
    return Transport(checkpoint,device).eval()


def prepare_variants(args):
    cfg=fit(args)
    results=[]
    for motion in (.0,.6,1.):
        for gain in (0.,.6,1.):
            spec=dict(anchor=cfg["anchor"],motion=motion,gain=gain,
                      archive_sha256=sha(args.output/"registration.npz"))
            path=args.output/f"m{motion:.1f}_q{gain:.1f}.json"
            path.write_text(json.dumps(spec,indent=2))
            if len(cfg["frames"])==2:
                model=load_model(path)
                with torch.inference_mode():
                    _,metrics=collect(model,REPO/"artifacts/aorta_20261119/data/midpoint",(415,),"cpu")
                results.append(dict(**spec,development={k:v['U_relative_l2'] for k,v in metrics.items()}))
                print(results[-1],flush=True)
    if results:
        (args.output/"midpoint.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mac",type=Path,required=True)
    p.add_argument("--anchor",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        prepare_variants(a)
