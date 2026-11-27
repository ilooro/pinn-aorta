"""Smooth body-fitted anchor interpolation and isolated native restart generation."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch
from threadpoolctl import threadpool_limits

from .efficient_reduced import Wall
from .interval_dense_spatial import NativeSpatial
from .three_frame_prepare import REPO, sha


OLD=REPO/"artifacts/aorta_20261119"


class Anchors:
    def __init__(self, frames, scale=1.0):
        if not set(frames)<= {410,415,420}:
            raise ValueError("Forbidden CFD time")
        values=[]
        self.frames=tuple(frames)
        self.scale=scale
        for frame in frames:
            with np.load(OLD/f"dense/native_{frame}.npz") as a:
                if not np.all(a["frame_id"]==frame):
                    raise ValueError("Invalid frame")
                if not values:
                    self.xyz=a["xyz"]; self.d=a["distance_m"]; ids=a["point_id"]
                elif not np.array_equal(a["point_id"],ids): raise ValueError("Mismatched anchor IDs")
                values.append(np.column_stack((a["U"],a["p"])))
        all_values=np.stack(values,axis=1)
        self.sp=NativeSpatial(dict(xyz=torch.from_numpy(self.xyz),values=torch.from_numpy(all_values)))
        take=self.d<.0015
        self.wxyz=self.features(self.xyz[take],self.d[take])
        self.tree=cKDTree(self.wxyz)
        self.wlabel=all_values[take,:,:3]/self.factor(self.d[take])[:,None,None]
        with np.load(OLD/"data/geometry.npz") as geom:
            faces=geom["wall_faces"]
            self.wall=Wall(geom["wall_vertices"],np.column_stack((np.full(len(faces),3),faces)).ravel())

    def features(self,xyz,d):
        return np.column_stack((xyz*1000,self.scale*np.log1p(d/.000045)))

    @staticmethod
    def factor(d):
        return np.tanh(d/.00040)

    def wall_velocity(self,xyz,d):
        q=self.features(xyz,d)
        vals=[]
        for first in range(0,len(q),1024):
            sub=q[first:first+1024]
            dist,ix=self.tree.query(sub,k=36)
            radius=np.maximum(dist[:,-1],1e-6)
            dx=(self.wxyz[ix]-sub[:,None])/radius[:,None,None]
            design=np.stack([np.ones_like(dist),*dx.transpose(2,0,1),
                             *(dx[:,:,a]*dx[:,:,b] for a in range(4) for b in range(a,4))],axis=2)
            r=dist/radius[:,None]
            w=np.exp(-3*r*r)/(.05+r*r)
            at=(design*w[:,:,None]).transpose(0,2,1)
            gram=at@design
            diag=np.arange(15)
            gram[:,diag,diag]+=np.array([0.]+[.0006]*4+[.009]*10)
            label=self.wlabel[ix].reshape(len(sub),36,-1)
            # Only the intercept is needed. One solve serves all velocity components/times.
            first_unit=np.zeros((len(sub),15,1));first_unit[:,0,:]=1
            weights=(np.linalg.solve(gram,first_unit).transpose(0,2,1)@at)
            vals.append((weights@label).reshape(len(sub),len(self.frames),3))
        return np.concatenate(vals)*self.factor(d)[:,None,None]

    def predict(self,xyz,d=None):
        if d is None: d=self.wall.depths(xyz)
        all_fields=self.sp.pos(xyz)[0]
        near=d<.00045
        if near.any():
            w=np.clip((d[near]-.00022)/.00023,0,1)
            w=(w*w*(3-2*w))[:,None,None]
            all_fields[near,:,:3]=(1-w)*self.wall_velocity(xyz[near],d[near])+w*all_fields[near,:,:3]
        return all_fields


def prepare(args):
    start=perf_counter()
    model=Anchors(args.frames,args.scale)
    with np.load(OLD/f"data/three/dev_native_{args.frames[0]}.npz") as rows:
        xyz,depth=rows["xyz"],rows["distance_m"]
    pred=model.predict(xyz,depth)
    stats={}
    for j,t in enumerate(args.frames):
        with np.load(OLD/f"data/three/dev_native_{t}.npz") as rows:
            stats[t]=float(np.linalg.norm(rows["U"]-pred[:,j,:3])/np.linalg.norm(rows["U"]))
    print("Dev wall U relative L2",stats,flush=True)
    if args.dry: return
    cc=np.load(args.centres,mmap_mode="r")
    args.output.mkdir(parents=True,exist_ok=True)
    outputs=[]
    for frame in args.frames:
        pair=[]
        for f,shape in (("U",(len(cc),3)),("p",(len(cc),))):
            path=args.output/f"{f}_{frame}.npy"
            if path.exists(): raise FileExistsError(path)
            pair.append(np.lib.format.open_memmap(path,mode="w+",dtype="f8",shape=shape))
        outputs.append(pair)
    for i in range(0,len(cc),16000):
        sl=slice(i,i+16000)
        current=model.predict(cc[sl])
        for j,(u,p) in enumerate(outputs):
            u[sl]=current[:,j,:3]; p[sl]=current[:,j,3]
        if (i//16000)%25==0: print(f"{i}/{len(cc)}, {perf_counter()-start:.1f}s",flush=True)
    for u,p in outputs:
        u.flush();p.flush()
    metadata=dict(frames=args.frames,wall_feature_scale=args.scale,dev_wall_rel_l2=stats,
                  coordinates_sha256=sha(args.centres),seconds=perf_counter()-start,
                  source={f:sha(OLD/f"dense/native_{f}.npz") for f in args.frames})
    (args.output/("anchors_"+"_".join(map(str,args.frames))+".json")).write_text(json.dumps(metadata,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames",nargs="+",type=int,required=True)
    p.add_argument("--scale",type=float,default=1.)
    p.add_argument("--centres",type=Path,default=REPO/"artifacts/target10/native/original/cc.npy")
    p.add_argument("--output",type=Path,default=REPO/"artifacts/target10/solver/foam_init")
    p.add_argument("--dry",action="store_true")
    with threadpool_limits(limits=2): prepare(p.parse_args())
