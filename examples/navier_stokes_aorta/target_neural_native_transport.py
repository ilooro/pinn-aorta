"""Separate fixed spatial and transported endpoint defects on native FVM paths."""
import argparse
from pathlib import Path
import json
import numpy as np
from scipy.spatial import cKDTree
import torch
from threadpoolctl import threadpool_limits

from .target_native_model import Trajectory
from .target_anchor import Anchors,OLD
from .three_frame_prepare import REPO
from .interval_select import read_dev


class Propagator:
    def __init__(self,run,anchor):
        self.run=run;self.anchor=anchor
        self.tree=cKDTree(run.xyz)
        with np.load(OLD/"data/geometry.npz") as z:
            verts=z["wall_vertices"];faces=z["wall_faces"]
        tri=verts[faces]
        normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        self.normals=np.zeros_like(verts)
        for j in range(3): np.add.at(self.normals,faces[:,j],normal)
        self.normals/=np.maximum(np.linalg.norm(self.normals,axis=1,keepdims=True),1e-20)
        self.wall_tree=cKDTree(verts)

    def velocity(self,x,t,d):
        r=self.run
        # The fast characteristic quadrature only needs a stable velocity.
        # The requested output and endpoint defects use the full MLS operator.
        dist,idx=r.tree.query(r.feature(x,d),k=8)
        w=1/(.07+dist**2)
        w/=w.sum(1,keepdims=True)
        w*=r.vel_factor(d)[:,None]/np.maximum(r.vel_factor(r.d[idx]),.012)
        k=np.clip(np.searchsorted(r.times,t)-1,0,len(r.times)-2)
        s=(t-r.times[k])/(r.times[k+1]-r.times[k])
        u0=np.einsum("nk,nkc->nc",w,r.field[k,idx,:3])
        u1=np.einsum("nk,nkc->nc",w,r.field[k+1,idx,:3])
        u=(1-s)*u0+s*u1
        return u

    def travel(self,x,d,start,end,factor=1):
        q=x.astype("f8").copy()
        steps=max(1,int(np.ceil(abs(end-start)/.0025)))
        dt=(end-start)/steps
        near=np.clip(1-d/.00075,0,1)
        depth=d.copy()
        active=np.ones(len(q),bool)
        for k in range(steps):
            tm=start+(k+.5)*dt
            v=self.velocity(q,tm,depth)
            if near.any():
                # Project the near-wall motion onto the local tangent plane.
                n=self.normals[self.wall_tree.query(q)[1]]
                v-=near[:,None]*(n*v).sum(1,keepdims=True)*n
            new=q+dt*factor*v
            # At a cap a material path exits the computational field.
            # Stop at the last represented point instead of extrapolating it.
            active&=self.tree.query(new)[0]<.0022
            q=np.where(active[:,None],new,q)
            depth=near*d+(1-near)*self.anchor.wall.depths(q)
        return q,depth

    def defect(self,xyz,d,j,t):
        w=self.run.weights(xyz,d)
        return self.anchor.predict(xyz,d)[:,j,:3]-self.run.at(w,t)[:,:3]

    def components(self,x,d,j,t,factor=1):
        run=self.run
        lo,hi=self.anchor.frames[j]/100,self.anchor.frames[j+1]/100
        left=self.defect(x,d,j,lo);right=self.defect(x,d,j+1,hi)
        y,dy=self.travel(x,d,t,hi,factor)
        z,dz=self.travel(x,d,t,lo,factor)
        # Defects represent velocity. In the viscous layer their natural
        # transported quantity is the wall-normalized velocity (wall shear).
        sy=run.vel_factor(d)/np.maximum(run.vel_factor(dy),.01)
        sz=run.vel_factor(d)/np.maximum(run.vel_factor(dz),.01)
        moved_l=self.defect(z,dz,j,lo)*sz[:,None]
        moved_r=self.defect(y,dy,j+1,hi)*sy[:,None]
        moved_l_at_r=self.defect(y,dy,j,lo)*sy[:,None]
        return left,right,moved_l,moved_r,moved_l_at_r


def candidate(pred,terms,s,depth,mode,power):
    left,right,ml,mr,mlr=terms
    b=s**power
    if mode=="fixed": return pred+(1-b)*left+b*right
    if mode=="both": return pred+(1-b)*ml+b*mr
    if mode=="difference": return pred+left+b*(mr-mlr)
    if mode=="right": return pred+(1-b)*left+b*mr
    if mode=="local_and_advected": return pred+(1-b)*left+b*(right+mr)/2
    if mode=="difference_half": return pred+left+b*((mr-mlr)+(right-left))/2
    if mode=="wall_fixed_jet_advected":
        a=np.clip(depth[:,None]/.001,0,1)
        return pred+(1-b)*left+b*((1-a)*right+a*mr)
    raise ValueError(mode)


def inspect(runpath,out):
    config=json.loads((runpath/"config.json").read_text())
    if [config["first"],config["end"]]!=[410,420]: raise ValueError("Use endpoint-only FVM run")
    out.mkdir(parents=True,exist_ok=False)
    run=Trajectory(runpath);a=Anchors([410,420]);m=Propagator(run,a)
    results={}
    for kind in ("projected","native"):
        x,truth=read_dev(OLD/"data/midpoint",kind,415)
        d=a.wall.depths(x)
        w=run.weights(x,d);pred=run.at(w,4.15)[:,:3]
        terms=m.components(x,d,0,4.15)
        # Save predictions for independent, permitted midpoint comparison.
        np.savez_compressed(out/(kind+".npz"),xyz=x,depth=d,forecast=pred,left=terms[0],right=terms[1],
                            moved_left=terms[2],moved_right=terms[3],moved_left_at_right=terms[4])
        def err(v): return float(np.linalg.norm(v-truth[:,:3])/np.linalg.norm(truth[:,:3]))
        r={"forecast":err(pred)}
        for mode in ("fixed","both","difference","right","local_and_advected","difference_half","wall_fixed_jet_advected"):
            for power in (1,2,3,4):
                r[f"{mode}_{power}"]=err(candidate(pred,terms,.5,d,mode,power))
        results[kind]=r
        print(kind,sorted(r.items(),key=lambda a:a[1])[:8],flush=True)
    (out/"midpoint.json").write_text(json.dumps(results,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    with threadpool_limits(limits=2): inspect(args.run,args.output)
