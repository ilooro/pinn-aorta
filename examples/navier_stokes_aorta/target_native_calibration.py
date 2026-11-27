"""Calibrate spatially smooth velocity response using only the allowed end of a forecast."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from .target_native_model import Lift, OLD, REPO


def coordinates(x, d):
    return np.column_stack((x*1000, 2*np.log1p(np.minimum(d,.002)/.000065)))


class Response:
    def __init__(self, archive):
        self.tree = cKDTree(coordinates(archive["x"], archive["d"]))
        self.base = archive["end_pred"]
        self.delta = archive["end_true"]-self.base

    def transform(self, x, d):
        arrays=[]
        for start in range(0,len(x),1024):
            q=coordinates(x[start:start+1024], d[start:start+1024])
            ds, neighbours=self.tree.query(q,k=96)
            wt=np.exp(-1.5*(ds / np.maximum(ds[:,-1:],1e-7))**2)
            f=self.base[neighbours]
            delta=self.delta[neighbours]
            ft=(f*wt[:,:,None]).transpose(0,2,1)
            lhs=ft@f
            rhs=ft@delta
            tr=lhs.trace(axis1=1,axis2=2).clip(.0001)
            scalar=(rhs.trace(axis1=1,axis2=2)/tr).clip(-.65,1.5)
            coeff=np.linalg.solve(lhs+np.eye(3)[None]*(.10*tr[:,None,None]),
                                  rhs+np.eye(3)[None]*(.10*tr*scalar)[:,None,None])
            arrays.append(np.stack((scalar[:,None,None]*np.eye(3)[None],coeff),1))
        return np.concatenate(arrays)


def build(run, end, out):
    if end not in (415,420):
        raise ValueError("Requires a permitted end frame")
    from .target_native_model import Trajectory
    traj=Trajectory(run)
    with np.load(OLD/f"dense/native_{end}.npz") as source:
        d=source["distance_m"]
        rng=np.random.default_rng(5951)
        ids=rng.choice(len(d),min(64000,len(d)),replace=False)
        x=source["xyz"][ids]; d=d[ids]; truth=source["U"][ids]
        point_id=source["point_id"][ids]
    pred=[]
    for i in range(0,len(x),1024):
        w=traj.weights(x[i:i+1024], d[i:i+1024])
        pred.append(traj.at(w,end/100)[:,:3])
    if out.exists(): raise FileExistsError(out)
    np.savez_compressed(out,x=x,d=d,end_true=truth,end_pred=np.concatenate(pred),
                        frame_id=np.full(len(x),end),point_id=point_id)


def test(run, calibration, out):
    model=Lift(dict(frames=[410,420],runs=[str(run)]))
    response=Response(np.load(calibration))
    result={}
    for typ in ("projected","native"):
        with np.load(OLD/f"data/midpoint/dev_{typ}_415.npz") as rows:
            x=rows["xyz"]; truth=rows["U"]
        d=model.anchor.wall.depths(x)
        f,parts=model.prepare(x)
        w,a,b=parts[0]
        a,b=a[:,:3],b[:,:3]
        r=model.runs[0].at(w,4.15)[:,:3]
        da,db=f[:,0,:3]-a,f[:,1,:3]-b
        maps=response.transform(x,d)
        frac=np.exp(-d/.00065)[:,None]
        values={}
        def score(k,v):
            values[k]=float(np.linalg.norm(v-truth)/np.linalg.norm(truth))
        score("raw",r)
        for power in (1,2,3,4,5):
            s=.5**power
            score(f"power_{power}",r+(1-s)*da+s*db)
        # Response changes can persist in the boundary layer even when
        # the instantaneous high-frequency end defect is decorrelated.
        for k,m in enumerate(maps.transpose(1,0,2,3)):
            dot=lambda value: np.einsum("ni,nij->nj",value,m)
            for gain in (.5,1.):
                for power in (2,3,4):
                    s=.5**power
                    for skin in (0,1):
                        c=1 if not skin else frac
                        corr=r+(1-s)*da+s*db+gain*c*(dot(r)-.5*dot(a)-s*dot(b))
                        score(f"map{k}_gain{gain}_power{power}_skin{skin}",corr)
        result[typ]=values
        print(typ,sorted(values.items(),key=lambda a:a[1])[:7],flush=True)
    with out.open("x") as f: json.dump(result,f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("build","test"));p.add_argument("run",type=Path)
    p.add_argument("--end",type=int,default=420);p.add_argument("--calibration",type=Path,required=True)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    with threadpool_limits(limits=2):
        if a.action=="build": build(a.run,a.end,a.calibration)
        else: test(a.run,a.calibration,a.output)
