"""Test effective wall distance as a subgrid velocity-profile closure on an allowed midpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .target_anchor import Anchors, OLD
from .target_native_model import Trajectory
from scipy.spatial import cKDTree


def normal(wall,x):
    h=1.5e-6
    v=np.column_stack([(wall.depths(x+dx)-wall.depths(x-dx))/(2*h) for dx in np.eye(3)*h])
    return v/np.linalg.norm(v,axis=1).clip(.1)[:,None]


def wall_coordinates(x,d):
    return np.column_stack((x*1000,1.8*np.log1p(d/.000055)))


class ShiftMap:
    def __init__(self, source):
        self.tree=cKDTree(wall_coordinates(source["x"],source["d"]))
        self.numerator=source["numerator"]
        self.denominator=source["denominator"]

    def gain(self,x,d):
        dist,ix=self.tree.query(wall_coordinates(x,d),k=72)
        wt=np.exp(-2*(dist/dist[:,-1:].clip(1e-7))**2)
        numerator=(wt*self.numerator[ix]).sum(1)
        denom=(wt*self.denominator[ix]).sum(1)
        return (numerator/denom.clip(1e-8)).clip(-.35,1.6)


def build(run,end,output):
    if end not in (415,420): raise ValueError("A labelled segment end is required")
    traj=Trajectory(run)
    anchor=Anchors([end])
    with np.load(OLD/f"dense/native_{end}.npz") as z:
        d=z["distance_m"]
        candidates=np.flatnonzero(d<.0012)
        ids=np.random.default_rng(73219).choice(candidates,min(48000,len(candidates)),replace=False)
        x=z["xyz"][ids];d=d[ids];u=z["U"][ids];point_id=z["point_id"][ids]
    nrm=normal(anchor.wall,x)
    result=[]
    for gain in (0.,1.):
        ds=gain*d*np.exp(-d/.0004)
        q=x+nrm*ds[:,None]
        pred=[]
        for k in range(0,len(x),2048):
            sl=slice(k,k+2048)
            pred.append(traj.at(traj.weights(q[sl],d[sl]+ds[sl]),end/100)[:,:3])
        result.append(np.concatenate(pred))
    delta=result[1]-result[0]
    numerator=((u-result[0])*delta).sum(1)
    denominator=(delta**2).sum(1)
    if output.exists(): raise FileExistsError(output)
    np.savez_compressed(output,x=x,d=d,numerator=numerator,denominator=denominator,
                        point_id=point_id,frame_id=np.full(len(x),end))


def test(run,output,calibration=None):
    traj=Trajectory(run)
    anchors=Anchors([410,420])
    rows={}
    with np.load(OLD/"data/midpoint/dev_native_415.npz") as data:
        x,d,truth=data["xyz"],data["distance_m"],data["U"]
    nrm=normal(anchors.wall,x)
    fs=anchors.predict(x,d)[:,:,:3]
    options={str(g):g for g in (0,.25,.50,1.,1.5)}
    if calibration:
        with np.load(calibration) as f: local=ShiftMap(f).gain(x,d)
        options.update(local=local,blended=.25+.5*local)
    for name,gain in options.items():
        ds=d*gain*np.exp(-d/.0004)
        w=traj.weights(x+nrm*ds[:,None],d+ds)
        a,r,b=(traj.at(w,t)[:,:3] for t in (4.10,4.15,4.20))
        for power in (1,2,3):
            s=.5**power
            est=r+(1-s)*(fs[:,0]-a)+s*(fs[:,1]-b)
            rows[f"{name}_{power}"]=float(np.linalg.norm(est-truth)/np.linalg.norm(truth))
    print(sorted(rows.items(),key=lambda row:row[1])[:5],flush=True)
    with output.open("x") as f: json.dump(rows,f,indent=2)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("run",type=Path);a.add_argument("output",type=Path)
    a.add_argument("--build-end",type=int)
    a.add_argument("--calibration",type=Path)
    args=a.parse_args()
    with threadpool_limits(2):
        if args.build_end: build(args.run,args.build_end,args.output)
        else: test(args.run,args.output,args.calibration)
