"""Evaluation-only signed amplitude/direction diagnostics for the registered expansion region."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
from scipy.cluster.vq import kmeans2
import torch

from . import neural10_eval as registered


def inspect(freeze,frames,out):
    st=json.loads(freeze.read_text())
    ck=registered.ev.REPO/st["checkpoint"]["path"]
    if registered.ev.digest(ck)!=st["checkpoint"]["sha256"]:raise ValueError("Checkpoint changed")
    module,loader=st["loader"].split(":")
    net=getattr(importlib.import_module(module),loader)(ck,"cuda")
    geo,regions,wall=(registered.load_npz(f) for f in (registered.GEOMETRY,registered.REGIONS,registered.WALL))
    split=torch.load(registered.SPLIT,weights_only=True,map_location="cpu")
    xyz=dict(native_lumen=geo["sites"],projected_test=regions["projected_xyz"],native_wall=wall["points"])
    x=xyz["native_lumen"]
    cache=registered.EVAL_CACHE/registered.ev.digest(registered.PROTOCOL)
    rows=[]
    for frame in frames:
        truth=registered.reference(frame,xyz,split,geo,regions,wall,cache)["native_lumen"][:,:3]
        pred=registered.ev.predict(net,x,frame/100.,"cuda",3072)[:,:3]
        masks=[]
        for lo,hi in ((-90,-60),(-90,-75),(-75,-60),(-135,-120),(-120,-105)):
            s=(x[:,2]>=lo/1000)&(x[:,2]<hi/1000)
            masks.append((lo,hi,"both",s))
            if hi<=-105:
                centers,group=kmeans2(x[s,:2],2,minit="++",seed=321)
                for name,idx in zip(("smaller_x","larger_x"),np.argsort(centers[:,0])):
                    keep=s.copy();keep[s]=group==idx
                    masks.append((lo,hi,name,keep))
        for lo,hi,name,s in masks:
            p=pred[s].astype(float);v=truth[s].astype(float)
            p2=(p*p).sum(1);v2=(v*v).sum(1)
            delta=(np.average(x[s],axis=0,weights=p2**2)-np.average(x[s],axis=0,weights=v2**2))*1000
            rows.append(dict(frame=frame,z0_mm=lo,z1_mm=hi,region=name,n=int(s.sum()),
                             predicted_to_reference_norm=np.sqrt(p2.sum()/v2.sum()),
                             predicted_to_reference_axial_mean=p[:,2].mean()/v[:,2].mean(),
                             predicted_to_reference_speed_std=np.sqrt(p2).std()/np.sqrt(v2).std(),
                             direction_cosine=np.sum(p*v)/np.sqrt(p2.sum()*v2.sum()),
                             jet_centroid_dx_mm=delta[0],jet_centroid_dy_mm=delta[1],jet_centroid_dz_mm=delta[2],
                             relative_u_pct=100*np.linalg.norm(p-v)/np.linalg.norm(v)))
    registered.ev.write_rows(out,rows)


if __name__=="__main__":
    c=argparse.ArgumentParser(description=__doc__)
    c.add_argument("freeze",type=Path);c.add_argument("out",type=Path)
    c.add_argument("--frames",nargs="+",type=int,default=[413,418])
    a=c.parse_args()
    inspect(a.freeze,a.frames,a.out)
