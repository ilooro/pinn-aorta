"""Evaluation-only jet diagnostics on the registered native-volume controls."""
import argparse
import importlib
import json
from pathlib import Path
import numpy as np
import torch

from . import neural10_eval as registered


def assess(freeze, out, frames):
    rec = json.loads(freeze.read_text())
    cp = registered.ev.REPO/rec["checkpoint"]["path"]
    if registered.ev.digest(cp)!=rec["checkpoint"]["sha256"]:
        raise ValueError("Frozen weights changed")
    mod, name = rec["loader"].split(":")
    model=getattr(importlib.import_module(mod),name)(cp,"cpu")
    torch.set_num_threads(2)
    geo,regions,wall = (registered.load_npz(f) for f in (registered.GEOMETRY,registered.REGIONS,registered.WALL))
    split=torch.load(registered.SPLIT,weights_only=True,map_location="cpu")
    xyz=dict(native_lumen=geo["sites"],projected_test=regions["projected_xyz"],native_wall=wall["points"])
    x=xyz["native_lumen"]
    rows=[]
    for f in frames:
        tru=registered.reference(f,xyz,split,geo,regions,wall,registered.EVAL_CACHE/registered.ev.digest(registered.PROTOCOL))["native_lumen"][:,:3]
        est=registered.ev.predict(model,x,f/100,"cpu",4096)[:,:3]
        for z in range(-145,0,5):
            sel=(x[:,2]>=z*.001)&(x[:,2]<(z+5)*.001)
            a,b=est[sel],tru[sel]
            if not len(a):
                continue
            e,fact=(a-b)**2,(b*b).sum()
            def centroid(u):
                wt=np.minimum(0,u[:,2])**4
                return (wt[:,None]*x[sel,:2]).sum(0)/wt.sum()
            dist=(centroid(a)-centroid(b))*1000
            rows.append(dict(frame=f,z_mm=z,n=len(a),U_pct=float(100*np.sqrt(e.sum()/fact)),
                        U_energy_ratio=float((a*a).sum()/fact),axial_energy_ratio=float((a[:,2]**2).sum()/(b[:,2]**2).sum()),
                        direction_cosine=float((a*b).sum()/np.sqrt((a*a).sum()*fact)),
                        axial_jet_shift_mm=float(np.linalg.norm(dist)),SSE_share=float(e.sum()/((est-tru)**2).sum())))
    registered.ev.write_rows(out,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("freeze",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--frames",type=int,nargs="+",default=[417,418])
    a=p.parse_args()
    assess(a.freeze,a.output,a.frames)
