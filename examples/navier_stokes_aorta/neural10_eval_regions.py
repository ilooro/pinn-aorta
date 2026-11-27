"""Diagnose a frozen candidate's velocity error along the vessel and across components."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from . import neural10_eval as registered


def inspect(freeze,frames,out):
    st = json.loads(freeze.read_text())
    cp = registered.ev.REPO / st["checkpoint"]["path"]
    if registered.ev.digest(cp)!=st["checkpoint"]["sha256"]:
        raise ValueError("Checkpoint changed")
    module, loader = st["loader"].split(":")
    model = getattr(importlib.import_module(module),loader)(cp,"cuda")
    geo,regions,wall = (registered.load_npz(f) for f in (registered.GEOMETRY,registered.REGIONS,registered.WALL))
    split = torch.load(registered.SPLIT,weights_only=True,map_location="cpu")
    xyz = dict(native_lumen=geo["sites"],projected_test=regions["projected_xyz"],native_wall=wall["points"])
    x = xyz["native_lumen"]
    cache = registered.EVAL_CACHE / registered.ev.digest(registered.PROTOCOL)
    rows=[]
    for frame in frames:
        truth=registered.reference(frame,xyz,split,geo,regions,wall,cache)["native_lumen"][:,:3]
        pred=registered.ev.predict(model,x,frame/100,"cuda",2048)[:,:3]
        sq=(pred-truth)**2
        for z in np.arange(-150,0,15):
            mask=(x[:,2]*1e3>=z)&(x[:,2]*1e3<z+15)
            if mask.any():
                rows.append(dict(frame=frame,z_mm=int(z),rel=100*np.sqrt(sq[mask].sum()/(truth[mask]**2).sum()),
                              share=100*sq[mask].sum()/sq.sum(),axial=100*sq[mask,2].sum()/sq[mask].sum()))
    registered.ev.write_rows(out,rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("freeze",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--frames",nargs="+",type=int,default=[413,418])
    a=p.parse_args()
    inspect(a.freeze,a.frames,a.out)
