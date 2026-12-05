"""Evaluate the spatial source of error on the two declared development frames."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .. import neural10_eval as score
from .field import load_model


def run(run, out):
    torch.set_num_threads(2)
    spec=score.checked_protocol()
    model=load_model(run/"model.pt", "cpu")
    xyz=score.load_npz(score.GEOMETRY)["sites"]
    cache=score.EVAL_CACHE / score.ev.digest(score.PROTOCOL)
    rows=[]
    for frame in (413,418):
        # Reuse only a verified scorer cache whose source metadata matches.
        geom, regions, wall = (score.load_npz(p) for p in (score.GEOMETRY, score.REGIONS, score.WALL))
        points={"native_lumen":xyz, "projected_test":regions["projected_xyz"], "native_wall":wall["points"]}
        split=torch.load(score.SPLIT,weights_only=True,map_location="cpu")
        ref=score.reference(frame,points,split,geom,regions,wall,cache)["native_lumen"].astype("f8")
        model.jet_enabled=False
        base=score.ev.predict(model,xyz,frame/100,"cpu",1024)
        model.jet_enabled=True
        both=score.ev.predict(model,xyz,frame/100,"cpu",1024)
        for name,mask in (("jet", (xyz[:,2]>-.100)&(xyz[:,2]<-.047)),
                          ("outside", (xyz[:,2]<=-.100)|(xyz[:,2]>=-.047))):
            for kind,y in (("anchors",base),("full",both)):
                delta=y[mask]-ref[mask]
                rows.append(dict(frame=frame,zone=name,model=kind,n=int(mask.sum()),
                                 U_pct=100*np.linalg.norm(delta[:,:3])/np.linalg.norm(ref[mask,:3]),
                                 p_pct=100*np.linalg.norm(delta[:,3])/np.linalg.norm(ref[mask,3])))
    with out.open("x",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    run(a.run,a.out)
