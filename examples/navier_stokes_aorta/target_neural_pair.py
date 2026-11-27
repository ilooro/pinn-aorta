"""Compare endpoint-only native PINNs across two spatial resolutions."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .target_anchor import Anchors,OLD
from .target_neural_viscous import Interval,DirectionalCorrection
from .interval_select import read_dev
from .three_frame_prepare import REPO


def evaluate(fine,coarse,out):
    anchor=Anchors([410,420])
    models=[]
    for ckpt in (fine,coarse):
        cfg=json.loads(ckpt.with_name("config.json").read_text())
        if cfg["frames"]!=[410,420]:raise ValueError("Use two independent endpoint-only models")
        spec=cfg["segments"][0]
        models.append((Interval(spec,anchor),DirectionalCorrection(REPO/spec["archive"],ckpt)))
    report={}
    for kind in ("native","projected"):
        x,truth=read_dev(OLD/"data/midpoint",kind,415)
        d=anchor.wall.depths(x);truth=truth[:,:3]
        predictions=[]
        for seg,net in models:
            pred=seg.base(seg.prepare(x,d),4.15);delta=net(x,d,4.15)
            predictions.append((pred,delta))
        (f,df),(c,dc)=predictions
        def err(v):return float(np.linalg.norm(v-truth)/np.linalg.norm(truth))
        scores={}
        # Interpolation and Richardson sign are both tested on permitted data.
        for a in (-.5,-.25,0.,.25,.5,.75,1.):
            raw=f+a*(c-f)
            scores[f"raw_{a}"]=err(raw)
            scores[f"net_{a}"]=err(raw+(1-a)*df+a*dc)
            scores[f"coarse_viscous_{a}"]=err(raw+dc)
        out.parent.mkdir(exist_ok=True,parents=True)
        np.savez_compressed(out.with_name(out.stem+"_"+kind+".npz"),x=x,d=d,fine=f,df=df,coarse=c,dc=dc)
        report[kind]=scores
        print(kind,sorted(scores.items(),key=lambda z:z[1])[:6],flush=True)
    with out.open("x") as f:json.dump(report,f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("fine","coarse","out"):p.add_argument(k,type=Path)
    a=p.parse_args();torch.set_num_threads(2)
    with threadpool_limits(limits=2):evaluate(a.fine,a.coarse,a.out)
