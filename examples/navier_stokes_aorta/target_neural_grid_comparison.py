"""Compare fixed equal-weight native-grid PINN ensembles on the reserved midpoint."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .target_anchor import Anchors,OLD
from .target_neural_viscous import Interval,DirectionalCorrection
from .three_frame_prepare import REPO,sha
from .interval_select import read_dev


def compare(args):
    anchor=Anchors([410,420]);preds={}
    for name,path in args.model:
        ckpt=Path(path);cfg=json.loads(ckpt.with_name("config.json").read_text())
        if cfg["frames"]!=[410,420]:raise ValueError("Requires models trained with endpoints only")
        spec=cfg["segments"][0];seg=Interval(spec,anchor);net=DirectionalCorrection(REPO/spec["archive"],ckpt)
        store={}
        for kind in ("projected","native"):
            x,_=read_dev(OLD/"data/midpoint",kind,415);d=anchor.wall.depths(x)
            base=seg.base(seg.prepare(x,d),4.15)
            store[kind]=base+net(x,d,4.15)
        preds[name]=store
        del net,seg
    from itertools import combinations
    scores={}
    for kind in ("projected","native"):
        _,truth=read_dev(OLD/"data/midpoint",kind,415);scores[kind]={}
        for k in range(1,len(preds)+1):
            for names in combinations(preds,k):
                pred=np.mean([preds[v][kind] for v in names],axis=0)
                scores[kind]["+".join(names)]=float(np.linalg.norm(pred-truth[:,:3])/np.linalg.norm(truth[:,:3]))
    report=dict(checkpoints={k:sha(Path(v)) for k,v in args.model},midpoint=scores)
    with args.output.open("x") as f:json.dump(report,f,indent=2)
    print(scores,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",action="append",nargs=2,metavar=("NAME","CHECKPOINT"),required=True)
    p.add_argument("output",type=Path)
    a=p.parse_args();torch.set_num_threads(2)
    with threadpool_limits(limits=2):compare(a)
