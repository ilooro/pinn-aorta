"""Compare predeclared optical and finite-volume mixtures at the allowed midpoint."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .target_neural import OLD
from .target_neural_transport import load_model as optical
from .solver_lift import load_model as mac
from .efficient_evaluate import predict
from .interval_select import read_dev
from .three_frame_prepare import REPO,sha


def trial(op_path,mac_path,output):
    op=optical(op_path);fv=mac(mac_path)
    if len(op.frames)!=2 or len(fv.frames)!=2: raise ValueError("Expected endpoint-only models")
    all_metrics={}
    for name in ("projected","native"):
        xyz,target=read_dev(OLD/"data/midpoint",name,415)
        x=predict(op,xyz,4.15,"cpu",4096)[:,:3]
        y=predict(fv,xyz,4.15,"cpu",4096)[:,:3]
        d=op.anchor.wall.depths(xyz)
        gate=np.minimum(1,d/.0010)[:,None]
        truth=target[:,:3]
        def rel(pred): return float(np.linalg.norm(pred-truth)/np.linalg.norm(truth))
        all_metrics[name]={}
        for a in (.0,.25,.5,.75,1.):
            all_metrics[name][f"equal_{a}"]=rel(y+a*(x-y))
            all_metrics[name][f"interior_{a}"]=rel(y+a*gate*(x-y))
    body=dict(optical=op_path.resolve().relative_to(REPO).as_posix(),mac=mac_path.resolve().relative_to(REPO).as_posix(),
              optical_sha256=sha(op_path),mac_sha256=sha(mac_path),midpoint=all_metrics)
    with output.open("x") as f: json.dump(body,f,indent=2)
    print(body["midpoint"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for v in ("optical","mac","out"):p.add_argument(v,type=Path)
    a=p.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode(),threadpool_limits(limits=2): trial(a.optical,a.mac,a.out)
