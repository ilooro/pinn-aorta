"""Score neural candidates on allowed development observations and field-free physics."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .interval_select import collect, physics, physics_probes, read_dev
from .target_neural import OLD, load_model
from .three_frame_prepare import sha
from .efficient_evaluate import predict


def check(path, out, direct=False, raw=False):
    if direct:
        from .target_neural_direct import load_model as direct_model
        model=direct_model(path,"cpu",lift=not raw)
    else:
        model=load_model(path,"cpu")
    data=OLD/"data"
    frames=model.ref.base["frames"]
    directory=data/("three" if len(frames)==3 else "two")
    _, measured=collect(model,directory,frames,"cpu")
    probes=physics_probes(data/"three")
    result=dict(sha256=sha(path),frames=frames,physics=physics(model,probes,"cpu"),
        known={k:{f:float(v[f+"_relative_l2"]) for f in ("U","p")} for k,v in measured.items()})
    if len(frames)==2:
        _,metrics=collect(model,data/"midpoint",(415,),"cpu")
        result["midpoint"]={k:{f:float(v[f+"_relative_l2"]) for f in ("U","p")} for k,v in metrics.items()}
    with np.load(data/"geometry.npz") as d:
        xyz=d["inlet_xyz"][::7]; shape=d["inlet_shape"][::7]
        inlet_time=d["inlet_times_s"]; inlet_speed=d["inlet_speed"]
    inlet_num=inlet_den=0.
    for t in (4.1037,4.1261,4.1463,4.1617,4.1883,4.1961):
        u=predict(model,xyz,t,"cpu",2048)[:,:3]
        ref=np.zeros_like(u);ref[:,2]=shape*np.interp(t,inlet_time,inlet_speed)
        inlet_num+=((ref-u)**2).sum(); inlet_den+=(ref**2).sum()
    result["inlet_U_relative_l2"]=float(np.sqrt(inlet_num/inlet_den))
    out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--direct",action="store_true")
    p.add_argument("--raw",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode(), threadpool_limits(limits=2):
        check(a.checkpoint,a.out,a.direct,a.raw)
