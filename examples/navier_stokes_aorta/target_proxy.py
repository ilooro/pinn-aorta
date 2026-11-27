"""Score an endpoint-only velocity model on the fixed, permitted midpoint development set."""
import argparse
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .efficient_evaluate import digest
from .target_anchor import OLD


def compare(checkpoint, loader, output, device):
    module,method=loader.split(":")
    model=getattr(importlib.import_module(module),method)(checkpoint,device)
    report=dict(checkpoint=str(checkpoint),sha256=digest(checkpoint),loader=loader)
    for kind in ("projected","native"):
        source=OLD/f"data/midpoint/dev_{kind}_415.npz"
        with np.load(source) as z:
            x=z["xyz"]; u=z["U"]
        xt=np.column_stack((x,np.full(len(x),4.15,"f4"))).astype("f4")
        with torch.no_grad():
            pred=model(torch.as_tensor(xt,device=device)).cpu().numpy()[:,:3]
        delta=pred-u
        report[kind]=dict(n=len(x),ref_sha256=digest(source),
                          rel_l2=float(np.linalg.norm(delta)/np.linalg.norm(u)),
                          rmse_m_s=float(np.sqrt((delta**2).sum(1).mean())))
    report["selection_mean"]=.5*(report["projected"]["rel_l2"]+report["native"]["rel_l2"])
    print(json.dumps(report,indent=2),flush=True)
    with output.open("x") as f: json.dump(report,f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--loader",default="examples.navier_stokes_aorta.target_native_model:load_model")
    p.add_argument("--device",default="cpu")
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.checkpoint.suffix==".json":
        spec=json.loads(a.checkpoint.read_text())
    elif a.checkpoint.suffix==".pt":
        spec=torch.load(a.checkpoint,map_location="cpu",weights_only=True).get("config")
        if spec is None:
            spec=json.loads(a.checkpoint.with_name("config.json").read_text())
    else: raise ValueError("A model configuration or a PyTorch checkpoint is required")
    if spec.get("frames") != [410,420]:
        raise ValueError("The two-anchor test requires frames 410 and 420 only")
    with threadpool_limits(2): compare(a.checkpoint,a.loader,a.output,a.device)
