"""Evaluation-only breakdown of velocity errors along the aorta."""
import argparse
import csv
import importlib
from pathlib import Path

import numpy as np
import torch

from .. import neural10_eval as ev
from ..neural10_data import read_json, sha, verify


def evaluate(a):
    protocol = ev.checked_protocol()
    verify(a.checkpoint,read_json(a.checkpoint.with_name("freeze.json"))["model_sha256"])
    if any(f not in protocol["hidden_frame_ids"] for f in a.frames):
        raise ValueError("This diagnostic expects registered development frames")
    a.out.mkdir(parents=True,exist_ok=False)
    edges = [-float("inf"),-.100,-.092,-.065,-.055,-.047,float("inf")]
    ev.write_json(a.out/"freeze.json",dict(model_sha256=sha(a.checkpoint),protocol_sha256=sha(ev.PROTOCOL),
        script_sha256=sha(Path(__file__)),frames=a.frames,finite_z_edges_m=edges[1:-1],loader=a.loader))
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    module, name = a.loader.split(":")
    model = getattr(importlib.import_module(module),name)(a.checkpoint,a.device).eval()
    geometry,regions,wall = (ev.load_npz(p) for p in (ev.GEOMETRY,ev.REGIONS,ev.WALL))
    xyz = {"native_lumen":geometry["sites"],"projected_test":regions["projected_xyz"],"native_wall":wall["points"]}
    split = torch.load(ev.SPLIT,map_location="cpu",weights_only=True)
    points=xyz["native_lumen"]
    rows = []
    for f in a.frames:
        truth=ev.reference(f,xyz,split,geometry,regions,wall,ev.EVAL_CACHE/sha(ev.PROTOCOL))["native_lumen"].astype("f8")
        pred=ev.ev.predict(model,points,f/100,a.device,2048)
        vector_error=(pred[:,:3]-truth[:,:3])**2
        errors=vector_error.sum(axis=1)
        signal=np.sum(truth[:,:3]**2,axis=1)
        speed_error=(np.linalg.norm(pred[:,:3].astype('f8'),axis=1)-np.sqrt(signal))**2
        for lo,hi in zip(edges,edges[1:]):
            mask=(points[:,2]>=lo)&(points[:,2]<hi)
            se=errors[mask].sum()
            # |u-v|² = (|u|-|v|)² + 2(|u||v|-u·v), including stagnant sites.
            rows.append(dict(frame_id=f,z_lo_m=lo,z_hi_m=hi,n=int(mask.sum()),
                U_pct=100*np.sqrt(se/signal[mask].sum()),share_total_U_SSE_pct=100*se/errors.sum(),
                contribution_to_squared_global_pct=10000*se/signal.sum(),
                speed_magnitude_share_global_error_pct=100*speed_error[mask].sum()/errors.sum(),
                direction_share_global_error_pct=100*(se-speed_error[mask].sum())/errors.sum(),
                z_component_share_global_error_pct=100*vector_error[mask,2].sum()/errors.sum()))
    with (a.out/"by_region.csv").open("x",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--loader",default="examples.navier_stokes_aorta.neural_pinn.eval_geometry:load_model")
    p.add_argument("--frames",nargs="+",type=int,default=[412,418])
    p.add_argument("--device",default="cpu")
    evaluate(p.parse_args())
