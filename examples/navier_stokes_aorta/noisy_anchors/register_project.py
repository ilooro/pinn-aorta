"""Regularize just the change from a frozen background to its registered trajectory."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from ..neural10_data import read_json, sha, verify, write_json
from ..neural10_model import load_model
from .solenoidal import basis, solve
from .train import GEOMETRY_HASHES, SLOPE_GEOM, guard_reads


def run(a):
    start=perf_counter()
    a.out.mkdir(parents=True,exist_ok=False)
    paths=(a.registered,a.background)
    info=[p.with_name("freeze.json") for p in paths]
    reads=guard_reads([*paths,*info,SLOPE_GEOM],a.out)
    reg,base=[read_json(p) for p in info]
    for p,record in zip(paths,(reg,base)):
        verify(p,record["model_sha256"])
    if reg["source_sha256"]!=base["model_sha256"] or reg["noisy_manifest_sha256"]!=base["noisy_manifest_sha256"]:
        raise ValueError("Expected registration against exactly the supplied noisy background")
    verify(SLOPE_GEOM,GEOMETRY_HASHES[SLOPE_GEOM])
    cfg=dict(options={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},
             registered_sha256=reg["model_sha256"],background_sha256=base["model_sha256"],
             noisy_manifest_sha256=base["noisy_manifest_sha256"],geometry_sha256=GEOMETRY_HASHES[SLOPE_GEOM],
             source_sha256=sha(Path(__file__)), solver_sha256=sha(Path(__file__).with_name("solenoidal.py")))
    write_json(a.out/"config.json",cfg)
    torch.set_num_threads(2)
    net=load_model(a.background,"cpu")
    moved=load_model(a.registered,"cpu")
    if not torch.equal(net.coefficients,moved.coefficients) or net.config!=moved.config:
        raise ValueError("Registration must change only the background velocity time modes")
    delta=(moved.bubbles.detach()-net.bubbles.detach()).numpy()
    if np.any(delta[...,3]):
        raise ValueError("The registration correction changed pressure")
    del moved
    with np.load(SLOPE_GEOM,allow_pickle=False) as inputs:
        x,h=inputs["xyz"],inputs["h"]
    mass=basis(net,x)
    grad=[]
    for axis in range(3):
        offset=np.zeros_like(x)
        offset[:,axis]=h
        grad.append(sparse.diags(.5/h)@(basis(net,x+offset)-basis(net,x-offset)))
    ids=np.unique(np.concatenate([m.indices for m in (mass,*grad)]))
    mass=mass[:,ids].tocsr()
    grad=[g[:,ids].tocsr() for g in grad]
    correction,before,after=solve(mass,grad,delta[ids,:,:3],a.divergence_mm/1000,
                                  a.smoothness_mm/1000,a.ridge,a.steps)
    if not np.isfinite(correction).all():
        raise ValueError("Nonfinite projected change")
    with torch.no_grad():
        net.bubbles[torch.from_numpy(ids.astype("i8")),:,:3]+=a.gain*torch.from_numpy(correction)
    net.save(a.out/"model.pt")
    write_json(a.out/"freeze.json",dict(stage="registered_noisy_slopes",model_sha256=sha(a.out/"model.pt"),
               config_sha256=sha(a.out/"config.json"),source_sha256=reg["model_sha256"],
               background_sha256=base["model_sha256"],noisy_manifest_sha256=base["noisy_manifest_sha256"],
               delta_div_rms_before=before,delta_div_rms_after=after,elapsed_s=perf_counter()-start,
               numerical_files_read=sorted(reads)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("registered",type=Path)
    p.add_argument("background",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--divergence-mm",type=float,default=8.)
    p.add_argument("--smoothness-mm",type=float,default=.8)
    p.add_argument("--ridge",type=float,default=.001)
    p.add_argument("--steps",type=int,default=95)
    p.add_argument("--gain",type=float,default=1.)
    with threadpool_limits(1):
        run(p.parse_args())
