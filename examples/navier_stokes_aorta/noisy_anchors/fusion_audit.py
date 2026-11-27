"""Compare a distilled jet with its two-network spatial blend on field-free geometry."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ..neural10_data import read_json, sha, verify, write_json
from ..neural_mlp_jet import load_model
from .train import SLOPE_GEOM, JET_GEOM, GEOMETRY_HASHES


def run(a):
    torch.set_num_threads(2)
    p = a.fused
    record = read_json(p.parent/"config.json")
    verify(p, read_json(p.parent/"freeze.json")["model_sha256"])
    sources = [Path(s) for s in record["sources"]]
    for s,digest in zip(sources,record["parent_model_sha256"]):
        verify(s,digest)
    with_sol = [load_model(s,"cpu").eval() for s in [*sources,p]]
    whole,local,distilled = with_sol
    rng = np.random.default_rng(20261128)
    xyz = []
    for arc in (JET_GEOM,SLOPE_GEOM):
        verify(arc, GEOMETRY_HASHES[arc])
        with np.load(arc, allow_pickle=False) as geom:
            points = geom["xyz"]
        xyz.append(points[rng.choice(len(points),a.points//2,replace=False)])
    coords = torch.from_numpy(np.vstack(xyz))
    bounds = whole.temporal.anchors.numpy()
    k = whole.config["slabs"]
    times = np.concatenate([np.linspace(lo,hi,k+1)[1:-1] for lo,hi in zip(bounds,bounds[1:])])
    stats = {s:np.zeros((3,4),dtype="f8") for s in ("all","core","transition","outer")}
    n = {s:0 for s in stats}
    with torch.inference_mode():
        for x in coords.split(128):
            f = whole.encode(x)
            local_f = dict(f)
            z = x[:,2]
            g = ((z-local.config["zlo"])/.008).clamp(0,1)*((local.config["zhi"]-z)/.008).clamp(0,1)
            g = g.square()*(3-2*g)
            local_f["envelope"] = g
            masks = [torch.ones(len(x),dtype=torch.bool), g>.95, (g>.05)&(g<=.95), g<=.05]
            for tt in times:
                t = torch.full((len(x),), float(tt), dtype=torch.float64)
                whole.jet_enabled = False
                base = whole.decode(f,t)
                whole.jet_enabled = True
                outer = whole.decode(f,t)
                inner = local.decode(local_f,t)
                expected = inner+(1-g[:,None])*(outer-base)
                pred = distilled.decode(f,t)
                for (key,values),mask in zip(stats.items(),masks):
                    for j,v in enumerate((pred-expected,expected,expected-base)):
                        values[j] += v[mask].double().square().sum(0).numpy()
                    n[key] += int(mask.sum())
    result = {}
    for key,(error,field,jet) in stats.items():
        select = lambda v: np.array([v[:3].sum(),v[3]])
        result[key] = dict(samples=n[key], U_p_error_pct_of_full_field=(100*np.sqrt(select(error)/select(field))).tolist(),
            U_p_error_pct_of_jet_correction=(100*np.sqrt(select(error)/select(jet))).tolist())
    write_json(p.parent/"fusion_field_audit.json",dict(geometry_only=True,n_spatial=len(coords),times_s=times.tolist(),
        seed=20261128,fused_sha256=sha(p),intended_blend="local field + (1 - local envelope) * full jet correction",regions=result))
    print(result)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--fused",type=Path,required=True)
    cli.add_argument("--points",type=int,default=1024)
    run(cli.parse_args())
