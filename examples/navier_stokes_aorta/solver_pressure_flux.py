"""Check boundary fluxes of the auxiliary mass-mobility projection at its own saved times."""
import argparse
import json
from pathlib import Path

import numpy as np

from .inlet_profile import ContinuousInletProfile
from .solver_pressure_pack import TARGET
from .target_pressure import INLET
from .three_frame_prepare import REPO


def inspect(run):
    config=json.loads((run/"config.json").read_text())
    if not config["adjoint"] or config.get("mobility")!=1:
        raise ValueError("This audit reconstructs the constant-mobility adjoint flux only")
    m=np.load(REPO/config["mesh"])
    p=m["boundary_patch"];sf=m["boundary_sf"];cell=m["boundary_owner"]
    ba=np.linalg.norm(sf,axis=1);bn=sf/ba[:,None]
    offset=m["boundary_fc"]-m["cc"][cell]
    height=np.maximum(abs((offset*bn).sum(1)),.06*np.linalg.norm(offset,axis=1))
    conductance=ba/np.maximum(height,2e-6)
    dt=(config["end"]-config["first"])/100/config["steps"]
    times=np.load(run/"times.npy");field=np.load(run/"fields.npy",mmap_mode="r")
    profile=ContinuousInletProfile(INLET);bc=m["boundary_fc"][p==0]
    results=[]
    # Report the solver's own off-grid times. The measured restart field has
    # not yet gone through the pressure projection and is excluded here.
    for j in np.linspace(1,len(times)-1,7,dtype=int):
        t=float(times[j])
        prescribed=profile.velocity_np(bc[:,0],bc[:,1],t)
        qin=-np.sum(prescribed*sf[p==0])
        out=p>=2;ids=cell[out]
        u=field[j,ids,:3];pressure=field[j,ids,3]
        flux=np.sum(u*sf[out],axis=1)+.08*conductance[out]*dt*pressure
        q1=float(flux[p[out]==2].sum());q2=float(flux[p[out]==3].sum())
        results.append(dict(time_s=t,inward_m3_s=float(qin),outlet1_outward_m3_s=q1,
                            outlet2_outward_m3_s=q2,imbalance_m3_s=q1+q2-qin))
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs",type=Path,nargs="+",required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps({str(run):inspect(run) for run in args.runs},indent=2),encoding="utf8")
