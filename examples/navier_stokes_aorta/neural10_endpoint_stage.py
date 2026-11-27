"""Run the winner's endpoint-diagnostic physics stages with a workspace input allowlist."""
import argparse
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter

import torch

from .neural10_data import ROOT, SOURCE, sha, write_json


def run(stage,start,out,matched_clock=False):
    modules = {"slopes":"neural10_slopes","jet":"neural10_slabs"}
    flags = {
        "slopes":"--device cuda --h .0006 --spacing .0016 --limit 40 --gain .72 --ridge .12 --seed 201145 --sites 24000 --iterations 35",
        "jet":"--jet --zlo -.10 --zhi -.047 --device cuda --pressure lagged_diameter --bulk 14000 --native 38000 --layer 2000 --slabs 12 --steps 400 --seed 201135 --spacing .00135 --h .00055 --mom-scale 10 --div-scale 15 --div-weight .8 --reg .01 --u-scale .15 --p-scale .04 --bc .12 --lr .003",
    }
    if out.exists():
        raise FileExistsError(out)
    module = __package__+"."+modules[stage]
    allowed = {start.resolve(),SOURCE/"data/geometry.npz",SOURCE/"dense/spatial_ids.npz",
               ROOT/"plots/source_dense_4.10_4.20/inner/source_4.10.vtu"}
    reads = set()
    def guard(event,args):
        if event != "open" or not isinstance(args[0],(str,bytes,Path)):
            return
        path=Path(os.fsdecode(args[0])).resolve()
        if args[2] & (os.O_WRONLY | os.O_RDWR) or not path.is_relative_to(ROOT):
            return
        if path.suffix in {".py",".pyc",".pyd",".dll"}:
            return
        if path not in allowed:
            raise PermissionError(f"Endpoint physics stage attempted an undeclared data read: {path}")
        reads.add(str(path.relative_to(ROOT)))
    sys.addaudithook(guard)
    before=torch.load(start,weights_only=True,map_location="cpu")
    if before["config"]["frames"] != [410,420]:
        raise ValueError("Endpoint stage requires an independently fitted two-frame checkpoint")
    del before
    options=flags[stage].split()
    if matched_clock:
        if stage!="jet":
            raise ValueError("The matched-clock switch applies only to the temporal jet stage")
        options[options.index("--slabs")+1]="24"
        options[options.index("--steps")+1]="800"
    sys.argv=[module,str(start),str(out),*options]
    tic=perf_counter()
    runpy.run_module(module,run_name="__main__")
    report=dict(stage=stage,frames=[410,420],command=sys.argv,
                seconds=perf_counter()-tic,workspace_data_files_read_python=sorted(reads),
                declared_workspace_inputs=sorted(str(p.relative_to(ROOT)) for p in allowed),
                vtk_geometry={"frame_id":410,"arrays":[],"reader":"neural10_stencil.validate_stencils"},
                start_sha256=sha(start),module_sha256=sha(Path(__file__).with_name(modules[stage]+".py")))
    allowed.add((out/"model.pt").resolve())
    report["checkpoint_sha256"]=sha(out/"model.pt")
    write_json(out/"endpoint_stage_audit.json",report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("slopes","jet"))
    p.add_argument("start",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--matched-clock",action="store_true",help="24 cells and 800 steps over the full endpoint interval")
    a=p.parse_args()
    run(a.stage,a.start,a.out,a.matched_clock)
