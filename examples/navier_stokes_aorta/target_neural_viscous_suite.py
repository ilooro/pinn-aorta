"""Reproduce one pre-specified viscous PINN experiment on a native CFD trajectory."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .three_frame_prepare import REPO


def run(module,*args):
    subprocess.run([sys.executable,"-u","-m","examples.navier_stokes_aorta."+module,
                    *map(str,args)],cwd=REPO,check=True)


def suite(background,pressure,out):
    bg=json.loads(background.read_text())
    frames=bg["frames"]
    if frames not in ([410,420],[410,415,420]): raise ValueError("Require a permitted frame set")
    out.mkdir(parents=True,exist_ok=True)
    segments=[]
    for start,end,trajectory in zip(frames[:-1],frames[1:],bg["runs"]):
        archive=out/f"viscous_{start}_{end}.npz"
        if not archive.exists():
            run("target_neural_native_slopes",trajectory,archive,"--build",start,end,"--sites",32000)
        segments.extend(("--segment",trajectory,archive,"none"))
    root=out/"training"
    flag="two" if len(frames)==2 else "three"
    ckpt=root/"model_001500.pt"
    if not ckpt.exists():
        extra=["--resume"] if (root/"resume.pt").exists() else []
        run("target_neural_viscous",root,"--frames",flag,*segments,"--background",background,
            "--pressure",pressure,"--sites",1024,"--draws",5,"--seed",301119,"--until",1500,*extra)
    if flag=="two" and not (out/"midpoint.json").exists():
        run("target_neural_viscous",root,"--check",ckpt,out/"midpoint.json")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for v in ("background","pressure","output"):p.add_argument(v,type=Path)
    a=p.parse_args();suite(a.background,a.pressure,a.output)
