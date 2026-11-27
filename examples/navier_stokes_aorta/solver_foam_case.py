"""Build and run an independent laminar OpenFOAM forecast from authorized reconstructed anchors."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np

from .inlet_profile import ContinuousInletProfile
from .solver_foam_setup import linux
from .three_frame_prepare import REPO, ROOT


TARGET = REPO / "artifacts/target10"
SOLVER = TARGET / "solver"
SOURCE = ROOT / "inlet_refine"
N_INLET = 2745
N_INTERNAL = 9284083


def header(name, cls="dictionary", fmt="ascii"):
    return (f'FoamFile\n{{\n    version 2.0;\n    format {fmt};\n'
            f'    arch "LSB;label=32;scalar=64";\n    class {cls};\n'
            f'    object {name};\n}}\n')


def dictionary(path, contents):
    path.write_text(header(path.name) + contents + "\n", encoding="ascii")


def boundary_vectors(path, values):
    with path.open("w", encoding="ascii", newline="\n") as stream:
        stream.write(f"{len(values)}\n(\n")
        np.savetxt(stream, values, fmt="(%.15g %.15g %.15g)")
        stream.write(")\n")


def restart_field(folder, anchor, name, class_suffix, dimensions, boundary, face_values=None):
    values = np.load(SOLVER / "foam_init" / f"{name}_{anchor}.npy", mmap_mode="r")
    with (folder / name).open("wb") as out:
        out.write(header(name, "vol" + class_suffix + "Field", "binary").encode())
        element = class_suffix.lower()
        out.write((f"dimensions [{dimensions}];\ninternalField nonuniform List<{element}>\n"
                   f"{len(values)}\n(").encode())
        for start in range(0, len(values), 100000):
            np.asarray(values[start:start+100000], dtype="<f8").tofile(out)
        out.write(b")\n;\nboundaryField\n{\n")
        for token in re.split(r"(@\w+@)",boundary):
            if token.startswith("@"):
                data=np.asarray(face_values[token[1:-1]],dtype="<f8")
                out.write(f"nonuniform List<vector>\n{len(data)}\n(".encode())
                data.tofile(out)
                out.write(b")")
            else:
                out.write(token.encode())
        out.write(b"\n}\n")


def prepare(case, anchor, duration, steps, write, initial_boundary):
    marker = SOLVER / "foam_init" / f"anchors_{anchor}.json"
    if not marker.is_file():
        raise FileNotFoundError(f"Clean restart reconstruction incomplete: {marker}")
    constant, system = case/"constant", case/"system"
    mesh = constant / "polyMesh"
    mesh.mkdir(exist_ok=True, parents=True)
    system.mkdir(exist_ok=True)
    source_mesh = SOURCE/"constant_last/polyMesh"
    for name in ("points","faces","owner","neighbour"):
        if not (mesh/name).exists():
            try:
                os.link(source_mesh/name, mesh/name)
            except OSError:
                shutil.copyfile(source_mesh/name, mesh/name)
    boundary = (source_mesh/"boundary").read_text(encoding="ascii")
    boundary = re.sub(r"type\s+slip;", "type patch;", boundary)
    boundary = re.sub(r"\s*inGroups\s+List<word> 1\(slip\);", "", boundary)
    (mesh/"boundary").write_text(boundary,encoding="ascii")
    dictionary(constant/"turbulenceProperties", "simulationType laminar;")
    dictionary(constant/"transportProperties", "transportModel Newtonian;\nnu [0 2 -1 0 0 0 0] 3.365e-6;")
    shutil.copyfile(SOURCE/"system/fvSolution",system/"fvSolution")
    schemes = (SOURCE/"system/fvSchemes").read_text(encoding="ascii")
    (system/"fvSchemes").write_text(schemes+"\nfluxRequired { default no; p; }\n",encoding="ascii")
    start = anchor / 100
    end = start + duration
    dictionary(system/"controlDict", f"""
application pimpleFoam;
startFrom startTime;
startTime {start:.12g};
stopAt endTime;
endTime {end:.12g};
deltaT {duration/steps:.15g};
writeControl timeStep;
writeInterval {write};
writeFormat binary;
writePrecision 14;
timePrecision 12;
writeCompression off;
runTimeModifiable false;
adjustTimeStep false;
""")
    inlet = constant/"boundaryData/inlet"
    inlet.mkdir(exist_ok=True,parents=True)
    centers = np.load(TARGET/"native/original/fc.npy",mmap_mode="r")[N_INTERNAL:N_INTERNAL+N_INLET]
    boundary_vectors(inlet/"points",centers)
    profile = ContinuousInletProfile(SOURCE/"constant_last/transportProperties")
    times = profile.temporal_np[:,0]
    for t in times[(times>=start-0.02)&(times<=end+0.02)]:
        path = inlet/f"{t:.8g}"
        path.mkdir(exist_ok=True)
        boundary_vectors(path/"U",profile.velocity_np(*centers[:,:2].T,t))
    initial = case / f"{start:.8g}"
    initial.mkdir(exist_ok=True)
    owners=np.load(TARGET/"native/original/owner.npy",mmap_mode="r")
    u0=np.load(SOLVER/"foam_init"/f"U_{anchor}.npy",mmap_mode="r")
    area=np.load(TARGET/"native/original/sf.npy",mmap_mode="r")
    faces={"inlet":profile.velocity_np(*centers[:,:2].T,start)}
    for patch, sl in (("outlet1",slice(9569272,9570832)),("outlet2",slice(9570832,None))):
        projected=u0[owners[sl]]
        faces[patch]=np.where((projected*area[sl]).sum(1)[:,None]>=0,projected,0.)
    boundary_u="""
inlet { type timeVaryingMappedFixedValue; mapMethod nearest; setAverage false; value @inlet@; }
aortaWall { type fixedValue; value uniform (0 0 0); }
outlet1 { type inletOutlet; inletValue uniform (0 0 0); value @outlet1@; }
outlet2 { type inletOutlet; inletValue uniform (0 0 0); value @outlet2@; }
"""
    if initial_boundary=="zero":
        boundary_u=re.sub(r"@\w+@","uniform (0 0 0)",boundary_u)
    restart_field(initial,anchor,"U","Vector","0 1 -1 0 0 0 0",boundary_u,faces)
    restart_field(initial,anchor,"p","Scalar","0 2 -2 0 0 0 0","""
inlet { type zeroGradient; }
aortaWall { type zeroGradient; }
outlet1 { type fixedValue; value uniform 0; }
outlet2 { type fixedValue; value uniform 0; }
""")
    (case/"provenance.json").write_text(json.dumps(dict(anchor=anchor, duration=duration,
        steps=steps, write_interval_steps=write, mesh=str(source_mesh), restart_manifest=str(marker),
        inlet=str(SOURCE/"constant_last/transportProperties"),initial_boundary=initial_boundary),indent=2),encoding="utf8")
    print("Prepared",case,flush=True)


def run(case):
    sysroot=linux(SOLVER/"foam_runtime/root")
    command = ("set -eu; root=$1; caseDir=$2; export WM_PROJECT_DIR=$root/usr/share/openfoam; "
               "export FOAM_ETC=$WM_PROJECT_DIR/etc; export WM_PROJECT=OpenFOAM; "
               "export WM_PROJECT_VERSION=v1912; export FOAM_API=1912; "
               "export LD_LIBRARY_PATH=$root/usr/lib/dummy:$root/usr/lib:$root/usr/lib/x86_64-linux-gnu:"
               "$root/usr/lib/openmpi/lib:$root/usr/lib/x86_64-linux-gnu/openmpi/lib; "
               "exec $root/usr/bin/pimpleFoam -case \"$caseDir\"")
    launcher=case/"launch.sh"
    launcher.write_text("#!/bin/sh\n"+command+"\n",encoding="ascii",newline="\n")
    with (case/"solver.log").open("wb") as log:
        result=subprocess.run(["wsl","-d","Ubuntu","--exec","sh",linux(launcher),sysroot,linux(case)],
                              stdout=log,stderr=subprocess.STDOUT)
    print("OpenFOAM exit", result.returncode,flush=True)
    raise SystemExit(result.returncode)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","run"])
    parser.add_argument("--anchor",type=int,choices=[410,415],default=410)
    parser.add_argument("--duration",type=float,default=0.05)
    parser.add_argument("--steps",type=int,default=53)
    parser.add_argument("--write",type=int,default=4)
    parser.add_argument("--case",type=Path)
    parser.add_argument("--initial-boundary",choices=["zero","field"],default="zero")
    args=parser.parse_args()
    case=args.case or SOLVER/f"foam_case_{args.anchor}"
    if args.action=="prepare":
        prepare(case,args.anchor,args.duration,args.steps,args.write,args.initial_boundary)
    else:
        run(case)
