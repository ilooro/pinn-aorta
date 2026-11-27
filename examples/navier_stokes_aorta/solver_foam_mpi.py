"""Run staged OpenFOAM on local WSL MPI ranks without system package installation."""
import argparse
import re
import shutil
import subprocess
from pathlib import Path


REPO=Path(__file__).resolve().parents[2]
SOLVER=REPO/"artifacts/target10/solver"


def linux(path):
    path=Path(path).resolve()
    return "/mnt/"+path.drive[0].lower()+"/"+path.as_posix()[3:]


def launch(case, stage, ranks, restart):
    if stage=="restart":
        if not restart or not re.fullmatch(r"4\.1\d+",restart) or not (case/restart/"uniform/time").is_file():
            raise ValueError("Specify a completed native off-grid checkpoint")
        reference=SOLVER/"foam_case_415"
        for j in range(ranks):
            source=reference/f"processor{j}/constant"
            destination=case/f"processor{j}/constant"
            shutil.copytree(source,destination,dirs_exist_ok=True)
        shutil.copyfile(reference/"system/decomposeParDict",case/"system/decomposeParDict")
    if stage=="resume":
        if not restart or not re.fullmatch(r"4\.1\d+",restart):
            raise ValueError("Pass the decomposed off-grid restart time")
        for j in range(ranks):
            for field in ("U","p","phi"):
                if not (case/f"processor{j}"/restart/field).is_file():
                    raise ValueError(f"Incomplete MPI checkpoint: rank {j}, {field}")
        listing=subprocess.check_output(["wsl","-d","Ubuntu","--exec","ps","-C","pimpleFoam",
                                          "-o","pid=,args="],text=True)
        expected=linux(SOLVER/"foam_runtime/root")+"/usr/bin/pimpleFoam -case "+linux(case)
        matches=[line.strip().split(maxsplit=1)[0] for line in listing.splitlines()
                 if line.strip().split(maxsplit=1)[1]==expected]
        if len(matches)!=1:
            raise ValueError(f"Cannot identify a unique serial forecast for {case}")
        subprocess.run(["wsl","-d","Ubuntu","--exec","kill","-TERM",matches[0]],check=True)
        control=case/"system/controlDict"
        text=control.read_text()
        text=text.replace("startFrom startTime;","startFrom latestTime;")
        text=re.sub(r"startTime (4\.\d+);",f"startTime {restart};",text)
        control.write_text(text,encoding="ascii",newline="\n")
        stage="solve"
    if stage=="decompose":
        text=("FoamFile { version 2.0; format ascii; class dictionary; object decomposeParDict; }\n"
              f"numberOfSubdomains {ranks};\nmethod simple;\nsimpleCoeffs {{ n (1 1 {ranks}); delta 0.001; }}\n")
        (case/"system/decomposeParDict").write_text(text,encoding="ascii",newline="\n")
    script="""#!/bin/sh
set -eu
root="$1"
caseDir="$2"
n="$3"
export WM_PROJECT_DIR="$root/usr/share/openfoam"
export FOAM_ETC="$WM_PROJECT_DIR/etc"
export WM_PROJECT=OpenFOAM WM_PROJECT_VERSION=v1912 FOAM_API=1912
export PATH="$root/usr/bin:$PATH"
export LD_LIBRARY_PATH="$root/usr/lib:$root/usr/lib/x86_64-linux-gnu:$root/usr/lib/x86_64-linux-gnu/openmpi/lib:$root/usr/lib/x86_64-linux-gnu/pmix2/lib"
export OPAL_PREFIX="$root/usr"
export OMPI_MCA_mca_base_component_path="$root/usr/lib/x86_64-linux-gnu/openmpi/lib/openmpi3"
export PMIX_MCA_mca_base_component_path="$root/usr/lib/x86_64-linux-gnu/pmix2/lib/pmix"
export OMPI_MCA_btl=self,vader
export OMPI_MCA_rmaps_base_oversubscribe=1
"""
    commands=dict(smoke='exec mpirun.openmpi --bind-to none -np "$n" hostname',
        decompose='export LD_LIBRARY_PATH="$root/usr/lib/dummy:$LD_LIBRARY_PATH"\nexec decomposePar -case "$caseDir"',
        restart='export LD_LIBRARY_PATH="$root/usr/lib/dummy:$LD_LIBRARY_PATH"\nexec decomposePar -fields -case "$caseDir" -time "$4"',
        solve='exec mpirun.openmpi --bind-to none -np "$n" pimpleFoam -parallel -case "$caseDir"')
    launcher=case/f"{stage}.sh"
    launcher.write_text(script+commands[stage]+"\n",encoding="ascii",newline="\n")
    with (case/f"{stage}.log").open("wb") as output:
        result=subprocess.run(["wsl","-d","Ubuntu","--exec","sh",linux(launcher),linux(SOLVER/"foam_runtime/root"),
                               linux(case),str(ranks),restart or ""],stdout=output,stderr=subprocess.STDOUT)
    raise SystemExit(result.returncode)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["smoke","decompose","restart","resume","solve"])
    parser.add_argument("--anchor",type=int,choices=[410,415],default=415)
    parser.add_argument("--ranks",type=int,default=3)
    parser.add_argument("--restart")
    args=parser.parse_args()
    launch(SOLVER/f"foam_case_{args.anchor}",args.stage,args.ranks,args.restart)
