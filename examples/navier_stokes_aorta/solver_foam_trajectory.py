"""Export native OpenFOAM predictions to the existing wall-aware trajectory interpolator."""
import argparse
import json
from pathlib import Path
import re
import time

import numpy as np

from .efficient_reduced import Wall
from .target_anchor import OLD
from .target_native_model import Trajectory
from .three_frame_prepare import REPO


SOLVER = REPO/"artifacts/target10/solver"


def volume_field(path, width):
    with path.open("rb") as stream:
        head=stream.read(8192)
        pattern=rb"internalField\s+nonuniform\s+List<\w+>\s+(\d+)\s*\("
        match=re.search(pattern,head)
        if not match or not re.search(rb'arch\s+"LSB;label=32;scalar=64"',head[:match.start()]):
            raise ValueError(f"Unexpected native field format {path}")
        count=int(match[1])
        offset=match.end()
        stream.seek(offset+count*width*8)
        if stream.read(1) != b")":
            raise ValueError(f"Unexpected binary delimiters {path}")
    return np.memmap(path,dtype="<f8",mode="r",offset=offset,shape=(count,width))


def prepare_sites(path, sample):
    centers=np.load(REPO/"artifacts/target10/native/original/cc.npy",mmap_mode="r")
    rng=np.random.default_rng(2026111908)
    indices=(np.sort(rng.choice(len(centers),size=sample,replace=False)).astype("i4")
             if sample < len(centers) else np.arange(len(centers),dtype="i4"))
    xyz=centers[indices]
    with np.load(OLD/"data/geometry.npz") as geometry:
        faces=geometry["wall_faces"]
        wall=Wall(geometry["wall_vertices"],np.column_stack((np.full(len(faces),3),faces)).ravel())
    depth=np.empty(len(xyz),"f4")
    for first in range(0,len(xyz),30000):
        depth[first:first+30000]=wall.depths(xyz[first:first+30000])
    np.savez(path,xyz=xyz,depth=depth,cell_id=indices)


def cell_addresses(path):
    with path.open("rb") as stream:
        head=stream.read(8192)
        match=re.search(rb"(?m)^\s*(\d+)\s*\(",head)
        if not match or not re.search(rb"format\s+binary;",head[:match.start()]):
            raise ValueError(f"Unexpected native cell address format {path}")
    return np.memmap(path,dtype="<i4",mode="r",offset=match.end(),shape=(int(match[1]),))


def export(case, directory, sample):
    start=time.perf_counter()
    directory.mkdir(parents=True,exist_ok=True)
    provenance=json.loads((case/"provenance.json").read_text(encoding="utf8"))
    final_time=provenance["anchor"]/100+provenance["duration"]
    processors=sorted(case.glob("processor[0-9]*"),key=lambda p:int(p.name[9:]))
    time_root=processors[0] if processors else case
    def numeric_folders(base):
        return {float(p.name):p for p in base.iterdir() if p.is_dir() and re.fullmatch(r"\d+(?:\.\d+)?",p.name)}
    folders=numeric_folders(case)
    parallel=numeric_folders(time_root) if processors else {}
    folders.update(parallel)
    times=sorted(folders.items())
    if not np.isclose(times[-1][0],final_time,rtol=0,atol=1e-8):
        raise RuntimeError(f"Incomplete native forecast ends at {times[-1][0]}")
    sites=directory/"sites.npz"
    if not sites.exists(): prepare_sites(sites,sample)
    with np.load(sites) as file: indices=file["cell_id"]
    field=np.lib.format.open_memmap(directory/"fields.npy",mode="w+",dtype="f4",shape=(len(times),len(indices),4))
    for j,(t,folder) in enumerate(times):
        if t in parallel: continue
        field[j,:,:3]=volume_field(folder/"U",3)[indices]
        field[j,:,3]=volume_field(folder/"p",1)[indices,0]
    if processors:
        points=len(np.load(REPO/"artifacts/target10/native/original/cc.npy",mmap_mode="r"))
        output_idx=np.full(points,-1,"i4");output_idx[indices]=np.arange(len(indices),dtype="i4")
        assigned=np.zeros(len(indices),bool)
        for processor in processors:
            address=cell_addresses(processor/"constant/polyMesh/cellProcAddressing")
            slot=output_idx[address]; local=np.flatnonzero(slot>=0); target=slot[local]
            if assigned[target].any(): raise RuntimeError("Overlapping MPI cell maps")
            assigned[target]=True
            for j,(t,folder) in enumerate(times):
                if t not in parallel: continue
                local_time=processor/folder.name
                field[j,target,:3]=volume_field(local_time/"U",3)[local]
                field[j,target,3]=volume_field(local_time/"p",1)[local,0]
        if not assigned.all(): raise RuntimeError("Incomplete MPI cell maps")
    field.flush()
    np.save(directory/"times.npy",np.array([t for t,_ in times]))
    (directory/"independent_forecast.json").write_text(json.dumps(dict(case=str(case),
        sample=int(len(indices)),seed=2026111908,seconds=time.perf_counter()-start,
        input_anchor=provenance["anchor"]),indent=2),encoding="utf8")
    print("Exported", directory,flush=True)


def validate(directory):
    trajectory=Trajectory(directory)
    result={}
    with np.load(OLD/"data/geometry.npz") as geometry:
        faces=geometry["wall_faces"]
        wall=Wall(geometry["wall_vertices"],np.column_stack((np.full(len(faces),3),faces)).ravel())
    for kind in ("projected","native"):
        with np.load(OLD/f"data/midpoint/dev_{kind}_415.npz") as data:
            x=data["xyz"]; y=np.column_stack((data["U"],data["p"]))
        depth=wall.depths(x)
        w=trajectory.weights(x,depth)
        prediction=trajectory.at(w,4.15)
        result[kind]={col:float(np.linalg.norm((prediction-y)[:,ix])/np.linalg.norm(y[:,ix]))
                      for col,ix in (("velocity",slice(0,3)),("pressure",3))}
        if kind=="native":
            bins=np.array([10,25,50,100,200,500])*1e-6
            for lo,hi in zip(bins[:-1],bins[1:]):
                take=(depth>=lo)&(depth<hi)
                if take.any():
                    result[kind][f"velocity_{lo*1e6:.0f}_{hi*1e6:.0f}um"]=float(
                        np.linalg.norm((prediction-y)[take,:3])/np.linalg.norm(y[take,:3]))
        with np.load(OLD/f"data/two/dev_{kind}_410.npz") as data:
            xin=data["xyz"];yin=np.column_stack((data["U"],data["p"]))
        wi=w if np.array_equal(xin,x) else trajectory.weights(xin,wall.depths(xin))
        restart=trajectory.at(wi,4.1)
        result[kind]["restart_410_velocity"]=float(np.linalg.norm((restart-yin)[:,:3])/np.linalg.norm(yin[:,:3]))
        result[kind]["restart_410_pressure"]=float(np.linalg.norm((restart-yin)[:,3])/np.linalg.norm(yin[:,3]))
    (directory/"forecast_development_415.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor",type=int,choices=(410,415),default=410)
    parser.add_argument("--sample",type=int,default=1000000)
    parser.add_argument("--sites-only",action="store_true")
    parser.add_argument("--validate",action="store_true")
    args=parser.parse_args()
    path=SOLVER/f"foam_trajectory_{args.anchor}"
    if args.sites_only:
        path.mkdir(parents=True,exist_ok=True)
        prepare_sites(path/"sites.npz",args.sample)
    else:
        export(SOLVER/f"foam_case_{args.anchor}",path,args.sample)
        if args.validate:
            if args.anchor!=410: raise ValueError("A midpoint forecast must start before 4.15 s")
            validate(path)
