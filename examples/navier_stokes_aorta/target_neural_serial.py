"""Run one native-grid PINN stage at a time with an unchanged-source digest cache."""
import json
from pathlib import Path
import runpy
import subprocess
import sys

REPO=Path(__file__).resolve().parents[2]
MODULE="examples.navier_stokes_aorta."
ROOT=Path("artifacts/target10/neural")
NATIVE=Path("artifacts/target10/native")
PRESS=Path("artifacts/target10/solver/convective_pressure")


def core(module,args):
    subprocess.run([sys.executable,"-u","-m",MODULE+"target_neural_serial","worker",module,
                    *map(str,args)],cwd=REPO,check=True)


def worker(name,args):
    from . import three_frame_prepare as shared
    original=shared.sha
    location=ROOT/"native280_digest_cache.json"
    cache=json.loads(location.read_text()) if location.exists() else {}
    # These manifests already verified the large shared arrays. Reuse their
    # digests only while the named file predates the manifest and still exists.
    for manifest in (ROOT/"mixture390_720_three.json",ROOT/"mixture_three.json",ROOT/"mixture390_720_two.json",ROOT/"mixture_two.json"):
        if not manifest.exists():continue
        mtime=manifest.stat().st_mtime_ns
        for key,digest in json.loads(manifest.read_text())["dependencies"].items():
            if key in cache:continue
            f=REPO/key
            if not f.is_file():continue
            st=f.stat()
            if st.st_size>=16*1024**2 and st.st_mtime_ns<=mtime:
                cache[key]=dict(stamp=[st.st_size,st.st_mtime_ns,st.st_ino],sha256=digest)
    def cached(path):
        p=Path(path).resolve()
        st=p.stat()
        if st.st_size<16*1024**2:return original(p)
        key=p.relative_to(REPO).as_posix()
        stamp=[st.st_size,st.st_mtime_ns,st.st_ino]
        previous=cache.get(key)
        if previous and previous["stamp"]==stamp:return previous["sha256"]
        digest=original(p)
        if p.stat().st_mtime_ns!=st.st_mtime_ns:raise ValueError("File changed while hashing")
        cache[key]=dict(stamp=stamp,sha256=digest)
        tmp=location.with_suffix(".tmp");tmp.write_text(json.dumps(cache,indent=2));tmp.replace(location)
        return digest
    shared.sha=cached
    sys.argv=[name,*args]
    runpy.run_module(MODULE+name,run_name="__main__")


def branch_check(which):
    if which not in ("two","three"):raise ValueError(which)
    d=ROOT/("suite280_"+which)
    d.mkdir(parents=True,exist_ok=True)
    background=NATIVE/("base280_"+which+".json")
    spec=json.loads(background.read_text())
    frames=spec["frames"];seg=[]
    for lo,hi,run in zip(frames[:-1],frames[1:],spec["runs"]):
        archive=d/f"viscous_{lo}_{hi}.npz"
        if not archive.exists():
            print("Building direction",lo,hi,flush=True)
            core("target_neural_native_slopes",[run,archive,"--build",lo,hi,"--sites",32000])
        seg.extend(("--segment",run,archive,"none"))
    tr=d/"training";ckpt=tr/"model_001500.pt"
    if not ckpt.exists():
        retry=["--resume"] if (tr/"resume.pt").exists() else []
        core("target_neural_viscous",[tr,"--frames",which,*seg,"--background",background,
             "--pressure",PRESS/("coarse_"+which+"_v3.json"),"--until",1500,*retry])


def compare():
    from itertools import combinations
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from .interval_select import read_dev
    from .target_anchor import Anchors,OLD
    from .target_neural_viscous import Interval,DirectionalCorrection
    torch.set_num_threads(2);threadpool_limits(2)
    root=ROOT/"suite280_two";out=root/"comparison.json"
    if out.exists():raise FileExistsError(out)
    cfg=json.loads((root/"training/config.json").read_text())
    seg=cfg["segments"][0];anc=Anchors((410,420));run=Interval(seg,anc)
    net=DirectionalCorrection(REPO/seg["archive"],root/"training/model_001500.pt")
    scores={};new={};single={}
    with np.load(ROOT/"suite390_two/proxy_vectors.npz") as z:
        saved={k:z[k] for k in z.files}
    for kind in ("projected","native"):
        x,truth=read_dev(OLD/"data/midpoint",kind,415);d=anc.wall.depths(x)
        if not np.array_equal(x,saved[kind+"_xyz"]):raise ValueError("Different 390 proxy coordinates")
        value=run.base(run.prepare(x,d),4.15)
        fields={"280":value+net(x,d,4.15),"390":saved[kind+"_U"]}
        with np.load(ROOT/f"pair520_720_{kind}.npz") as z:
            if not np.array_equal(x,z["x"]):raise ValueError("Different 520/720 proxy coordinates")
            fields.update({"520":z["fine"]+z["df"],"720":z["coarse"]+z["dc"]})
        y=truth[:,:3]
        def err(v):return float(np.linalg.norm(v-y)/np.linalg.norm(y))
        single[kind]=dict(base=err(value),pinn=err(fields["280"]))
        new[kind+"_xyz"]=x;new[kind+"_base"]=value;new[kind+"_U"]=fields["280"]
        scores[kind]={}
        for count in range(1,5):
            for names in combinations(fields,count):
                scores[kind]["+".join(names)]=err(np.mean([fields[n] for n in names],axis=0))
    ranking=sorted(scores["projected"],key=lambda n:scores["projected"][n]+scores["native"][n])
    np.savez_compressed(root/"proxy_vectors.npz",**new)
    (root/"midpoint.json").write_text(json.dumps(single,indent=2))
    out.write_text(json.dumps(dict(midpoint=scores,ranking=ranking,selected=ranking[0]),indent=2))
    print("280",single,"selected",ranking[0],scores["projected"][ranking[0]],scores["native"][ranking[0]],flush=True)


if __name__=="__main__":
    if sys.argv[1]=="worker":worker(sys.argv[2],sys.argv[3:])
    elif sys.argv[1]=="compare":compare()
    elif sys.argv[1] in ("two","three"):branch_check(sys.argv[1])
    else:raise ValueError("Expected two, three, or compare")
