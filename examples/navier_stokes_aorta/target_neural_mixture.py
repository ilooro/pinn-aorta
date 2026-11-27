"""Combine native-grid viscous PINN velocities with a single fixed pressure gauge."""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .target_anchor import Anchors,OLD
from .target_neural_viscous import Interval,DirectionalCorrection,pressure_model,pressure_features,pressure_values
from .three_frame_prepare import REPO,sha


class CachedAnchors:
    def __init__(self,frames):
        self.data=Anchors(frames);self.frames=self.data.frames;self.wall=self.data.wall
        self.key=None

    def predict(self,x,d):
        key=hashlib.blake2b(np.ascontiguousarray(x),digest_size=12).digest()
        if key!=self.key:
            self.value=self.data.predict(x,d);self.key=key
        return self.value


class Flow(torch.nn.Module):
    def __init__(self,checkpoint):
        super().__init__()
        spec=json.loads(Path(checkpoint).read_text())
        self.anchor=CachedAnchors(spec["frames"]);self.ts=np.array(spec["frames"])/100
        self.p=pressure_model(REPO/spec["pressure"])
        self.components=[]
        for path in spec["networks"]:
            pt=REPO/path;cfg=json.loads(pt.with_name("config.json").read_text())
            if cfg["frames"]!=spec["frames"]:raise ValueError("Velocity frame provenance mismatch")
            parts=[]
            for j,m in enumerate(cfg["segments"]):
                seg=Interval(m,self.anchor);cor=DirectionalCorrection(REPO/m["archive"],pt)
                if (seg.lo,seg.hi)!=(self.ts[j],self.ts[j+1]):raise ValueError("Incorrect slope interval")
                parts.append((seg,cor))
            self.components.append(parts)
        self.cache=OrderedDict()

    def prepare(self,x):
        key=hashlib.blake2b(np.ascontiguousarray(x),digest_size=16).digest()
        if key not in self.cache:
            d=self.anchor.wall.depths(x)
            prep=[]
            for part in self.components:
                prep.append([(s.prepare(x,d),c.slope.spatial(x,d)) for s,c in part])
            self.cache[key]=(d,prep,pressure_features(self.p,x,d))
            if len(self.cache)>36:self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    @torch.inference_mode()
    def forward(self,xyzt):
        x=xyzt[:,:3].detach().cpu().numpy()
        t=xyzt[:,3].detach().cpu().numpy().astype("f8")
        t=np.where(abs(t-np.round(t,2))<3e-7,np.round(t,2),t)
        d,data,ps=self.prepare(x)
        interval=(np.searchsorted(self.ts,t,side="right")-1).clip(0,len(self.ts)-2)
        u=np.zeros((len(x),3),"f8")
        for branch,prep in zip(self.components,data):
            for j,(s,c) in enumerate(branch):
                ids=np.flatnonzero(interval==j)
                if not len(ids):continue
                props,direction=prep[j]
                local=(tuple(v[ids] for v in props[0]),*[v[ids] for v in props[1:]])
                base=s.base(local,t[ids])
                phase=np.clip((t[ids]-s.lo)/(s.hi-s.lo),0.,1.)
                gain=c.net(*(torch.tensor(v,dtype=torch.float32) for v in (x[ids],d[ids],phase))).numpy()
                u[ids]+=(base+gain*direction[ids]*(4*phase*(1-phase))[:,None])/len(self.components)
        p=pressure_values(self.p,ps,t)
        return torch.as_tensor(np.column_stack((u,p)),device=xyzt.device,dtype=xyzt.dtype)


def load_model(checkpoint,device="cpu"):
    return Flow(checkpoint).eval()


def make(networks,pressure,out):
    files=[REPO/pressure]
    configs=[]
    for n in networks:
        path=REPO/n
        cfg=json.loads(path.with_name("config.json").read_text())
        configs.append(cfg);files.extend((path,path.with_name("config.json")))
        for m in cfg["segments"]:
            tr=REPO/m["run"];files.extend(tr/n for n in ("fields.npy","times.npy","sites.npz","config.json"))
            files.append(REPO/m["archive"])
            if not m.get("background"):files.append(REPO/m["calibration"])
    frames=configs[0]["frames"]
    if any(c["frames"]!=frames for c in configs):raise ValueError("Different frame sets")
    for f in frames:files.append(OLD/f"dense/native_{f}.npz")
    if Path(pressure).suffix==".json":
        pg=json.loads((REPO/pressure).read_text())
        if pg["frames"]!=frames:raise ValueError("Different pressure frames")
        files.extend(REPO/f for f in pg["components"])
    files.append(OLD/"data/geometry.npz")
    modules=("target_neural_mixture.py","target_neural_viscous.py","target_neural_native_slopes.py",
             "target_native_model.py","target_native_calibration.py","target_wall_shift.py","target_anchor.py",
             "target_pressure.py","solver_pressure_pack.py","solver_internal_pressure.py","interval_dense_spatial.py",
             "efficient_reduced.py")
    files.extend(Path(__file__).with_name(m) for m in modules)
    def rel(path):return Path(path).resolve().relative_to(REPO).as_posix()
    manifest=dict(frames=frames,networks=[rel(n) for n in networks],pressure=rel(pressure),
                  combination="Arithmetic mean of physical velocities; one shared physical outlet-zero pressure",
                  dependencies={rel(p):sha(p) for p in sorted(set(files))})
    with out.open("x") as f:json.dump(manifest,f,indent=2)


def check(model,out):
    from .interval_select import collect
    bundle="two" if len(model.ts)==2 else "three"
    periods=[("known",bundle,model.anchor.frames)]
    if bundle=="two":periods.append(("proxy","midpoint",[415]))
    result={}
    for tag,d,fs in periods:
        _,ms=collect(model,OLD/("data/"+d),fs,"cpu")
        result[tag]={k:{f:float(v[f+"_relative_l2"]) for f in ("U","p")} for k,v in ms.items()}
    with out.open("x") as f:json.dump(result,f,indent=2)
    print(result,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest="action",required=True)
    m=s.add_parser("make");m.add_argument("--networks",nargs="+",type=Path,required=True)
    m.add_argument("--pressure",type=Path,required=True);m.add_argument("--out",type=Path,required=True)
    c=s.add_parser("check");c.add_argument("model",type=Path);c.add_argument("out",type=Path)
    a=p.parse_args();torch.set_num_threads(2)
    with threadpool_limits(limits=2),torch.inference_mode():
        if a.action=="make":make(a.networks,a.pressure,a.out)
        else:check(load_model(a.model),a.out)
