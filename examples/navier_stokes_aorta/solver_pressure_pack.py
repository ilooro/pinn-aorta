"""Freeze and evaluate the anchored numerical pressure head using local frame-scoped inputs."""
import argparse
from collections import OrderedDict
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .efficient_reduced import Wall
from .inlet_profile import ContinuousInletProfile
from .solver_internal_pressure import Reconstruction, TARGET
from .target_anchor import OLD
from .target_pressure import INLET
from .three_frame_prepare import DATA, NATIVE, REPO, read_mesh, sha


def relative(path):
    return Path(path).resolve().relative_to(REPO).as_posix()


def snapshot(path):
    file=TARGET/"solver/convective_pressure/sources"/(sha(path)+".py")
    file.parent.mkdir(parents=True,exist_ok=True)
    if not file.exists(): file.write_bytes(path.read_bytes())
    if sha(file)!=sha(path): raise ValueError("Source changed during freeze")
    return file


def frozen_source(path):
    file=REPO/path
    spec=importlib.util.spec_from_file_location(__package__+"._frozen_"+file.stem,file)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def cap_geometry():
    path=TARGET/"solver/convective_pressure/cap_boundaries.npz"
    if path.is_file():return path
    data={}
    for j,cap in enumerate(("outlet1","outlet2")):
        surface=read_mesh(NATIVE/cap/"source_4.10.vtp").clean().triangulate()
        data[f"vertices{j}"]=np.asarray(surface.points)
        data[f"faces{j}"]=surface.faces
        points=np.asarray(read_mesh(DATA/"outlet"/f"{cap}_sobol.vtp").points,dtype=float)
        center=points.mean(0);delta=points-center
        normal=np.linalg.svd(delta,full_matrices=False)[2][-1]
        if np.max(abs(delta@normal))>1e-8: raise ValueError("Boundary collocation plane is not planar")
        data[f"plane{j}"]=np.r_[center,normal,np.linalg.norm(delta,axis=1).max()]
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,**data)
    return path


class CapFactor:
    def __init__(self,path,spacing):
        self.spacing=spacing;self.caps=[]
        with np.load(path) as z:
            for j in range(2):
                self.caps.append((Wall(z[f"vertices{j}"],z[f"faces{j}"]),z[f"plane{j}"]))

    def __call__(self,x):
        factor=np.ones(len(x))
        for wall,plane in self.caps:
            delta=x-plane[:3]
            near=np.linalg.norm(delta,axis=1)<=plane[-1]+2*self.spacing
            if not near.any(): continue
            distance=wall.depths(x[near])
            plane_dist=abs(delta[near]@plane[3:6])
            radius=np.sqrt(np.maximum(0,np.sum(delta[near]**2,axis=1)-plane_dist**2))
            disk=radius<=plane[-1]+1e-7
            distance[disk]=np.minimum(distance[disk],plane_dist[disk])
            # Single-precision mesh coordinates have ~15 nm resolution at z = -0.14 m.
            s=np.clip((distance-2e-8)/(.5*self.spacing),0,1)
            factor[near]=np.minimum(factor[near],s*(2-s))
        return factor


def pack(runs,frames,pressure_file,output):
    if list(frames) not in ([410,420],[410,415,420]) or len(runs)!=len(frames)-1:
        raise ValueError("Match exactly one evolution to each permitted interval")
    caps=cap_geometry()
    components=[pressure_file,OLD/"data/geometry.npz",caps]
    native_source=snapshot(Path(__file__).with_name("target_native_model.py"))
    harmonic_source=snapshot(Path(__file__).with_name("target_pressure.py"))
    physical_source=snapshot(Path(__file__).with_name("solver_internal_pressure.py"))
    loader_source=snapshot(Path(__file__))
    components.extend((native_source,harmonic_source,physical_source,loader_source))
    for j,run in enumerate(runs):
        cfg=json.loads((run/"config.json").read_text())
        if cfg["first"]!=frames[j] or cfg["end"]<frames[j+1] or cfg["end"] not in frames:
            raise ValueError(f"Physical run {run} does not cover its interval")
        if cfg["first"]==410 and len(frames)==2 and cfg["end"]!=420:
            raise ValueError("A two-frame forecast cannot use a middle restart")
        components.extend(run/name for name in ("config.json","fields.npy","times.npy","sites.npz"))
    out=dict(frames=list(frames),runs=[relative(r) for r in runs],pressure_file=relative(pressure_file),
             native_source=relative(native_source),harmonic_source=relative(harmonic_source),
             physical_source=relative(physical_source),loader_source=relative(loader_source),caps=relative(caps),
             units="kinematic pressure, m2/s2",wall_distance_units="m",time_units="s",
             components={relative(p):sha(p) for p in components})
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf8") as stream: json.dump(out,stream,indent=2)


class PressurePack:
    def __init__(self,config):
        self.frames=np.asarray(config["frames"],float)/100.
        harmonic=frozen_source(config["harmonic_source"])
        native=frozen_source(config["native_source"])
        physical=frozen_source(config["physical_source"]).Reconstruction if "physical_source" in config else Reconstruction
        base=harmonic.load_pressure(REPO/config["pressure_file"]);self.approx=base.approx
        if "caps" in config:
            base.cap_factor=CapFactor(REPO/config["caps"],self.approx.spacing)
        if not np.array_equal(np.rint(self.approx.frames*100).astype(int),config["frames"]):
            raise ValueError("Pressure observations and physical segments have different anchors")
        self.parts=[physical(REPO/run,base,config["frames"][j:j+2],native.Trajectory)
                    for j,run in enumerate(config["runs"])]
        with np.load(OLD/"data/geometry.npz") as g:
            faces=g["wall_faces"]
            self.wall=Wall(g["wall_vertices"],np.column_stack((np.full(len(faces),3),faces)).ravel())
        self.cache=OrderedDict()

    def prepare(self,xyz,depth=None):
        if depth is None: depth=self.wall.depths(xyz)
        return [part.prepared(xyz,depth) for part in self.parts]

    def eval_prepared(self,state,t):
        times=np.broadcast_to(t,len(state[0][0]))
        rounded=np.round(times,2)
        times=np.where(abs(times-rounded)<3e-7,rounded,times)
        segment=(np.searchsorted(self.frames,times,side="right")-1).clip(0,len(self.parts)-1)
        result=np.empty(len(times),float)
        for j,part in enumerate(self.parts):
            use=segment==j
            if use.all():
                result[:]=part.target(state[j],times)
            elif use.any():
                result[use]=part.target(tuple(x[use] for x in state[j]),times[use])
        return result

    def predict(self,xyz,t):
        xyz=np.ascontiguousarray(xyz)
        key=(len(xyz),hashlib.blake2b(xyz,digest_size=12).digest())
        if key not in self.cache:
            self.cache[key]=self.prepare(xyz)
            if len(self.cache)>6:self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.eval_prepared(self.cache[key],t)


def load_pressure(checkpoint):
    config=json.loads(Path(checkpoint).read_text(encoding="utf8"))
    for path,expected in config["components"].items():
        if sha(REPO/path)!=expected:
            snap=TARGET/"solver/convective_pressure/sources"/(expected+".py")
            if not path.endswith(".py") or not snap.exists() or sha(snap)!=expected:
                raise ValueError(f"Frozen pressure component changed: {path}")
            if Path(path).name=="solver_internal_pressure.py":
                config["physical_source"]=relative(snap)
    if "loader_source" in config:
        return frozen_source(config["loader_source"]).PressurePack(config)
    return PressurePack(config)


def audit(checkpoint,output):
    p=load_pressure(checkpoint)
    frames=np.rint(p.frames*100).astype(int)
    bundle="two" if len(frames)==2 else "three"
    check={"checkpoint_sha256":sha(checkpoint),"known":{}}
    for kind in ("projected","native"):
        check["known"][kind]={}
        for f in frames:
            with np.load(OLD/f"data/{bundle}/dev_{kind}_{f}.npz") as z:
                x=z["xyz"];true=z["p"].astype(float).ravel()
            pred=p.predict(x,f/100)
            check["known"][kind][int(f)]=float(np.linalg.norm(pred-true)/np.linalg.norm(true))
        chord=np.stack([p.predict(x,t) for t in p.frames],axis=1)
        t=4.1261
        a=(t-p.frames[0])/(p.frames[1]-p.frames[0])
        diff=p.predict(x,t)-((1-a)*chord[:,0]+a*chord[:,1])
        check["known"][kind]["offgrid_4.1261_rms_from_chord_m2_s2"]=float(np.sqrt(np.mean(diff**2)))
    g=np.load(OLD/"data/geometry.npz")
    outlet=g["outlet_xyz"]
    rng=np.random.default_rng(2026111909)
    times=rng.uniform(4.1001,4.1999,len(outlet))
    terminal=p.predict(outlet,times)
    check["outlet"]={"n":len(outlet),"max_abs_m2_s2":float(np.max(abs(terminal))),
                     "rms_m2_s2":float(np.sqrt(np.mean(terminal**2))),
                     "planes_xyz_m_unitnormal_radius_m":p.parts[0].fine.cap_planes.tolist()}
    if isinstance(p.parts[0].fine.cap_factor,CapFactor) or hasattr(p.parts[0].fine.cap_factor,"caps"):
        check["outlet"]["collocation_planes_xyz_m_unitnormal_radius_m"]=[v.tolist() for _,v in p.parts[0].fine.cap_factor.caps]
        for cap in ("outlet1","outlet2"):
            xyz=read_mesh(NATIVE/cap/"source_4.10.vtp").points
            pred=p.predict(xyz,rng.uniform(4.1001,4.1999,len(xyz)))
            check["outlet"][cap+"_native_vertices_max_abs_m2_s2"]=float(np.max(abs(pred)))
    profile=ContinuousInletProfile(INLET)
    t=np.arange(410,421)/100.
    check["inlet_prescribed"]={"time_s":t.tolist(),"positive_inward_m3_s":profile.flow(t).tolist(),
        "positive_inward_mL_s":(1e6*profile.flow(t)).tolist(),"area_m2":profile.area,
        "pressure_units":"m2/s2 (p/rho)","velocity_units":"m/s","volumetric_flow_units":"m3/s"}
    if len(frames)==2:
        check["held_415"]={}
        for kind in ("projected","native"):
            with np.load(OLD/f"data/midpoint/dev_{kind}_415.npz") as z:
                xyz=z["xyz"];y=z["p"].ravel()
            check["held_415"][kind]=float(np.linalg.norm(p.predict(xyz,4.15)-y)/np.linalg.norm(y))
    output.write_text(json.dumps(check,indent=2),encoding="utf8")
    print(json.dumps(check["known"],indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="action",required=True)
    b=sub.add_parser("pack");b.add_argument("--runs",type=Path,nargs="+",required=True)
    b.add_argument("--frames",type=int,nargs="+",required=True)
    b.add_argument("--pressure",type=Path,required=True);b.add_argument("--output",type=Path,required=True)
    a=sub.add_parser("audit");a.add_argument("--checkpoint",type=Path,required=True);a.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        if args.action=="pack": pack(args.runs,args.frames,args.pressure,args.output)
        else: audit(args.checkpoint,args.output)
