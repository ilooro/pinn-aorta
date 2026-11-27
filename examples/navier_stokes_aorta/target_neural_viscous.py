"""Neural wall closure constrained to the observed viscous-acceleration defect."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from .interval_training import DT,NU,atomic_save,safe_times
from .target_neural_native_slopes import SlopeCorrection
from .target_anchor import Anchors,OLD
from .target_native_model import Trajectory
from .target_native_calibration import Response
from .target_pressure import load_pressure
from .three_frame_prepare import REPO,sha


def pressure_model(path):
    if Path(path).suffix==".json":
        from .solver_pressure_pack import load_pressure as load_pack
        return load_pack(path)
    return load_pressure(path)


def pressure_features(p,x,d):
    if hasattr(p,"eval_prepared"):
        return p.prepare(x,d)
    return p.approx.spatial(x),p.anchors(x),p.cap_factor(x)


def pressure_values(p,state,t):
    if hasattr(p,"eval_prepared"):
        return p.eval_prepared(state,t)
    phi,anc,cap=state
    return cap*p.approx.predict(phi,anc,t,p.mode)


class Gain(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center",torch.tensor([-.017,.005,-.071]))
        self.register_buffer("scale",torch.tensor([.022,.020,.043]))
        self.mlp=nn.Sequential(nn.Linear(11,32),nn.Tanh(),nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.constant_(self.mlp[-1].bias,np.log(.2/.25))

    def forward(self,xyz,d,s):
        x=(xyz-self.center)/self.scale
        features=torch.cat((x,torch.sin(3*x),d[...,None]/.001,torch.log1p(d[...,None]/.00005),
                            s[...,None],torch.sin(np.pi*s[...,None]),torch.cos(np.pi*s[...,None])),-1)
        return .45*self.mlp(features).sigmoid()


class DirectionalCorrection:
    """Correct arbitrary native or collocation points; output is physical m/s."""
    def __init__(self,archive,network):
        self.slope=SlopeCorrection(archive)
        self.net=Gain()
        state=torch.load(network,map_location="cpu",weights_only=True)
        self.net.load_state_dict(state["model"])
        self.net.eval()

    @torch.inference_mode()
    def __call__(self,x,d,t):
        t=np.broadcast_to(t,(len(x),))
        s=np.clip((t-self.slope.lo)/(self.slope.hi-self.slope.lo),0,1)
        mag=self.net(*(torch.tensor(v,dtype=torch.float32) for v in (x,d,s))).numpy()
        return (4*s*(1-s))[:,None]*mag*self.slope.spatial(x,d)


class Interval:
    def __init__(self,spec,anchor):
        self.run=Trajectory(REPO/spec["run"])
        self.background=spec.get("background")
        self.response=None if self.background else Response(np.load(REPO/spec["calibration"]))
        self.slope=SlopeCorrection(REPO/spec["archive"]);self.anchor=anchor
        self.i=anchor.frames.index(round(self.slope.lo*100))
        self.lo=self.slope.lo;self.hi=self.slope.hi

    def prepare(self,x,d):
        q=x;dq=d
        if self.background and self.background.get("wall_shift"):
            from .target_wall_shift import normal
            near=d<.0025;q=x.copy();delta=np.zeros_like(d)
            delta[near]=self.background["wall_shift"]*d[near]*np.exp(-d[near]/.0004)
            q[near]+=normal(self.anchor.wall,x[near])*delta[near,None];dq=d+delta
        w=self.run.weights(q,dq);f=self.anchor.predict(x,d)
        a=self.run.at(w,self.lo)[:,:3];b=self.run.at(w,self.hi)[:,:3]
        mat=self.response.transform(x,d)[:,0,0,0] if self.response else np.zeros_like(d)
        return w,a,b,f[:,self.i,:3]-a,f[:,self.i+1,:3]-b,mat,d

    def base(self,props,t):
        w,a,b,da,db,scalar,d=props
        r=self.run.at(w,t)[:,:3]
        s=np.clip((np.broadcast_to(t,(len(d),))-self.lo)/(self.hi-self.lo),0,1)[:,None]
        power=4-2*np.exp(-d[:,None]/.001)
        if self.background:
            h=np.clip((.0012-d[:,None])/.0007,0.,1.)
            taper=h*h*(3-2*h)
            power=self.background["power"]+(self.background["wall_power"]-self.background["power"])*taper
            power=1+(power-1)*(self.hi-self.lo)/self.background["reference_interval_s"]
        u=s**power
        # Calibration is zero at both interval endpoints by construction.
        return r+(1-u)*da+u*db+(np.exp(-d/.00065)*scalar)[:,None]*(r-(1-s)*a-u*b)


def prepare_bank(args,segments,anchor,p,root):
    rng=np.random.default_rng(args.seed+4)
    all_parts=[]
    journal={}
    with np.load(OLD/"data/geometry.npz") as z:coords=z["layer_xyz"]
    with np.load(OLD/"data/stencil_mask.npz") as z:
        valid=np.flatnonzero(z["layer_valid"]);hs=z["layer_h_m"]
    for j,interval in enumerate(segments):
        ids=rng.choice(valid,size=args.sites,replace=False)
        ts=[]
        while sum(map(len,ts))<args.draws*len(ids):
            t=safe_times(rng,args.draws*len(ids),args.frames,True)
            ts.append(t[(t>interval.lo+DT)&(t<interval.hi-DT)])
        ts=np.concatenate(ts)[:args.draws*len(ids)].reshape(-1,args.draws)
        journal[f"segment{j}_id"]=ids;journal[f"segment{j}_t"]=ts
        pieces=[]
        for start in range(0,len(ids),128):
            ix=ids[start:start+128];n=len(ix)
            h=hs[ix];xyz=coords[ix]
            dv=np.eye(3)[None]*h[:,None,None]
            sites=np.concatenate((xyz[:,None],xyz[:,None]+dv,xyz[:,None]-dv),axis=1).astype("f4")
            flat=sites.reshape(-1,3);d=anchor.wall.depths(flat)
            props=interval.prepare(flat,d);cx=interval.prepare(xyz,d.reshape(n,7)[:,0])
            slope=interval.slope.spatial(flat,d).reshape(n,7,3)
            pressure_state=pressure_features(p,flat,d)
            for l in range(args.draws):
                t=ts[start:start+n,l];tt=t.repeat(7)
                u=interval.base(props,tt).reshape(n,7,3)
                ut=(interval.base(cx,t+DT)-interval.base(cx,t-DT))/(2*DT)
                pr=pressure_values(p,pressure_state,tt).reshape(n,7)
                gp=(pr[:,1:4]-pr[:,4:])/(2*h[:,None])
                pieces.append((sites,d.reshape(n,7),slope,u,ut,gp,h,
                               (t-interval.lo)/(interval.hi-interval.lo),np.full(n,interval.hi-interval.lo)))
        chunk=[np.concatenate(col).astype("f4") for col in zip(*pieces)]
        all_parts.append(chunk)
    np.savez_compressed(root/"collocation.npz",**journal)
    bank=[torch.from_numpy(np.concatenate(c)) for c in zip(*all_parts)]
    return bank


def residual(net,b,baseline=False):
    x,d,direction,u,ut,gp,h,s,span=b
    n=len(x)
    sc=s[:,None].expand(-1,7)
    a=net(x,d,sc)
    def bubble(v):return 4*v*(1-v)
    if baseline:
        a=a*0
    else:
        ds=DT/span
        plus=net(x[:,0],d[:,0],s+ds)*bubble(s+ds)[:,None]
        minus=net(x[:,0],d[:,0],s-ds)*bubble(s-ds)[:,None]
        ut=ut+(plus-minus)*direction[:,0]/(2*DT)
    u=u+bubble(sc)[:,:,None]*a*direction
    jac=(u[:,1:4]-u[:,4:])/(2*h[:,None,None])
    lap=((u[:,1:4]-u[:,:1])+(u[:,4:]-u[:,:1])).sum(1)/h[:,None]**2
    mom=ut+(u[:,0,:,None]*jac).sum(1)+gp-NU*lap
    div=jac.diagonal(dim1=1,dim2=2).sum(1)
    return mom,div,a[:,0]


def train(args):
    root=args.out
    root.mkdir(parents=True,exist_ok=args.resume)
    torch.manual_seed(args.seed);torch.set_num_threads(2)
    frames=[410,420] if args.frames=="two" else [410,415,420]
    if len(args.segment)!=len(frames)-1:raise ValueError("Need one run/archive/calibration per physical interval")
    pairs=[dict(run=str(Path(r).as_posix()),archive=str(Path(a).as_posix()),calibration=str(Path(c).as_posix()))
           for r,a,c in args.segment]
    if args.background:
        bg=json.loads(args.background.read_text())
        if bg["runs"]!=[z["run"] for z in pairs] or bg["frames"]!=frames:
            raise ValueError("Background trajectories/frames disagree")
        if not bg.get("layer_plateau") or bg.get("responses") or bg.get("wall_runs"):
            raise ValueError("Unsupported native layer calibration")
        for z in pairs:z["background"]=bg
    cfg=dict(seed=args.seed,sites=args.sites,draws=args.draws,frames=frames,segments=pairs,
             pressure=args.pressure.as_posix(),source=sha(Path(__file__)),
             direction="observed minus numerical endpoint viscous acceleration curvature",
             objective="continuous-time, seven-point native physical momentum and continuity with bounded positive gain")
    paths=[args.pressure,*[x for z in pairs for x in (z["archive"],Path(z["run"])/"fields.npy")]]
    if args.background:paths.extend((args.background,Path(__file__).with_name("target_wall_shift.py")))
    else:paths.extend(z["calibration"] for z in pairs)
    cfg["sha256"]={str(p):sha(REPO/p) for p in paths}
    if args.resume:
        previous_cfg=json.loads((root/"config.json").read_text())
        for name in ("source_viscous_1mm.py","source_viscous_720_harmonic.py"):
            archived=root.parent/name
            if args.pressure.suffix==".npz" and archived.exists() and previous_cfg["source"]==sha(archived):
                cfg["source"]=previous_cfg["source"]
        if previous_cfg!=cfg:raise ValueError("Changed run config")
    if not args.resume:(root/"config.json").write_text(json.dumps(cfg,indent=2))
    start=time.perf_counter();anc=Anchors(frames);segs=[Interval(z,anc) for z in pairs]
    if [s.lo for s in segs]!=[f/100 for f in frames[:-1]]:raise ValueError("Wrong interval")
    p=pressure_model(args.pressure)
    bank=prepare_bank(args,segs,anc,p,root)
    ready=time.perf_counter()
    n=len(bank[0]);gen=np.random.default_rng(args.seed+2)
    # Entire spatial sites are withheld (draw loop shares batches of 128).
    perm=gen.permutation(np.unique(bank[0][:,0].numpy(),axis=0),axis=0)
    selected=set(map(tuple,perm[:max(32,len(perm)//6)]))
    valid=np.array([tuple(v) in selected for v in bank[0][:,0].numpy()])
    train_idx=np.flatnonzero(~valid);vid=np.flatnonzero(valid)
    journal=dict(training=train_idx,development=vid)
    np.savez_compressed(root/"split.npz",**journal)
    net=Gain();opt=torch.optim.Adam(net.parameters(),lr=.0015)
    first=0;previous=0.
    if args.resume:
        state=torch.load(root/"resume.pt",map_location="cpu",weights_only=True)
        net.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
        first,previous=state["step"],state["seconds"]
    else:atomic_save(dict(model=net.state_dict()),root/"initial.pt")
    def validation(baseline):
        with torch.no_grad():m,v,g=residual(net,[z[vid] for z in bank],baseline)
        return dict(momentum_rms=float(m.square().mean().sqrt()),divergence_rms=float(v.square().mean().sqrt()),
                    mean_gain=float(g.mean()))
    print("prepared",n,"rows in",round(ready-start,1),"s",flush=True)
    baseline=validation(True)
    for step in range(first+1,args.until+1):
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,step]))
        ix=rng.choice(train_idx,size=256)
        m,v,g=residual(net,[z[ix] for z in bank])
        def huber(a):return (2*(torch.sqrt(1+a*a)-1)).mean()
        loss=huber(m/65)+.5*huber(v/100)+.025*((g-.2)/.2).square().mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if step in (100,500,1500,3000) or step==args.until:
            elapsed=time.perf_counter()-ready+previous
            scores=validation(False)
            rec=dict(step=step,seconds=elapsed,base=baseline,validation=scores,loss=float(loss.detach()))
            with (root/"history.jsonl").open("a") as f:f.write(json.dumps(rec)+"\n")
            atomic_save(dict(model=net.state_dict()),root/f"model_{step:06d}.pt")
            atomic_save(dict(model=net.state_dict(),optimizer=opt.state_dict(),step=step,seconds=elapsed),root/"resume.pt")
            print(rec,flush=True)
    (root/"stage.json").write_text(json.dumps(dict(preparation_s=ready-start,training_s=elapsed,steps=args.until),indent=2))


def check(root,checkpoint,out):
    from .interval_select import read_dev
    cfg=json.loads((root/"config.json").read_text())
    if cfg["frames"]!=[410,420]:raise ValueError("Endpoint proxy only")
    anc=Anchors([410,420]);spec=cfg["segments"][0];seg=Interval(spec,anc)
    closure=DirectionalCorrection(REPO/spec["archive"],checkpoint)
    result={}
    for kind in ("projected","native"):
        x,truth=read_dev(OLD/"data/midpoint",kind,415);d=anc.wall.depths(x)
        base=seg.base(seg.prepare(x,d),4.15);delta=closure(x,d,4.15)
        def score(v):return float(np.linalg.norm(v-truth[:,:3])/np.linalg.norm(truth[:,:3]))
        result[kind]=dict(base=score(base),pinn=score(base+delta))
    with out.open("x") as f:json.dump(result,f,indent=2)
    print(result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("--frames",choices=("two","three"),default="two")
    p.add_argument("--segment",nargs=3,action="append",metavar=("TRAJECTORY","SLOPE","CALIBRATION"))
    p.add_argument("--pressure",type=Path);p.add_argument("--seed",type=int,default=301119)
    p.add_argument("--background",type=Path,help="Frozen depth-shifted native trajectory specification")
    p.add_argument("--sites",type=int,default=1024);p.add_argument("--draws",type=int,default=5)
    p.add_argument("--until",type=int,default=1500);p.add_argument("--resume",action="store_true")
    p.add_argument("--check",nargs=2,type=Path,metavar=("CHECKPOINT","RESULT"))
    a=p.parse_args();torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        if a.check:check(a.out,*a.check)
        else:train(a)
