"""Continuous-time velocity PINN with spatial modes and an anchor-resolving lift."""
import argparse
import hashlib
import json
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from .interval_training import FRAME_IDS, NU, IntervalFlow, atomic_save, load_fit, make_base, safe_times
from .three_frame_prepare import REPO, sha


OLD = REPO / "artifacts/aorta_20261119"
SEED = 231119


class VelocityModes(nn.Module):
    def __init__(self, k, width):
        super().__init__()
        self.k = k
        self.n = k + 3*(k-1)
        self.register_buffer("center", torch.tensor([-.017, .005, -.071]))
        self.register_buffer("scale", torch.tensor([.022, .02, .043]))
        self.register_buffer("frequency", torch.randn(3, 42) * torch.linspace(.6, 9., 42))
        self.core = nn.Sequential(nn.Linear(90, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                  nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.final = nn.Linear(width, self.n*3 + 2*(k-1))

    def forward(self, x):
        coord = (x[..., :3] - self.center)/self.scale
        d = x[..., 3:4]
        f = coord @ self.frequency
        feat = torch.cat((coord, f.sin(), f.cos(), torch.tanh(d/.00035), torch.tanh(d/.0013),
                          torch.tanh(d/.004)), -1)
        y = self.final(self.core(feat))
        gate = -torch.expm1(-d/.00037)
        u = y[..., :3*self.n].reshape(*x.shape[:-1], self.n, 3) * gate[..., None]
        return u, .08*y[..., 3*self.n:].tanh()


class Flow(nn.Module):
    def __init__(self, base, width=144):
        super().__init__()
        self.ref = IntervalFlow(base)
        self.ref.requires_grad_(False)
        self.k = len(base["frames"])
        self.net = VelocityModes(self.k, width)
        self.cache = OrderedDict()
        self.potential = None
        if "potential" in base:
            from .target_pressure import Pressure
            self.potential = Pressure({k:v.numpy() for k,v in base["potential"].items()},base["frames"])
            self.register_buffer("anchor_dq",torch.tensor(self.potential.dq_a,dtype=torch.float32))

    def weights(self, t):
        ref = self.ref
        tau, linear, pb, q, _ = ref.time_weights(t)
        h = self.k-1
        ix = (tau*h).floor().long().clamp(0,h-1)
        s = (tau*h-ix).clamp(0,1)
        dt = .1/h
        anchor_time = torch.tensor(ref.anchors, dtype=t.dtype, device=t.device)
        aq = ref.time_weights(anchor_time)[3]
        loc = (torch.searchsorted(ref.knots,t.double().contiguous())-1).clamp(0,len(ref.knots)-2)
        dq = ((ref.speeds[loc+1]-ref.speeds[loc])/(ref.knots[loc+1]-ref.knots[loc])).float()
        if self.potential is not None:
            # Use the left derivative at the independent input table's knots.
            tf=t.double()
            rounded=(tf*100).round()/100
            tf=torch.where((tf-rounded).abs()<3e-7,rounded,tf)
            ix_q=(torch.searchsorted(ref.knots,tf.contiguous())-1).clamp(0,len(ref.knots)-2)
            rate=((ref.speeds[ix_q+1]-ref.speeds[ix_q])/(ref.knots[ix_q+1]-ref.knots[ix_q])).float()
            pb=torch.cat((linear,(rate-linear@self.anchor_dq)[:,None]),1)
        chord = linear@aq
        delta = (q-chord)*8
        der = (dq-(aq[ix+1]-aq[ix])/dt)*8
        bubble = 4*s*(1-s)
        bder = 4*(1-2*s)/dt
        odds = bubble*(2*s-1)
        od = bder*(2*s-1) + 2*bubble/dt
        one = nn.functional.one_hot(ix,h).to(t.dtype)
        modes = (one[...,None]*torch.stack((bubble,odds,delta),-1)[:,None]).flatten(1)
        dm = (one[...,None]*torch.stack((bder,od,der),-1)[:,None]).flatten(1)
        dl = (nn.functional.one_hot(ix+1,self.k) - nn.functional.one_hot(ix,self.k)).to(t.dtype)/dt
        p_extra = (one[..., None]*torch.stack((bubble,odds),-1)[:,None]).flatten(1)
        return torch.cat((linear,modes),1), torch.cat((dl,dm),1), pb, p_extra

    def spatial(self, xyz):
        prop = self.ref.properties(xyz)
        k = self.k
        anchor = prop[:,4:4+4*k].reshape(-1,k,4)
        shear = prop[:,4+4*k:4+7*k].reshape(-1,k,3)
        z = ((prop[:,3]-.00006)/.00014).clamp(0,1)
        z = z**3*(10+z*(-15+6*z))
        u_anchor = torch.lerp(shear, anchor[:,:,:3], z[:,None,None])
        pressure=anchor[:,:,3]
        if self.potential is not None:
            phi=tensor(self.potential.spatial(xyz),prop.device)
            pressure=torch.cat((pressure,phi[:,None]),1)
        return prop[:,:4], u_anchor, pressure

    def forward(self, xyzt):
        xyz = np.ascontiguousarray(xyzt[:,:3].detach().cpu().numpy(),dtype="f4")
        key=(len(xyz),hashlib.blake2b(xyz,digest_size=16).digest())
        if key not in self.cache:
            self.cache[key]=self.spatial(xyz)
            if len(self.cache)>64:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        feat, anchor, p = self.cache[key]
        u, extra = self.net(feat)
        weights, _, pw, ew = self.weights(xyzt[:,3])
        vel = (torch.cat((anchor,u[:,self.k:]),1)*weights[:,:,None]).sum(1)
        return torch.cat((vel,(p*pw+0).sum(1,keepdim=True)+(extra*ew).sum(1,keepdim=True)),1)


def load_model(checkpoint,device="cpu"):
    # Replay checkpoints and frozen public models both contain the spatial fit.
    state = torch.load(checkpoint,map_location="cpu",weights_only=True)
    model = Flow(state["base"],state["width"])
    model.net.load_state_dict(state["net"])
    return model.to(device).eval()


def tensor(a,device):
    return torch.as_tensor(a,dtype=torch.float32,device=device)


def make_data(args,out):
    fs=FRAME_IDS[args.frames]
    data=OLD/"data"
    with np.load(data/"geometry.npz") as z:
        geom=dict(z)
    rows={name:load_fit(data/args.frames,name,fs) for name in ("projected","native")}
    base=make_base(fs,"prescribed",geom,rows["projected"],rows["native"],data/args.frames,OLD/"dense")
    base["bridge"]=False
    base["anchor_preserving"]=True
    if args.potential:
        with np.load(args.potential) as z:
            base["potential"]={k:torch.from_numpy(z[k].copy()) for k in ("origin","spacing","phi","inlet_q_table")}
    net=Flow(base,args.width).to(args.device)
    jac_paths=[OLD/"dense"/f"native_{f}.npz" for f in fs]
    with np.load(jac_paths[0]) as z:
        xyz=z["xyz"]
        feature=np.column_stack((xyz,z["distance_m"]))
        near=z["is_wall_layer"]
    labels=np.stack([np.load(p)["U"] for p in jac_paths],axis=1)
    proj, pv = rows["projected"]
    pf=np.column_stack((proj, net.ref.wall.depths(proj)))
    blocks = {"train":tensor(np.vstack((feature,pf)),args.device),
              "truth":tensor(np.concatenate((labels,pv[:,:,:3])),args.device),
              "core_id":torch.as_tensor(np.r_[np.flatnonzero(~near),np.arange(len(proj))+len(near)],device=args.device),
              "wall_id":torch.as_tensor(np.flatnonzero(near),device=args.device)}
    rng = np.random.default_rng(args.seed+1)
    saved={}
    with np.load(data/"stencil_mask.npz") as z:
        for name,n in (("bulk",17000),("layer",4600)):
            idx=rng.choice(np.flatnonzero(z[name+"_valid"]),n,replace=False)
            xyz=geom[name+"_xyz"][idx]
            h=z[name+"_h_m"][idx]
            off=np.eye(3,dtype="f4")[None]*h[:,None,None]
            pts=np.concatenate((xyz[:,None],xyz[:,None]+off,xyz[:,None]-off),1)
            parts=[net.spatial(x) for x in np.array_split(pts.reshape(-1,3),(len(pts)*7+1023)//1024)]
            blocks[name]=tuple(torch.cat(c).reshape(n,7,*c[0].shape[1:]) for c in zip(*parts)) + (tensor(h,args.device),)
            saved[name+"_idx"]=idx
            saved[name+"_h"]=h
    for name in ("inlet","outlet"):
        coords=geom[name+"_xyz"]
        blocks[name]=tuple(torch.cat(x) for x in zip(*(net.spatial(a) for a in np.array_split(coords,8))))
    blocks["inlet_shape"]=tensor(geom["inlet_shape"],args.device)
    np.savez_compressed(out/"reserves.npz",**saved) if not (out/"reserves.npz").exists() else None
    paths=jac_paths+[data/"geometry.npz",data/"stencil_mask.npz"]+[
        data/args.frames/f"{name}_{f}.npz" for name in rows for f in fs]
    if args.potential:
        paths.append(args.potential.resolve())
    return net,base,blocks,{str(p.relative_to(REPO)):sha(p) for p in paths}


def train(args):
    dev=args.device
    out=args.output
    out.mkdir(parents=True,exist_ok=args.resume)
    started=time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32=False
    model,base,block,digests=make_data(args,out)
    opt=torch.optim.Adam(model.net.parameters(),lr=.0016)
    cfg=dict(frames=args.frames,width=args.width,seed=args.seed,inputs=digests,code=sha(Path(__file__)),
             hypothesis="Learn continuous velocity modes with smooth auxiliary anchor supervision and full anchor-lifted momentum")
    def payload():
        return dict(base=base,net=model.net.state_dict(),width=args.width)
    begin=0
    prev_seconds=0
    if args.resume:
        original=json.loads((out/"config.json").read_text())
        # The first three-frame run predates the optional geometry potential.
        # Its inputs, computation and draw order are unchanged for this mode.
        if (args.frames=="three" and args.potential is None and
                original["code"]=="97c16b0e7dc0d3fdb9f0313869487c228e905e74f2105dffa916e1efbbffc95d" and
                sha(out/"source_initial.py")==original["code"]):
            cfg["code"]=original["code"]
        if cfg!=original:
            raise ValueError("Configuration changed on resume")
        z=torch.load(out/"resume.pt",weights_only=True,map_location=dev)
        model.net.load_state_dict(z["net"]); opt.load_state_dict(z["opt"])
        begin=z["step"]; prev_seconds=z["seconds"]
    else:
        atomic_save(payload(),out/"initial.pt")
        (out/"config.json").write_text(json.dumps(cfg,indent=2))
    ready=time.perf_counter()
    print("initialized",args.frames,"in",round(ready-started,1),"s",flush=True)
    k=model.k
    for step in range(begin+1,args.until+1):
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,step]))
        def draw(n,b):
            return torch.as_tensor(rng.integers(n,size=b,dtype=np.int64),device=dev)
        def draw_t(b):
            return tensor(safe_times(rng,b,args.frames),dev)
        core=block["core_id"][draw(len(block["core_id"]),448)]
        wall=block["wall_id"][draw(len(block["wall_id"]),224)]
        ob_ids=torch.cat((core,wall))
        # Every stencil & boundary gets a time independent of its spatial ID.
        samples=[draw(len(block[name][0]),b) for name,b in (("bulk",160),("layer",32))]
        cf,uanc,panc,h=(torch.cat([block[name][i][ix] for name,ix in zip(("bulk","layer"),samples)])
                         for i in range(4))
        ii=draw(len(block["inlet"][0]),96); oi=draw(len(block["outlet"][0]),64)
        inf,ina,_=(a[ii] for a in block["inlet"])
        outf,_,outp=(a[oi] for a in block["outlet"])
        in_time=draw_t(len(ii)); out_time=draw_t(len(oi))
        t=draw_t(len(cf))
        w,dw,pw,ew=model.weights(t)
        iw,_,_,_=model.weights(in_time)
        _,_,ow,oe=model.weights(out_time)
        feat=torch.cat((block["train"][ob_ids],cf.flatten(0,1),inf,outf))
        modes,extra=model.net(feat)
        obs,cm,im,_=modes.split((len(ob_ids),len(cf)*7,len(ii),len(oi)))
        _,cp,_,op=extra.split((len(ob_ids),len(cf)*7,len(ii),len(oi)))
        cm=cm.reshape(len(cf),7,-1,3)
        cp=cp.reshape(len(cf),7,-1)
        # Two consistent residuals: coarse implicit predictor and physical
        # final anchor lift. The coarse residual filters mesh-scale noise; the
        # second term applies the equations to exactly the delivered field.
        p=(panc*pw[:,None]).sum(-1)+(cp*ew[:,None]).sum(-1)
        gp=(p[:,1:4]-p[:,4:])/(2*h[:,None])
        def equation(v):
            u=(v*w[:,None,:,None]).sum(2)
            ut=(v[:,0]*dw[:,:,None]).sum(1)
            jac=(u[:,1:4]-u[:,4:])/(2*h[:,None,None])
            lap=((u[:,1:4]-u[:,:1])+(u[:,4:]-u[:,:1])).sum(1)/h[:,None]**2
            mom=ut+(u[:,0,:,None]*jac).sum(1)+gp-NU*lap
            div=jac.diagonal(dim1=1,dim2=2).sum(1)
            def robust(values,scale):
                # Pseudo-Huber loss on physical acceleration or divergence.
                a=(values/scale).square()
                return (2*a/(torch.sqrt(1+a)+1)).mean()
            return (robust(mom[:160],12)+.10*robust(mom[160:],65)
                    +robust(div[:160],32)+.10*robust(div[160:],85))
        coarse=equation(cm)
        lifted=equation(torch.cat((uanc,cm[:,:,k:]),2))
        label=((obs[:,:k]-block["truth"][ob_ids])/.32).square().mean()
        in_raw=(im*iw[:,:,None]).sum(1)
        in_final=(torch.cat((ina,im[:,k:]),1)*iw[:,:,None]).sum(1)
        in_true=torch.zeros_like(in_raw)
        in_true[:,2]=block["inlet_shape"][ii]*model.ref.time_weights(in_time)[3]
        inlet=((in_raw-in_true)/.35).square().mean()+((in_final-in_true)/.35).square().mean()
        outlet=((outp*ow).sum(1)+(op*oe).sum(1)).square().mean()
        wphys=.08*min(1.,step/1200.)
        loss=label+.65*inlet+outlet+wphys*(coarse+.75*lifted)+.002*obs[:,k:].square().mean()+.2*cp.square().mean()
        lr=.0014 if step<=2500 else .00065 if step<=8000 else .0003 if step<=16000 else .00014
        opt.param_groups[0]["lr"]=lr
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(model.net.parameters(),3.)
        opt.step()
        if step%500==0 or step==args.until:
            elapsed=prev_seconds+time.perf_counter()-ready
            values=[float(x.detach()) for x in (loss,label,inlet,coarse,lifted)]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite training")
            print(step,round(elapsed,2),*[round(x,6) for x in values],flush=True)
            with (out/"history.jsonl").open("a") as f:
                f.write(json.dumps(dict(step=step,seconds=elapsed,loss=values[0],anchor=values[1],
                    inlet=values[2],coarse=values[3],lifted=values[4]))+"\n")
            atomic_save(dict(net=model.net.state_dict(),opt=opt.state_dict(),seconds=elapsed,step=step),out/"resume.pt")
        if step in (500,2000,6000,12000,20000,30000) or step==args.until:
            atomic_save(payload(),out/f"model_{step:06d}.pt")
    (out/f"stage_{args.until}.json").write_text(json.dumps(dict(step=args.until,preparation_seconds=ready-started,
        device=torch.cuda.get_device_name() if dev=="cuda" else dev,
        journal="All IDs and times replayed by numpy PCG64 from SeedSequence([seed, absolute_step]); draw order fixed by source hash."),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames",choices=FRAME_IDS,default="three")
    p.add_argument("--device",default="cuda")
    p.add_argument("--width",type=int,default=144)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--potential",type=Path,help="Fixed independently prescribed geometry inertance grid")
    p.add_argument("--until",type=int,required=True)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--output",type=Path,required=True)
    with threadpool_limits(limits=2):
        train(p.parse_args())
