"""Continuous (x,y,z,t) MLP, trained on three allowed observations and physics of the full output."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from . import neural10_train as train
from .neural10_data import DEFAULT, load, sha, write_json, read_json
from .neural10_model import LocalFlow


class DirectFlow(LocalFlow):
    def __init__(self, cfg, st):
        super().__init__(cfg,st["wall_vertices"],st["wall_faces"],st["table"],st["lookup"],len(st["coefficients"]))
        self.load_state_dict(st,strict=False)
        self.requires_grad_(False)
        self.register_buffer("center", torch.tensor([-.017,.005,-.071]))
        self.register_buffer("scale", torch.tensor([.022,.02,.043]))
        self.register_buffer("freq", torch.randn(3,36)*torch.linspace(.5,14,36))
        w = cfg["width"]
        self.trunk = nn.Sequential(nn.Linear(78,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU())
        self.velocity = nn.Sequential(nn.Linear(w+5,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU(),nn.Linear(w,3))
        self.pressure = nn.Sequential(nn.Linear(w,w),nn.SiLU(),nn.Linear(w,len(cfg["frames"])))

    def encode(self, xyz, distance=None):
        feat = super().encode(xyz,distance)
        m,_,g = self.spatial(feat)
        x = (xyz-self.center)/self.scale
        d = feat["depth"][:,None]
        f = x@self.freq
        return dict(m=m, g=g, x=torch.cat((x,f.sin(),f.cos(),torch.tanh(d/.0002),torch.tanh(d/.0007),
                                           torch.tanh(d/.003)),1))

    def time_features(self,t):
        t=t.reshape(-1).double()
        tau=(t-4.15)*20
        q,_ = self.temporal.signal(t)
        stroke=self.temporal.phase(t,self.temporal.stroke)*30
        return torch.stack((tau,tau*tau,q,q*q,stroke),1).float()

    def fields(self,latent,feat,t):
        return self.velocity(torch.cat((latent,self.time_features(t)),1))*feat["g"][:,None]

    def decode(self,feat,t):
        h=self.trunk(feat["x"])
        n=len(t)
        anchors=self.temporal.anchors
        k=len(anchors)
        t_features=self.time_features(anchors).expand(n,-1,-1)
        f_anchor=self.velocity(torch.cat((h[:,None].expand(-1,k,-1),t_features),2))*feat["g"][:,None,None]
        f_t=self.fields(h,feat,t)
        left,right,s=self.temporal.segment(t.double())
        lin=(left*(1-s[:,None])+right*s[:,None]).float()
        bubble=self.temporal.curvature(t).sum(1)
        anchor=feat["m"][:,:,:3]*feat["g"][:,None,None]
        u=f_t+(1-self.config["relax"]*bubble)[:,None]*(lin[:,:,None]*(anchor-f_anchor)).sum(1)
        p_smooth=self.pressure(h)
        _,wp=self.temporal(t)
        p_weight=self.config["p_relax"]*bubble
        p=(wp*torch.lerp(feat["m"][:,:,3],p_smooth,p_weight[:,None])).sum(1)
        return torch.cat((u,p[:,None]),1)

    def save(self,path):
        tmp=path.with_suffix(".tmp")
        torch.save(dict(kind="neural10_direct",config=self.config,state=self.state_dict()),tmp)
        tmp.replace(path)


def load_model(path,device="cpu"):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["kind"]!="neural10_direct":
        raise ValueError("Expected a coordinate MLP checkpoint")
    net=DirectFlow(ck["config"],ck["state"])
    net.load_state_dict(ck["state"])
    return net.to(device).eval()


def fit(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    tic=time.perf_counter()
    ck=torch.load(args.start,map_location="cpu",weights_only=True)
    if ck["kind"]!="neural10_spline":
        raise ValueError("Expected audited spline weights fit to allowed frames")
    cfg=dict(ck["config"],width=args.width,relax=args.relax,p_relax=args.p_relax)
    net=DirectFlow(cfg,ck["state"]).to(args.device)
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=args.lr,weight_decay=1e-7)
    args.out.mkdir(parents=True,exist_ok=args.resume)
    config=dict(options={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
                         if k not in ("resume","until","log_every","device")},start_sha256=sha(args.start),
                source_sha256=sha(Path(__file__)),data_sha256=sha(args.data),
                hypothesis="Fully connected continuous 4D velocity, predict smooth pressure modes, taper observed anchor residuals away from observations")
    first=0
    prior=0.
    if args.resume:
        if read_json(args.out/"config.json")!=config:
            raise ValueError("Changed run inputs")
        st=torch.load(args.out/"resume.pt",map_location=args.device,weights_only=True)
        first,prior=st["step"],st["training_s"]
        net.load_state_dict(torch.load(args.out/f"model_{first:06d}.pt",map_location=args.device,weights_only=True)["state"])
        opt.load_state_dict(st["optimizer"])
    else:
        write_json(args.out/"config.json",config)
    xyz,y,d,ids,geom,fs=load(args.data)
    if tuple(cfg["frames"])!=fs:
        raise ValueError("Observation and model frame sets differ")
    draw=train.pools(geom,ids,d,args)
    if not args.resume:
        np.savez_compressed(args.out/"split.npz",**draw)
    cache=train.build_cache(net,geom,xyz,y,draw,args.device)
    table=net.table.detach().cpu().numpy()
    ready=time.perf_counter()
    print(f"Prepared in {ready-tic:.2f}s",flush=True)
    for step in range(first+1,args.until+1):
        rng=np.random.default_rng(np.random.SeedSequence((args.seed,step,33)))
        ids=torch.as_tensor(rng.integers(len(cache["target"]),size=args.aux_batch),device=args.device)
        feat=train.select(cache["obs"],ids)
        h=net.trunk(feat["x"])
        frame_ids=torch.as_tensor(rng.integers(len(fs),size=len(ids)),device=args.device)
        t=net.temporal.anchors[frame_ids]
        u=net.fields(h,feat,t)
        p=net.pressure(h)
        y=cache["target"][ids]
        aux=((u-y[torch.arange(len(ids),device=ids.device),frame_ids,:3])/.24).square().mean()
        aux=aux+((p-y[:,:,3])/.65).square().mean()
        loss=aux
        terms={}
        if step>args.warmup:
            main,terms=train.run_batch(net,cache,args,fs,table,draw,step)
            loss=args.aux*aux+main
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),4.)
        opt.step()
        if step%args.log_every==0 or step==args.until:
            dt=prior+time.perf_counter()-ready
            rec=dict(step=step,training_s=dt,loss=float(loss.detach()),aux=float(aux.detach()),
                     terms={k:float(v.detach()) for k,v in terms.items()})
            with (args.out/"history.jsonl").open("a") as hfile:
                hfile.write(json.dumps(rec,allow_nan=False)+"\n")
            print(rec,flush=True)
            net.save(args.out/f"model_{step:06d}.pt")
            torch.save(dict(step=step,training_s=dt,optimizer=opt.state_dict()),args.out/"resume.tmp")
            (args.out/"resume.tmp").replace(args.out/"resume.pt")
    write_json(args.out/"stage.json",dict(steps=args.until,setup_s=ready-tic,training_s=prior+time.perf_counter()-ready))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("start","out"):
        cli.add_argument("--"+name,required=True,type=Path)
    cli.add_argument("--data",type=Path,default=DEFAULT/"three.json")
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--resume",action="store_true")
    for name,val in dict(until=2600,warmup=1400,log_every=1300,seed=201126,width=112,batch=96,
                         boundary=32,observations=32,aux_batch=1024,bulk_sites=5120,layer_sites=1536,obs_sites=88000).items():
        cli.add_argument("--"+name.replace("_","-"),type=int,default=val)
    for name,val in dict(lr=.001,aux=1.,physics=.025,bc_weight=.3,div_weight=.25,observation_weight=.1,
                         layer_fraction=.25,layer_physics=.16,relax=.55,p_relax=.75).items():
        cli.add_argument("--"+name.replace("_","-"),type=float,default=val)
    fit(cli.parse_args())
