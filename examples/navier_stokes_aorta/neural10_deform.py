"""Neural deformation of overlapping spatial spline units between allowed observations."""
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


class DeformFlow(LocalFlow):
    def __init__(self,cfg,st):
        super().__init__(cfg, st["wall_vertices"],st["wall_faces"],st["table"],st["lookup"],len(st["coefficients"]))
        self.load_state_dict(st,strict=False)
        self.coefficients.requires_grad_(False)
        self.bubbles.requires_grad_(False)
        self.shift = nn.Parameter(torch.zeros(self.coarse.size,len(cfg["frames"])-1,2,3))
        self.rescale = nn.Parameter(torch.zeros(self.coarse.size,len(cfg["frames"])-1,3))

    def encode(self, xyz, distance=None):
        f=super().encode(xyz,distance)
        modes,bubbles,gate=self.spatial(f)
        return dict(x=xyz,depth=f["depth"],g=gate,m=modes,b=bubbles,ci=f["ci"],cw=f["cw"])

    def ud(self, x, d, phase):
        idx,w=self.grid(x)
        val=self.coefficients[self.lookup[idx].long(),:,phase[:,None],:3]
        aim=torch.bmm(w[:,None,:],val.flatten(2)).reshape(-1,2,3)
        mixed=torch.lerp(aim[:,0],aim[:,1],torch.exp(-d/.00045)[:,None])
        return mixed*torch.tanh(d/.00045)[:,None]

    def motions(self,f,seg):
        ids=torch.arange(len(seg),device=seg.device)
        motion=self._combine(self.shift,f["ci"],f["cw"])[ids,seg]
        return self.config["max_shift"]*torch.tanh(motion)

    def decode(self,f,t):
        left,right,s=self.temporal.segment(t.double())
        j=left.argmax(1)
        a=s.float()[:,None]
        moves=self.motions(f,j)
        # Both end deformations approximate their inverse by the paired
        # backward/forward map. Use the displacement from the opposite frame.
        # Near a wall the gate and shear-depth coordinate follow the query.
        x,d=f["x"],f["depth"]
        left_u=self.ud(x+a*moves[:,1],d,j)
        right_u=self.ud(x+(1-a)*moves[:,0],d,j+1)
        q,_=self.temporal.signal(t)
        qa,_=self.temporal.signal(self.temporal.anchors)
        qlin=(1-s)*qa[j]+s*qa[j+1]
        gain=(1+self.config["gain"]*(q/qlin-1)).float()
        u=torch.lerp(left_u,right_u,a)*gain[:,None]
        curvature=self.temporal.curvature(t)
        fix=(curvature[:,:,None]*self._combine(self.rescale,f["ci"],f["cw"])).sum(1)
        u=u+f["g"][:,None]*(self.config["max_delta"]*torch.tanh(fix))
        _,wp=self.temporal(t)
        p=(wp*f["m"][:,:,3]).sum(1)+(curvature*f["b"][:,:,3]).sum(1)
        return torch.cat((u,p[:,None]),1)

    def save(self,path):
        tmp=path.with_suffix(".tmp")
        torch.save(dict(kind="neural10_deform",config=self.config,state=self.state_dict()),tmp)
        tmp.replace(path)


def load_model(path,device="cpu"):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["kind"]!="neural10_deform":
        raise ValueError("Expected deformable PINN checkpoint")
    net=DeformFlow(ck["config"],ck["state"])
    net.load_state_dict(ck["state"])
    return net.to(device).eval()


def alignment(net,cache,rng,args):
    ix=torch.as_tensor(rng.integers(len(cache["target"]),size=args.reg_batch),device=args.device)
    seg=torch.as_tensor(rng.integers(len(net.temporal.anchors)-1,size=len(ix)),device=args.device)
    side=torch.as_tensor(rng.integers(2,size=len(ix)),device=args.device)
    f=train.select(cache["obs"],ix)
    rows=torch.arange(len(ix),device=ix.device)
    move=net.motions(f,seg)[rows,side]
    x=f["x"]+move
    predicted=net.ud(x,f["depth"],seg+1-side)
    truth=cache["target"][ix,seg+side,:3]
    qa,_=net.temporal.signal(net.temporal.anchors)
    # The observed end states have markedly different flow rates. Compare
    # normalized vectors and their direction with a small low-speed floor.
    a=truth/qa[seg+side,None].float()
    b=predicted/qa[seg+1-side,None].float()
    def norm(u): return u/(u.square().sum(1,keepdim=True)+.06**2).sqrt()
    match=torch.nn.functional.smooth_l1_loss(a,b,beta=.08)+.3*torch.nn.functional.smooth_l1_loss(norm(a),norm(b),beta=.2)
    ci,cw=net.coarse(x)
    reverse=net.motions(dict(ci=ci,cw=cw),seg)[rows,1-side]
    inv=((move+reverse)/net.config["max_shift"]).square().mean()
    grid=net.shift.reshape(*net.coarse.shape,-1)
    smooth=sum(torch.diff(grid,dim=i).square().mean() for i in range(3))
    return match+.12*inv+args.smooth*smooth+.018*(move/net.config["max_shift"]).square().mean()


def fit(args, constructor=DeformFlow, initialize=None):
    tic=time.perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    ck=torch.load(args.start,map_location="cpu",weights_only=True)
    if ck["kind"]!="neural10_spline":
        raise ValueError("Expected allowed neural spatial weights")
    cfg=dict(ck["config"],max_shift=args.max_shift,gain=args.gain,max_delta=args.max_delta)
    net=constructor(cfg,ck["state"]).to(args.device)
    args.out.mkdir(parents=True,exist_ok=args.resume)
    opts={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
          if k not in ("resume","until","log_every","device")}
    config=dict(options=opts,start_sha256=sha(args.start),data_sha256=sha(args.data),source_sha256=sha(Path(__file__)),
                hypothesis="Bidirectional cubic neural displacement fits normalized vectors at permitted endpoint pairs; full PINN NS and BC fine-tuning")
    xyz,y,d,ids,geom,frames=load(args.data)
    if list(frames)!=cfg["frames"]:
        raise ValueError("Model and observed frame sets differ")
    if initialize is not None:
        import inspect
        config["initializer_sha256"]=sha(Path(inspect.getfile(initialize)))
        initialize(net,xyz,y,d,args)
    draw=train.pools(geom,ids,d,args)
    opt=torch.optim.Adam([dict(params=[net.shift],lr=args.lr),dict(params=[net.rescale],lr=args.eta)])
    first=0
    prior=0.
    if args.resume:
        if read_json(args.out/"config.json")!=config:
            raise ValueError("Changed parameters")
        st=torch.load(args.out/"resume.pt",map_location=args.device,weights_only=True)
        first,prior=st["step"],st["training_s"]
        fitted=torch.load(args.out/f"model_{first:06d}.pt",map_location=args.device,weights_only=True)
        net.load_state_dict(fitted["state"])
        opt.load_state_dict(st["optimizer"])
    else:
        write_json(args.out/"config.json",config)
        np.savez_compressed(args.out/"split.npz",**draw)
    cache=train.build_cache(net,geom,xyz,y,draw,args.device)
    table=net.table.detach().cpu().numpy()
    ready=time.perf_counter()
    print(f"Deformation training ready in {ready-tic:.1f}s",flush=True)
    for step in range(first+1,args.until+1):
        rng=np.random.default_rng(np.random.SeedSequence((args.seed,step,7)))
        reg=alignment(net,cache,rng,args)
        loss=reg
        fields={}
        if step>args.registration:
            main,fields=train.run_batch(net,cache,args,frames,table,draw,step)
            loss=main+args.match*reg
            opt.param_groups[0]["lr"]=args.lr*.12
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step%args.log_every==0 or step==args.until:
            seconds=prior+time.perf_counter()-ready
            rec=dict(step=step,training_s=seconds,loss=float(loss.detach()),registration=float(reg.detach()),
                     terms={k:float(v.detach()) for k,v in fields.items()})
            with (args.out/"history.jsonl").open("a") as h:
                h.write(json.dumps(rec,allow_nan=False)+"\n")
            print(rec,flush=True)
            net.save(args.out/f"model_{step:06d}.pt")
            torch.save(dict(optimizer=opt.state_dict(),step=step,training_s=seconds),args.out/"resume.tmp")
            (args.out/"resume.tmp").replace(args.out/"resume.pt")
    write_json(args.out/"stage.json",dict(steps=args.until,setup_s=ready-tic,training_s=prior+time.perf_counter()-ready))


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("out","start"):
        p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--data",type=Path,default=DEFAULT/"three.json")
    p.add_argument("--device",default="cuda")
    p.add_argument("--resume",action="store_true")
    for name,val in dict(until=650,registration=550,log_every=600,seed=201126,batch=96,boundary=32,
                         observations=64,reg_batch=1536,bulk_sites=4096,layer_sites=1536,obs_sites=120000).items():
        p.add_argument("--"+name.replace("_","-"),type=int,default=val)
    for name,val in dict(lr=.012,eta=.001,smooth=1.,match=1.,physics=.0025,bc_weight=.06,
                         div_weight=.3,observation_weight=.1,layer_fraction=.25,layer_physics=.2,
                         max_shift=.009,max_delta=.02,gain=.65).items():
        p.add_argument("--"+name.replace("_","-"),type=float,default=val)
    return p


if __name__=="__main__":
    fit(parser().parse_args())
