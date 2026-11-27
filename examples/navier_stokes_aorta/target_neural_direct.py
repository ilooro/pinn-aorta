"""Direct 4D feedforward velocity PINN, trained with independent inlet and NS."""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from .interval_training import DT, NU, FRAME_IDS, atomic_save, safe_times
from .target_neural import Flow, make_data, tensor
from .three_frame_prepare import sha


class Direct(nn.Module):
    def __init__(self,base,width=112,lift=True):
        super().__init__()
        self.space=Flow(base,width)
        self.space.net=nn.Identity()
        self.ref=self.space.ref
        self.lift=lift
        self.register_buffer("center",torch.tensor([-.017,.005,-.071]))
        self.register_buffer("scale",torch.tensor([.022,.020,.043]))
        self.register_buffer("freq",torch.randn(3,32)*torch.linspace(.7,7,32))
        self.register_buffer("anchor_t",torch.tensor(self.ref.anchors,dtype=torch.float32))
        self.mlp=nn.Sequential(nn.Linear(74,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
                               nn.Linear(width,width),nn.SiLU(),nn.Linear(width,width),nn.SiLU(),
                               nn.Linear(width,4))
        self.cache=OrderedDict()

    def temporal(self,t):
        tau,lin,_,q,br=self.ref.time_weights(t)
        return torch.stack((2*tau-1,q,2*(q-lin@self.ref.time_weights(self.anchor_t)[3]),
                            torch.sin(np.pi*tau)),1)

    def field(self,feat,tfeat):
        x=(feat[:,:3]-self.center)/self.scale
        f=x@self.freq
        d=feat[:,3:4]
        coords=torch.cat((x,f.sin(),f.cos(),torch.tanh(d/.00035),torch.tanh(d/.0013),
                          torch.tanh(d/.004),tfeat),1)
        raw=self.mlp(coords)
        return raw[:,:3]*(-torch.expm1(-d/.00037)),raw[:,3].tanh()*.16

    def forward(self,xyzt):
        xyz=np.ascontiguousarray(xyzt[:,:3].detach().cpu().numpy(),dtype="f4")
        key=hashlib.blake2b(xyz,digest_size=12).digest()
        if key not in self.cache:
            f,u,p=self.space.spatial(xyz)
            ua=torch.stack([self.field(f,self.temporal(t.expand(len(f))))[0] for t in self.anchor_t],1)
            self.cache[key]=(f,u-ua,p)
            if len(self.cache)>64: self.cache.popitem(last=False)
        f,uc,p=self.cache[key]
        t=xyzt[:,3]
        u,extra=self.field(f,self.temporal(t))
        _,w,_,_,_=self.ref.time_weights(t)
        if self.lift:
            u=u+(uc*w[:,:,None]).sum(1)
        _,_,pw,ew=self.space.weights(t)
        return torch.cat((u,((p*pw).sum(1)+extra*ew[:,::2].sum(1))[:,None]),1)


def load_model(checkpoint,device="cpu",lift=True):
    st=torch.load(checkpoint,weights_only=True,map_location="cpu")
    model=Direct(st["base"],st["width"],lift)
    model.mlp.load_state_dict(st["mlp"])
    model.freq.copy_(st["freq"])
    return model.to(device).eval()


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    out=args.output
    out.mkdir(parents=True,exist_ok=args.resume)
    dev=args.device
    start=time.perf_counter()
    unused,base,data,hashes=make_data(args,out)
    del unused
    model=Direct(base,args.width).to(dev)
    opt=torch.optim.Adam(model.mlp.parameters(),lr=.0015)
    def state():
        return dict(base=base,width=args.width,mlp=model.mlp.state_dict(),freq=model.freq)
    cfg=dict(kind="direct spatial-temporal feedforward, physical FD NS residual",
             frames=args.frames,seed=args.seed,width=args.width,inputs=hashes,code=sha(Path(__file__)))
    first=prev=0
    if args.resume:
        if json.loads((out/"config.json").read_text())!=cfg: raise ValueError("Different configuration")
        st=torch.load(out/"resume.pt",weights_only=True,map_location=dev)
        model.mlp.load_state_dict(st["mlp"]);opt.load_state_dict(st["opt"])
        first,prev=st["step"],st["elapsed"]
    else:
        atomic_save(state(),out/"initial.pt")
        (out/"config.json").write_text(json.dumps(cfg,indent=2))
    ready=time.perf_counter()
    k=len(model.anchor_t)
    print("initialized",args.frames,"in",ready-start,flush=True)
    for step in range(first+1,args.until+1):
        rng=np.random.default_rng(np.random.SeedSequence([args.seed,step]))
        def draw(n,b):
            return torch.as_tensor(rng.integers(n,size=b,dtype=np.int64),device=dev)
        def times(n,stencil=False):
            return tensor(safe_times(rng,n,args.frames,stencil),dev)
        o=torch.cat([data[g][draw(len(data[g]),n)] for g,n in (("core_id",288),("wall_id",144))])
        oid=draw(k,len(o))
        fo=data["train"][o];ta=model.anchor_t[oid]
        si=[draw(len(data[r][0]),b) for r,b in (("bulk",224),("layer",48))]
        cf,_,pa,h=(torch.cat([data[r][i][ix] for r,ix in zip(("bulk","layer"),si)]) for i in range(4))
        n=len(cf)
        tin=times(96);ii=draw(len(data["inlet"][0]),len(tin))
        to=times(48);oi=draw(len(data["outlet"][0]),len(to))
        t=times(n,True)
        ft=torch.cat((fo,cf.flatten(0,1),cf[:,0],cf[:,0],data["inlet"][0][ii],data["outlet"][0][oi]))
        tv=torch.cat((ta,t.repeat_interleave(7),t+DT,t-DT,tin,to))
        uv,pc=model.field(ft,model.temporal(tv))
        obs,us,up,um,ui,_=uv.split((len(o),7*n,n,n,len(tin),len(to)))
        _,cp,_,_,_,op=pc.split((len(o),7*n,n,n,len(tin),len(to)))
        u=us.reshape(n,7,3);cp=cp.reshape(n,7)
        _,_,pw,ew=model.space.weights(t)
        p=(pa*pw[:,None]).sum(-1)+cp*ew[:,::2].sum(1,keepdim=True)
        gradp=(p[:,1:4]-p[:,4:])/(2*h[:,None])
        jac=(u[:,1:4]-u[:,4:])/(2*h[:,None,None])
        lap=((u[:,1:4]-u[:,:1])+(u[:,4:]-u[:,:1])).sum(1)/h[:,None]**2
        residual=(up-um)/(2*DT)+(u[:,0,:,None]*jac).sum(1)+gradp-NU*lap
        div=jac.diagonal(dim1=1,dim2=2).sum(1)
        def penalty(x):
            return (2*(torch.sqrt(x*x+1)-1)).mean()
        momentum=penalty(residual[:224]/12)+.12*penalty(residual[224:]/60)
        divergence=penalty(div[:224]/32)+.12*penalty(div[224:]/85)
        obsloss=((obs-data["truth"][o,oid])/.3).square().mean()
        inlet_target=torch.zeros_like(ui)
        inlet_target[:,2]=model.ref.time_weights(tin)[3]*data["inlet_shape"][ii]
        iloss=((ui-inlet_target)/.3).square().mean()
        _,_,pw,ew=model.space.weights(to)
        oloss=((pw*data["outlet"][2][oi]).sum(1)+ew[:,::2].sum(1)*op).square().mean()
        weight=.065*min(1,max(0,step-200)/1800)
        loss=obsloss+.65*iloss+weight*(momentum+divergence)+oloss+.01*cp.square().mean()
        opt.param_groups[0]["lr"]=.00145 if step<2400 else .0007 if step<6000 else .00035
        opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(model.mlp.parameters(),3.);opt.step()
        if step%500==0 or step==args.until:
            elapsed=prev+time.perf_counter()-ready
            values=[float(a.detach()) for a in (loss,obsloss,iloss,momentum,divergence)]
            if not np.isfinite(values).all(): raise ValueError("Nonfinite training")
            line=dict(step=step,elapsed=elapsed,loss=values[0],observation=values[1],inlet=values[2],
                      momentum=values[3],divergence=values[4])
            print(line,flush=True)
            with (out/"history.jsonl").open("a") as f: f.write(json.dumps(line)+"\n")
            atomic_save(dict(mlp=model.mlp.state_dict(),opt=opt.state_dict(),step=step,elapsed=elapsed),out/"resume.pt")
        if step in (500,2000,6000,12000) or step==args.until: atomic_save(state(),out/f"model_{step:06d}.pt")
    (out/"stage.json").write_text(json.dumps(dict(step=args.until,prep=ready-start,training=elapsed),indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames",choices=FRAME_IDS,default="two")
    p.add_argument("--device",default="cuda")
    p.add_argument("--width",type=int,default=112)
    p.add_argument("--seed",type=int,default=241119)
    p.add_argument("--until",type=int,required=True)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--potential",type=Path)
    p.add_argument("--output",type=Path,required=True)
    with threadpool_limits(limits=2): train(p.parse_args())
