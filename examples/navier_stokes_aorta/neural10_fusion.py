"""A single PINN with Eulerian and moving-coordinate branches, coupled by the full-field residual."""
import argparse
import io
from pathlib import Path
from time import perf_counter
import importlib

import numpy as np
import torch
from torch import nn

from .neural10_data import SOURCE, sha, write_json


def branch(module,source,device):
    if not module.startswith("neural10_") or not module.replace("_","").isalnum():
        raise ValueError("Expected a local neural field loader")
    return importlib.import_module("."+module,__package__).load_model(source,device)


class Fusion(nn.Module):
    def __init__(self,first,second,prior):
        super().__init__()
        self.first,self.second=first,second
        self.gate=nn.Parameter(torch.zeros(4))
        self.register_buffer("prior",torch.tensor(prior,dtype=torch.float32))

    def mix(self,x,a,b):
        mid=((x[:,2]+.075)/.021).square()
        jet=torch.exp(-.5*mid)
        tau=(x[:,3]-4.15)*20
        speed=torch.linalg.vector_norm((a[:,:3]+b[:,:3])*.5,dim=1)
        feats=torch.stack((torch.ones_like(tau),jet,tau*jet,torch.tanh(speed/.7)),1)
        w=torch.sigmoid(feats@(self.gate+self.prior))[:,None]
        return torch.cat((torch.lerp(a[:,:3],b[:,:3],w),.75*a[:,3:]+.25*b[:,3:]),1)

    def forward(self,x):
        return self.mix(x,self.first(x),self.second(x))


def load_model(path,device="cpu"):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    parts=[branch(m,io.BytesIO(b),device) for m,b in zip(ck["modules"],ck["branches"])]
    net=Fusion(*parts,ck["prior"]).to(device)
    net.gate.data.copy_(ck["gate"])
    return net.eval()


def train(o):
    tic=perf_counter()
    torch.set_num_threads(2)
    o.out.mkdir(parents=True,exist_ok=False)
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in vars(o).items()}
    write_json(o.out/"config.json",dict(options=cfg,code_sha256=sha(Path(__file__)),initial_sha256=[sha(o.first),sha(o.second)],
              hypothesis="Blend coordinate and characteristic neural outputs according to speed and position, train against momentum and incompressibility"))
    mods=[o.first_module,o.second_module]
    files=[o.first,o.second]
    nets=[branch(m,p,o.device) for m,p in zip(mods,files)]
    net=Fusion(*nets,o.prior).to(o.device)
    def checkpoint(path):
        torch.save(dict(modules=mods,branches=[p.read_bytes() for p in files],prior=o.prior,gate=net.gate.detach().cpu()),path)
    rng=np.random.default_rng(o.seed)
    with np.load(SOURCE/"data/geometry.npz") as g, np.load(SOURCE/"data/stencil_mask.npz") as st:
        xyz,h=[],[]
        for key,num in (("bulk",o.sites),("layer",o.sites//4)):
            ids=rng.choice(np.flatnonzero(st[key+"_valid"]),num,replace=False)
            xyz.extend(g[key+"_xyz"][ids])
            h.extend(st[key+"_h_m"][ids])
    x,h=np.asarray(xyz),np.asarray(h)
    t=rng.uniform(4.10,4.20,len(x)).astype("f4")
    t[:11]=np.arange(410,421)/100
    dx=h[:,None,None]*np.eye(3,dtype="f4")[None]
    coords=np.concatenate((x[:,None],x[:,None]+dx,x[:,None]-dx,x[:,None],x[:,None]),1)
    ts=np.tile(t[:,None],(1,9))
    ts[:,7]=np.maximum(4.10,t-.00020)
    ts[:,8]=np.minimum(4.20,t+.00020)
    np.savez_compressed(o.out/"collocation.npz",xyz=x,h=h,t=t,ts=ts)
    q=torch.tensor(np.concatenate((coords,ts[:,:,None]),2),device=o.device,dtype=torch.float32).reshape(-1,4)
    with torch.no_grad():
        a,b=[torch.cat([f(z) for z in q.split(640)]) for f in nets]
    ts=torch.tensor(ts,device=o.device)
    hh=torch.tensor(h,device=o.device)
    def loss():
        v=net.mix(q,a,b).double().reshape(-1,9,4)
        jac=(v[:,1:4]-v[:,4:7])/(2*hh[:,None,None])
        lap=((v[:,1:4]-v[:,:1])+(v[:,4:7]-v[:,:1])).sum(1)/hh[:,None].square()
        ut=(v[:,8,:3]-v[:,7,:3])/(ts[:,8]-ts[:,7])[:,None]
        mom=ut+(v[:,0,:3,None]*jac[:,:,:3]).sum(1)+jac[:,:,3]-3.365e-6*lap[:,:3]
        div=jac[:,:,:3].diagonal(dim1=1,dim2=2).sum(1)
        robust=lambda z:(torch.sqrt(1+z*z)-1).mean()
        n=o.sites
        energy=robust(mom[:n]/15)+.35*robust(div[:n]/35)+.15*robust(mom[n:]/80)+.04*robust(div[n:]/85)
        return energy+o.penalty*net.gate.square().mean()
    before=float(loss().detach())
    optimizer=torch.optim.Adam([net.gate],lr=o.lr)
    for _ in range(o.steps):
        optimizer.zero_grad()
        loss().backward()
        optimizer.step()
    checkpoint(o.out/"model.pt")
    write_json(o.out/"stage.json",dict(initial_loss=before,final_loss=float(loss().detach()),gain=net.gate.detach().cpu().tolist(),elapsed_s=perf_counter()-tic))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("first","second","out"):
        p.add_argument(k,type=Path)
    p.add_argument("--first-module",default="neural10_model")
    p.add_argument("--second-module",default="neural10_charhermite")
    p.add_argument("--prior",nargs=4,type=float,default=[0.,0.,0.,0.])
    p.add_argument("--penalty",type=float,default=.5)
    p.add_argument("--lr",type=float,default=.015)
    p.add_argument("--sites",type=int,default=1200)
    p.add_argument("--steps",type=int,default=60)
    p.add_argument("--seed",type=int,default=201155)
    p.add_argument("--device",default="cuda")
    train(p.parse_args())
