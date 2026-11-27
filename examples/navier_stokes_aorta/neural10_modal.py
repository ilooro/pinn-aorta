"""Refit the complete PINN using a neural geometry response to inlet acceleration."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .neural10_data import DEFAULT, load, sha, write_json
from .neural10_inertance import Inertance
from .neural10_model import LocalFlow
from . import neural10_train as train


class ModalFlow(LocalFlow):
    def __init__(self, cfg, st, harmonic):
        super().__init__(cfg,st["wall_vertices"],st["wall_faces"],st["table"],
                         st["lookup"],len(st["coefficients"]))
        self.inertance = Inertance(harmonic["centers"],harmonic["widths"])
        self.inertance.load_state_dict(harmonic)
        self.inertance.requires_grad_(False)
        self.load_state_dict(st,strict=False)

    def encode(self, xyz, distance=None):
        feat = super().encode(xyz,distance)
        # Retain high precision for this smooth, globally supported neural basis.
        chunks = xyz.double().split(512)
        feat["phi"] = torch.cat([self.inertance(x) for x in chunks]).to(xyz.dtype)
        feat["H"] = torch.cat([self.inertance.velocity_response(x) for x in chunks]).to(xyz.dtype)
        return feat

    def decode(self, feat, t):
        t = t.reshape(-1)
        modes, bubbles, gate = self.spatial(feat)
        wt, pt = self.temporal(t)
        a = self.temporal.anchors
        td = t.double()
        left,right,_ = self.temporal.segment(td)
        def chord(values):
            val = self.temporal.phase(td,values)
            at = self.temporal.phase(a,values)
            frac = (val-left.double()@at)/((right-left).double()@at)
            return (left*(1-frac[:,None])+right*frac[:,None]).to(t.dtype)
        stroke = chord(self.temporal.stroke)
        head = chord(self.temporal.lagged)
        qa, dqa = self.temporal.signal(a)
        q,dq = self.temporal.signal(td)
        delta = (self.temporal.curvature(t)[:,:,None]*bubbles).sum(1)
        ua = modes[:,:,:3]*gate[:,None,None]
        old_u = (wt[:,:,None]*ua).sum(1)
        # The pressure response supplies the irrotational part of acceleration.
        # A wall gate imposes no slip on the velocity output of the same PINN.
        d = feat["depth"]
        wall = -torch.expm1(-d/self.config["penetration_m"])
        u = (stroke[:,:,None]*ua).sum(1) + feat["H"]*(wall*(q.to(t.dtype)-stroke@qa.to(t.dtype)))[:,None]
        p = (head*modes[:,:,3]).sum(1)+feat["phi"]*(dq.to(t.dtype)-head@dqa.to(t.dtype))
        vel = torch.lerp(old_u,u,self.config["mix_u"])+delta[:,:3]*gate[:,None]
        pressure = torch.lerp((pt*modes[:,:,3]).sum(1),p,self.config["mix_p"])+delta[:,3]
        return torch.cat((vel,pressure[:,None]),1)

    def save(self,path):
        torch.save(dict(kind="neural10_modal",config=self.config,state=self.state_dict()),path)


def load_model(path,device="cpu"):
    ck = torch.load(path,map_location="cpu",weights_only=True)
    if ck["kind"]!="neural10_modal":
        raise ValueError("Expected a neural modal checkpoint")
    st = ck["state"]
    harmonic = {k.split(".",1)[1]:v for k,v in st.items() if k.startswith("inertance.")}
    return ModalFlow(ck["config"],st,harmonic).to(device).eval()


def fit(opt):
    tic = time.perf_counter()
    torch.manual_seed(opt.seed)
    torch.set_num_threads(2)
    ck = torch.load(opt.start, map_location="cpu",weights_only=True)
    harmonic = torch.load(opt.mode, map_location="cpu",weights_only=True)
    conf = dict(ck["config"],mix_u=opt.mix_u,mix_p=opt.mix_p,penetration_m=opt.penetration_m)
    net = ModalFlow(conf,ck["state"],harmonic).to(opt.device)
    xyz,values,depth,ids,geom,frames = load(opt.data)
    if list(frames)!=conf["frames"]:
        raise ValueError("Anchor frames differ")
    table = net.table.cpu().numpy()
    opt.out.mkdir(parents=True,exist_ok=False)
    opts = {k:str(v) if isinstance(v,Path) else v for k,v in vars(opt).items()}
    write_json(opt.out/"config.json", dict(options=opts,model=conf,
            start_sha256=sha(opt.start),mode_sha256=sha(opt.mode),data_sha256=sha(opt.data),source_sha256=sha(Path(__file__)),
            optimizer="Adam, full velocity-pressure momentum, divergence, independent BCs and permitted observations"))
    draw = train.pools(geom,ids,depth,opt)
    np.savez_compressed(opt.out/"split.npz",**draw)
    cache = train.build_cache(net,geom,xyz,values,draw,opt.device)
    adam = torch.optim.Adam([dict(params=[net.coefficients],lr=opt.lr),dict(params=[net.bubbles],lr=opt.bubble_lr)])
    ready = time.perf_counter()
    for step in range(1,opt.steps+1):
        adam.zero_grad(set_to_none=True)
        loss,stats = train.run_batch(net,cache,opt,frames,table,draw,step)
        loss.backward()
        adam.step()
    net.save(opt.out/"model.pt")
    write_json(opt.out/"stage.json",dict(steps=opt.steps,setup_s=ready-tic,optimization_s=time.perf_counter()-ready,
                                          last={k:float(v.detach()) for k,v in stats.items()}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out","start","mode"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--data",type=Path,default=DEFAULT/"three.json")
    p.add_argument("--device",default="cuda")
    for key,val in dict(steps=30,seed=201126,batch=192,boundary=64,observations=512,obs_sites=16384,
                        bulk_sites=4096,layer_sites=1536).items():
        p.add_argument("--"+key.replace("_","-"),type=int,default=val)
    for key,val in dict(mix_u=1.,mix_p=1.,penetration_m=.00025,lr=.0002,bubble_lr=.003,
                        physics=.04,observation_weight=1.,bc_weight=1.,div_weight=.3,
                        layer_fraction=.25,layer_physics=.25).items():
        p.add_argument("--"+key.replace("_","-"),type=float,default=val)
    fit(p.parse_args())
