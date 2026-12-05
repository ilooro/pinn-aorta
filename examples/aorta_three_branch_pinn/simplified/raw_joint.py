"""Ablate neural recoding by updating the existing spline readout and jet directly."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..neural10_data import read_json, sha, verify, write_json
from ..neural_pinn.train import prepare_sites, physics
from ..noisy_anchors.data import load_noisy
from .field import GlobalFlow


def run(data, source, out, steps=18, device="cuda"):
    tic=perf_counter()
    if steps < 1 or out.exists():
        raise ValueError("Expected a positive step count and a new output directory")
    torch.set_num_threads(2)
    seed=20261123
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    xyz, obs, depth, _, geom, frames=load_noisy(data)
    sd=torch.load(source,map_location="cpu",weights_only=True)
    cfg,st=sd["config"],sd["state"]
    manifest=sha(data/"manifest.json")
    if "noisy_manifest_sha256" in cfg:
        parent = read_json(source.with_name("freeze.json"))
        verify(source, parent["model_sha256"])
        if parent["noisy_manifest_sha256"] != manifest or cfg["noisy_manifest_sha256"]!=manifest:
            raise ValueError("Jet and observation bundle differ")
    elif (sha(source)!="66c234507fa6f3b00fb7ab0730ad096d53aa288a7152adbb85de080346b8fedb"
          or manifest!="93d71336373d809e5e23b1687915a8ba74d5976c5a17e5a6961f9695477b7679"):
        raise ValueError("Unexpected original clean initialization")
    out.mkdir(parents=True, exist_ok=False)
    cfg=dict(cfg,regional_floor=0., cap=json.loads((data/"outlet_gate.json").read_text()))
    model=GlobalFlow(cfg,st,st["active"],st["jet_mlp.positions"],st["jet_mlp.output_scale"])
    diff=model.load_state_dict(st,strict=False)
    if set(diff.missing_keys)!={"cap.vertices","cap.faces"} or diff.unexpected_keys:
        raise ValueError(diff)
    model.coefficients.requires_grad_(True)
    model.to(device).train()
    options=argparse.Namespace(mode="three",device=device,sites=2048)
    feat,h,x,h_np,details=prepare_sites(model,options,rng,geom,frames)
    scales=np.sqrt(np.mean(obs.astype("f8")**2,axis=0)).astype("f4").clip(.001)
    opt=torch.optim.Adam([model.coefficients,*model.jet_mlp.parameters()],lr=2e-5)
    tensor=lambda x:torch.as_tensor(x,device=device,dtype=torch.float32)
    all_times,history=[],[]
    for step in range(steps):
        ids=torch.as_tensor(rng.integers(len(h),size=96),device=device)
        t=rng.uniform(4.10,4.20,96)
        t[:11]=np.arange(410,421)/100
        all_times.append(t)
        mom,div=physics(model,feat,h,ids,torch.as_tensor(t,device=device))
        ix=rng.integers(len(xyz),size=256)
        fi=rng.integers(3,size=len(ix))
        at=torch.as_tensor(np.asarray(frames)[fi]/100.,device=device)
        pred=model.decode(model.encode(tensor(xyz[ix])),at)
        err=(pred-tensor(obs[ix,fi]))/tensor(scales[fi])
        data_loss=torch.nn.functional.smooth_l1_loss(err,torch.zeros_like(err),beta=.15)
        ii=rng.integers(len(geom["inlet_xyz"]),size=64)
        tbc=torch.as_tensor(rng.uniform(4.10,4.20,len(ii)),device=device)
        u=model.decode(model.encode(tensor(geom["inlet_xyz"][ii])),tbc)[:,:3]
        target=torch.zeros_like(u)
        target[:,2]=tensor(geom["inlet_shape"][ii].reshape(-1))*model.temporal.signal(tbc)[0].float()
        bc=((u-target)/.15).square().mean()
        loss=data_loss+.04*bc+.025*(mom+.8*div)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite joint objective")
        loss.backward()
        opt.step()
        history.append([step+1,data_loss.item(),mom.item(),div.item(),bc.item()])
    np.savez_compressed(out/"collocation.npz",xyz=x,h=h_np,time_s=np.stack(all_times))
    torch.save(dict(kind="global_anchor_pinn",config=cfg,state=model.cpu().state_dict()),out/"model.tmp")
    (out/"model.tmp").replace(out/"model.pt")
    write_json(out/"config.json",dict(steps=steps,source=str(source),source_sha256=sha(source),
               manifest_sha256=manifest,seed=seed,physics=details,elapsed_s=perf_counter()-tic))
    write_json(out/"history.json",history)
    write_json(out/"freeze.json",dict(model_sha256=sha(out/"model.pt"),config_sha256=sha(out/"config.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--steps",type=int,default=18)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    run(a.data,a.source,a.out,a.steps,a.device)
