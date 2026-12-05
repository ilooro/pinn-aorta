"""Fine-tune an existing three-branch neural PINN on its own pressure Poisson residual."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from ..neural10_data import read_json, sha, verify, write_json
from ..neural_pinn.field import load_model
from ..neural_pinn.train import NU, avoid_hidden_times, derivative_time_step, prepare_sites, replace_file
from .data import load_noisy
from .train import GEOMETRY_HASHES, JET_GEOM, SLOPE_GEOM, guard_reads


class PressureCode(nn.Module):
    """Temporarily permit code movement along the reference decoder's velocity null space."""

    def __init__(self,head):
        super().__init__()
        self.original = head.code
        x = self.original.weight.mean(0).detach().requires_grad_()
        def velocity(z):
            y = (head.net(z)*head.scale+head.center).reshape(head.shape)
            return y[..., :3].flatten()
        jac = torch.autograd.functional.jacobian(velocity,x)
        _,_,vt = torch.linalg.svd(jac,full_matrices=True)
        self.register_buffer("directions",vt[jac.shape[0]:].contiguous())
        if not len(self.directions):
            raise ValueError("The main code has no free pressure directions")
        self.delta = nn.Embedding(len(self.original.weight),len(self.directions),device=x.device)
        self.delta.weight.data.zero_()

    @property
    def weight(self):
        return self.original.weight+self.delta.weight @ self.directions

    def forward(self,ids):
        return self.original(ids)+self.delta(ids) @ self.directions

    def merge(self):
        with torch.no_grad():
            self.original.weight.copy_(self.weight)
        return self.original


def pressure_stage(net):
    net.requires_grad_(False)
    net.main.code=PressureCode(net.main)
    handles=[]
    for layer in (net.main.net[-1],net.slope.net[-1],net.jet_mlp.readout):
        for p in layer.parameters():
            p.requires_grad_(True)
            mask=torch.zeros_like(p)
            mask[3::4]=1.
            handles.append(p.register_hook(lambda grad,mask=mask:grad*mask))
    return handles


def raw(net,feat,h,ids,t):
    f={k:v[ids].flatten(0,1) for k,v in feat.items()}
    val=net.decode(f,t.repeat_interleave(7)).double().reshape(len(ids),7,4)
    dx=h[ids,None,None].double()
    c=val[:,0]
    grad=(val[:,1:4]-val[:,4:7])/(2*dx)
    lap=((val[:,1:4]-c[:,None])+(val[:,4:7]-c[:,None])).sum(1)/dx[:,0].square()
    return c,grad,lap


def robust(r):
    return (2*(torch.sqrt(1+r.square())-1)).mean()


def train(a):
    start=perf_counter()
    a.out.mkdir(parents=True,exist_ok=a.resume)
    files=[a.start,a.start.with_name("freeze.json"),JET_GEOM,SLOPE_GEOM,*a.data.glob("*.npz"),
           a.data/"manifest.json",a.data/"outlet_gate.json"]
    reads=guard_reads(files,a.out)
    frozen=read_json(files[1])
    verify(a.start,frozen["model_sha256"])
    for p in (JET_GEOM,SLOPE_GEOM):
        verify(p,GEOMETRY_HASHES[p])
    if frozen["noisy_manifest_sha256"]!=sha(a.data/"manifest.json"):
        raise ValueError("An explicitly frozen noisy-only neural checkpoint is required")
    cfg=dict(options={k:str(v.resolve()) if isinstance(v,Path) else v for k,v in vars(a).items()
                      if k not in ("resume","stop_after","out")},seed=a.seed,source_sha256=sha(a.start),
             noisy_manifest_sha256=frozen["noisy_manifest_sha256"],code_sha256=sha(Path(__file__)),
             hypothesis="A Poisson-constrained neural pressure readout reduces interior momentum-gradient errors.")
    if a.resume and read_json(a.out/"config.json")!=cfg:
        raise ValueError("Resume options, source or code changed")
    write_json(a.out/"config.json",cfg)
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    tor=lambda x:torch.as_tensor(x,dtype=torch.float32,device=a.device)
    net=load_model(a.start,a.device).train()
    xyz,obs,depth,_,geom,frames=load_noisy(a.data)
    a.mode="three"
    feat,h,x,_,audit=prepare_sites(net,a,np.random.default_rng(a.seed),geom,frames)
    dist=feat["depth"][:,0].cpu().numpy()
    good=np.flatnonzero((h.cpu().numpy()>=a.min_h_mm/1000) & (dist>=a.min_depth_mm/1000))
    if len(good)<10:
        raise ValueError("Too few admissible interior Poisson stencils")
    write_json(a.out/"collocation.json",dict(**{k:v for k,v in audit.items() if k!="time_sampling"},
               interior_poisson_sites=len(good),pressure_h_min_m=a.min_h_mm/1000,
               pressure_depth_min_m=a.min_depth_mm/1000,time_sampling="anchors and uniformly sampled continuous times with hidden-frame guard"))
    np.savez_compressed(a.out/"sites.npz",xyz=x,h=h.cpu().numpy(),poisson_index=good)
    wall=np.flatnonzero(depth<.0005)
    scales=tor(np.sqrt(np.mean(obs.astype("f8")**2,axis=0)))
    ix_audit=torch.as_tensor(good[:min(len(good),128)],device=a.device)
    tt_audit=torch.tensor(np.resize(np.array([4.10,4.15,4.20]),len(ix_audit)),device=a.device)
    def snapshot():
        with torch.no_grad():
            _,g,_=raw(net,feat,h,ix_audit,tt_audit)
            return g[:,:,3].detach().cpu()
    initial_gradient=snapshot()
    state=torch.load(a.out/"resume.pt",weights_only=True,map_location="cpu") if a.resume else None
    first=state["step"] if state else 0
    history=state["history"] if state else []
    audits=state["audits"] if state else {}
    if state and first>=a.p_steps:
        net.requires_grad_(True)
        phase="joint"
        handles=[]
    else:
        handles=pressure_stage(net)
        phase="pressure"
    def optimizer(stage):
        learnable=[p for p in net.parameters() if p.requires_grad]
        return torch.optim.Adam(learnable,lr=a.p_lr if stage=="pressure" else a.joint_lr)
    opt=optimizer(phase)
    if state:
        net.load_state_dict(state["weights"])
        opt.load_state_dict(state["optimizer"])
    total=a.p_steps+a.j_steps
    for step in range(first,total):
        rng=np.random.default_rng(a.seed+7000+step)
        count=a.batch if phase=="pressure" else a.batch//2
        interior=rng.choice(good,count)
        ids=np.r_[interior,rng.integers(len(h),size=a.batch-count)]
        ids=torch.as_tensor(ids,device=a.device)
        time=rng.uniform(4.10,4.20,size=a.batch)
        time[:max(3,count//2)]=np.resize(np.array(frames)/100,max(3,count//2))
        t=torch.as_tensor(avoid_hidden_times(time,check_derivative=True),device=a.device)
        c,g,lap=raw(net,feat,h,ids,t)
        grad=g[:count,:,:3]
        if phase=="pressure":
            grad=grad.detach()
        contraction=(grad*grad.transpose(1,2)).sum((1,2))
        poisson=robust((lap[:count,3]+contraction)/a.p_scale)
        draw=np.r_[rng.integers(len(xyz),size=a.data_batch//2),rng.choice(wall,a.data_batch-a.data_batch//2)]
        f=rng.integers(len(frames),size=len(draw))
        measurements=net.decode(net.encode(tor(xyz[draw]),tor(depth[draw])),torch.as_tensor(np.asarray(frames)[f]/100,device=a.device))
        residual=(measurements-tor(obs[draw,f]))/scales[f]
        data=robust(residual[:,3] if phase=="pressure" else residual)
        momentum=continuity=bc=poisson.new_zeros(())
        if phase=="joint":
            cf={k:v[ids,0] for k,v in feat.items()}
            dt=derivative_time_step(t)
            ut=(net.decode(cf,t+dt)[:,:3]-c[:,:3])/dt[:,None]
            momentum=robust((ut+(c[:,:3,None]*g[:,:,:3]).sum(1)+g[:,:,3]-NU*lap[:,:3])/10)
            continuity=robust(g[:,:,:3].diagonal(dim1=1,dim2=2).sum(1)/15)
            n=max(8,a.data_batch//8)
            ii=rng.integers(len(geom["inlet_xyz"]),size=n)
            oi=rng.integers(len(geom["outlet_xyz"]),size=n)
            xb=tor(np.vstack((geom["inlet_xyz"][ii],geom["outlet_xyz"][oi])))
            tb=torch.as_tensor(avoid_hidden_times(rng.uniform(4.10,4.20,2*n)),device=a.device)
            yb=net.decode(net.encode(xb),tb)
            ui=torch.zeros_like(yb[:n,:3])
            ui[:,2]=tor(geom["inlet_shape"][ii].reshape(-1))*net.temporal.signal(tb[:n])[0].float()
            bc=(yb[:n,:3]-ui).square().mean()/.15**2+yb[n:,3].square().mean()/.08**2
        p_weight=a.poisson_weight if phase=="joint" else a.p_weight
        loss=data+p_weight*poisson+a.ns_weight*(momentum+.8*continuity)+.04*bc
        if step in (0,a.p_steps):
            op=poisson if phase=="pressure" else momentum+continuity
            tracked=(net.main.net[-1].weight,net.slope.net[-1].weight,net.jet_mlp.readout.weight)
            diff=torch.autograd.grad(op,tracked,retain_graph=True)
            audits[phase+"_grad_norm"]=[float(d.norm()) for d in diff]
            if not all(np.isfinite(audits[phase+"_grad_norm"])) or not any(v>0 for v in audits[phase+"_grad_norm"]):
                raise ValueError("No finite physical gradient")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        end=step+1
        if end in (1,a.p_steps,total) or end%20==0:
            gnew=snapshot()
            scale=(initial_gradient.square().sum(1).mean().sqrt()).item()
            record=dict(step=end,stage=phase,poisson=float(poisson.detach()),momentum=float(momentum.detach()),
                        continuity=float(continuity.detach()),data=float(data.detach()),bc=float(bc.detach()),
                        pressure_gradient_change_m_s2=(gnew-initial_gradient).square().sum(1).mean().sqrt().item(),
                        initial_pressure_gradient_rms_m_s2=scale,elapsed_s=perf_counter()-start)
            history.append(record)
            write_json(a.out/"history.json",history)
            print(record,flush=True)
        if end==a.p_steps:
            net.main.code=net.main.code.merge()
            for handle in handles:
                handle.remove()
            net.requires_grad_(True)
            phase="joint"
            opt=optimizer(phase)
        if end in (a.stop_after,a.p_steps,total) or end%60==0:
            replace_file(dict(weights=net.state_dict(),optimizer=opt.state_dict(),step=end,history=history,audits=audits),
                         a.out/"resume.pt")
        if end==a.stop_after and end<total:
            return
    replace_file(dict(kind="full_field_mlp",config=net.config,state=net.cpu().state_dict()),a.out/"model.pt")
    write_json(a.out/"freeze.json",dict(stage="joint_pinn",model_sha256=sha(a.out/"model.pt"),
               config_sha256=sha(a.out/"config.json"),source_sha256=cfg["source_sha256"],
               noisy_manifest_sha256=cfg["noisy_manifest_sha256"],gradient_audit=audits,steps=total,
               elapsed_s=perf_counter()-start,numerical_files_read=sorted(reads)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("start",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--device",default="cuda")
    p.add_argument("--resume",action="store_true")
    for k,v in dict(sites=4096,batch=96,data_batch=192,seed=20261127,p_steps=120,j_steps=120,stop_after=-1).items():
        p.add_argument("--"+k.replace("_","-"),type=int,default=v)
    for k,v in dict(min_h_mm=.22,min_depth_mm=.65,p_scale=10000.,p_weight=.35,poisson_weight=.015,
                    ns_weight=.08,p_lr=.0015,joint_lr=.00012).items():
        p.add_argument("--"+k.replace("_","-"),type=float,default=v)
    a=p.parse_args()
    if min(a.batch,a.data_batch)<12 or min(a.p_steps,a.j_steps)<1:
        p.error("Both phases require positive budgets and batches of at least 12.")
    train(a)
