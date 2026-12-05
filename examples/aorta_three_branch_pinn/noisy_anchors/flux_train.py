"""Learn a smooth flux constraint and refine the three neural branches with physical losses."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from examples.navier_stokes_aorta.inlet_profile import ContinuousInletProfile
from ..neural10_data import read_json, sha, verify, write_json
from ..neural_pinn.field import FullField
from ..neural_pinn.train import avoid_hidden_times, physics, prepare_sites, replace_file
from .data import load_noisy
from .flux_audit import geometry
from .train import GEOMETRY_HASHES, JET_GEOM, SLOPE_GEOM, guard_reads


class PlaneIntegrals:
    """Preintegrate the three spatial spline operators, retaining neural and temporal gradients."""
    @torch.no_grad()
    def __init__(self,net,sections,device,horizontal=False):
        nm=net.config["main_nodes"]
        ns=net.config["slope_nodes"]
        nj=len(net.jet_mlp.latent.weight)+1
        self.normal=[]
        self.area=[]
        self.horizontal=horizontal
        n_sections=len(sections)
        n_spatial=1 if horizontal else n_sections+1
        main=np.zeros((n_sections,n_spatial,2,nm),"f4")
        slope=np.zeros((n_sections,n_spatial,ns),"f4")
        jet=np.zeros((n_sections,n_spatial,nj),"f4")
        tensor=lambda v:torch.as_tensor(v,device=device,dtype=torch.float32)
        for i,(tri,normals) in enumerate(sections):
            a=np.linalg.norm(normals,axis=-1)
            self.area.append(a.sum())
            unit=normals.sum(0)/np.linalg.norm(normals.sum(0))
            if np.max(abs(normals-unit*a[:,None]))>1e-9:
                raise ValueError("Requested flux integral expects planar sections")
            self.normal.append(unit)
            # Second-degree symmetric triangle quadrature, weights sum to one over the section.
            if horizontal:
                x=tri
                qw=(a/a.sum()).astype("f4")
            else:
                x=np.concatenate([(tri.mean(1)+tri[:,j])*.5 for j in range(3)])
                qw=np.tile(a/3/a.sum(),3).astype("f4")
            for row in range(0,len(x),1024):
                sl=slice(row,row+1024)
                pos=tensor(x[sl])
                f=net.encode(pos)
                gate=torch.tanh(f["depth"]/.00045).cpu().numpy()
                wall=torch.exp(-f["depth"]/.00045).cpu().numpy()
                z=np.ones((len(pos),1),"f4")
                if not horizontal:
                    z=np.column_stack((z,net.flux_spatial_weights(pos[:,2]).cpu().numpy()))
                q=qw[sl]*gate
                ids=[f[k].cpu().numpy() for k in ("idx","bi")]
                ids.append(net.node_lookup[f["ci"].long()].cpu().numpy())
                weights=[f[k].cpu().numpy() for k in ("w","bw","cw")]
                envelope=f["envelope"].cpu().numpy()
                for dim in range(n_spatial):
                    factor=q*z[:,dim]
                    if not np.any(factor):
                        continue
                    for bank,p in enumerate((1-wall,wall)):
                        np.add.at(main[i,dim,bank],ids[0].ravel(),(weights[0]*(factor*p)[:,None]).ravel())
                    np.add.at(slope[i,dim],ids[1].ravel(),(weights[1]*factor[:,None]).ravel())
                    np.add.at(jet[i,dim],ids[2].ravel(),(weights[2]*(factor*envelope)[:,None]).ravel())
        self.normal=tensor(np.stack(self.normal))
        self.area=tensor(np.array(self.area))
        if horizontal:
            self.z_weights=net.flux_spatial_weights(tensor(np.asarray([x[0,2] for x,_ in sections])))
        self.mat=[]
        self.ids=[]
        for k,m in enumerate((main,slope,jet)):
            touched=np.flatnonzero(m.reshape(-1,m.shape[-1]).any(0))
            if k==2:
                touched=touched[touched>0]
            self.mat.append(tensor(m[...,touched].copy()))
            self.ids.append(torch.as_tensor(touched-(k==2),device=device))

    def spatial(self,net):
        m=net.main(self.ids[0])[...,:3]
        b=net.slope(self.ids[1])[...,:3]
        j=net.jet_mlp(self.ids[2])[...,:3]
        normal=self.normal
        main=torch.einsum("szbn,nbfc,sc->szf",self.mat[0],m,normal)
        slope=torch.einsum("szn,nfc,sc->szf",self.mat[1],b,normal)
        jet=torch.einsum("szn,nfc,sc->szf",self.mat[2],j,normal)
        return torch.cat((main,slope),2),jet

    def flow(self,net,t,spatial=None):
        a,j=self.spatial(net) if spatial is None else spatial
        temporal=net.clock(t)[0].float()
        unscaled=a@temporal.T+j@net.flux_temporal_weights(t).T
        gain=net.flux_temporal_amplitudes(t)
        if self.horizontal:
            return unscaled[:,0]*(1+self.z_weights@gain.T)*self.area[:,None]
        return (unscaled[:,0]+torch.einsum("szt,tz->st",unscaled[:,1:],gain))*self.area[:,None]


def train(a):
    start=perf_counter()
    a.out.mkdir(parents=True,exist_ok=a.resume)
    paths=[] if a.dense else [a.slices/f"slice{i}_mesh.vtp" for i in range(1,5)]
    inputs=[a.source,a.source.with_name("freeze.json"),a.law,*paths,JET_GEOM,SLOPE_GEOM,
            a.data/"manifest.json",a.data/"outlet_gate.json",*a.data.glob("*.npz")]
    reads=guard_reads(inputs,a.out)
    parent=read_json(inputs[1])
    verify(a.source,parent["model_sha256"])
    for p in (JET_GEOM,SLOPE_GEOM):
        verify(p,GEOMETRY_HASHES[p])
    if parent["noisy_manifest_sha256"]!=sha(a.data/"manifest.json"):
        raise ValueError("Expected the declared noisy-only PINN")
    opts={k:(str(v.resolve()) if isinstance(v,Path) else v) for k,v in vars(a).items()
          if k not in ("resume","out","stop_after")}
    cfg=dict(options=opts,code_sha256=sha(Path(__file__)),source_sha256=sha(a.source),
             field_sha256=sha(Path(__file__).parents[1]/"neural_pinn/field.py"),
             noisy_manifest_sha256=parent["noisy_manifest_sha256"],inlet_law_sha256=sha(a.law),
             slices_sha256={p.name:sha(p) for p in paths},quadrature="degree two on every triangle; CFD arrays disabled")
    if a.dense:
        cfg.update(quadrature="0.25 mm chord midpoints normalized to the polygon area; every cut is a closed wall contour",
                   geometry_source="Frozen checkpoint wall_vertices,wall_faces only",
                   geometry_code_sha256=sha(Path(__file__).with_name("flux_sections.py")))
    if a.resume and read_json(a.out/"config.json")!=cfg:
        raise ValueError("Flux resume configuration changed")
    write_json(a.out/"config.json",cfg)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    base=torch.load(a.source,weights_only=True,map_location="cpu")
    if a.dense:
        from .flux_sections import from_wall
        sections,centers,report=from_wall(base["state"])
        write_json(a.out/"sections.json",report)
    else:
        sections=[geometry(p) for p in paths]
        centers=[np.average(tri.mean(1)[:,2],weights=np.linalg.norm(areas,axis=1)) for tri,areas in sections]
    # Prescribed inlet, and taper after the distal-most full-lumen measurement.
    z=sorted([-.134, *map(float,centers), -.00050])
    conf=dict(base["config"],flux_sections_z=z,flux_gain_bound=a.bound)
    net=FullField(conf,base["state"])
    missing,extra=net.load_state_dict(base["state"],strict=False)
    if set(missing)!={"flux_z","flux_amplitude"} or extra:
        raise ValueError("Unexpected ancestor topology")
    del base
    net.to(a.device).train()
    tnp=np.sort(np.r_[4.10+(np.arange(80)+.5)*.10/80,[4.10,4.15,4.20]])
    times=torch.as_tensor(tnp,device=a.device)
    law=ContinuousInletProfile(a.law)
    target=torch.as_tensor(law.flow(tnp),dtype=torch.float32,device=a.device)
    planes=PlaneIntegrals(net,sections,a.device,horizontal=a.dense)
    with torch.no_grad():
        spatial=planes.spatial(net)
        initial_flux=planes.flow(net,times,spatial)
    print("section matrices prepared",flush=True)
    xyz,observations,depth,_,geom,frames=load_noisy(a.data)
    a.mode="three"
    feat,h,coll,stencils,siteaudit=prepare_sites(net,a,np.random.default_rng(a.seed),geom,frames)
    np.savez_compressed(a.out/"collocation.npz",xyz=coll,h=stencils,flux_times=tnp)
    write_json(a.out/"collocation.json",dict(siteaudit,time_sampling="uniform offgrid or anchors; 80 independent midpoint flux quadrature times plus 3 anchors"))
    tor=lambda v:torch.as_tensor(v,device=a.device,dtype=torch.float32)
    wall=np.flatnonzero(depth<=.0005)
    scales=tor(np.sqrt(np.mean(observations.astype("f8")**2,axis=0)))
    state=torch.load(a.out/"resume.pt",weights_only=True,map_location="cpu") if a.resume else None
    first=state["step"] if state else 0
    prior=net.flux_amplitude
    body=[p for p in net.parameters() if p is not prior]
    opt_g=torch.optim.Adam([prior],lr=a.gain_lr)
    opt_all=torch.optim.Adam([dict(params=body,lr=a.joint_lr),dict(params=[prior],lr=a.refine_gain_lr)])
    history=state["history"] if state else []
    audit=state["audit"] if state else {}
    if state:
        net.load_state_dict(state["model"])
        opt_g.load_state_dict(state["opt_g"])
        opt_all.load_state_dict(state["opt_all"])
    total=a.gain_steps+a.joint_steps
    for step in range(first,total):
        joint=step>=a.gain_steps
        net.requires_grad_(joint)
        prior.requires_grad_(True)
        flux=planes.flow(net,times,None if joint else spatial)
        frac=(flux-target)/target
        flux_loss=(frac/.025).square().mean()
        pane=prior.reshape(len(z)-2,2,-1)
        samples=torch.nn.functional.pad(a.bound*(pane/a.bound).tanh(),(1,1))
        temporal=(samples.diff(n=2,dim=2)/.025).square().mean()
        proximal=(samples/.06).square().mean()
        loss=(a.flux_weight if joint else 1.)*(flux_loss+.025*temporal+.015*proximal)
        if joint:
            rng=np.random.default_rng(a.seed+10000+step)
            ids=torch.as_tensor(rng.integers(len(h),size=a.batch),device=a.device)
            t=rng.uniform(4.10,4.20,len(ids))
            t[[0,5,10]]=[4.10,4.15,4.20]
            t=torch.as_tensor(avoid_hidden_times(t,check_derivative=True),device=a.device)
            m,d=physics(net,feat,h,ids,t)
            draw=np.r_[rng.integers(len(xyz),size=a.data_batch//2),rng.choice(wall,a.data_batch-a.data_batch//2)]
            fi=rng.integers(3,size=len(draw))
            y=net.decode(net.encode(tor(xyz[draw]),tor(depth[draw])),torch.as_tensor(np.asarray(frames)[fi]/100,device=a.device))
            data=torch.nn.functional.smooth_l1_loss((y-tor(observations[draw,fi]))/scales[fi],torch.zeros_like(y),beta=.15)
            n=max(8,a.data_batch//8)
            ii=rng.integers(len(geom["inlet_xyz"]),size=n)
            oi=rng.integers(len(geom["outlet_xyz"]),size=n)
            xb=tor(np.vstack((geom["inlet_xyz"][ii],geom["outlet_xyz"][oi])))
            tb=torch.as_tensor(avoid_hidden_times(rng.uniform(4.10,4.20,2*n)),device=a.device)
            yb=net.decode(net.encode(xb),tb)
            ui=torch.zeros_like(yb[:n,:3])
            ui[:,2]=tor(geom["inlet_shape"][ii].reshape(-1))*net.temporal.signal(tb[:n])[0].float()
            bc=(yb[:n,:3]-ui).square().mean()/.15**2+yb[n:,3].square().mean()/.08**2
            loss=loss+.025*(m+.8*d)+data+.04*bc
            if step==a.gain_steps:
                tracked=(net.main.net[-1].weight,net.slope.net[-1].weight,net.jet_mlp.readout.weight,prior)
                audit["momentum_gradient_norm"]=[float(u.norm()) for u in torch.autograd.grad(m,tracked,retain_graph=True)]
                audit["continuity_gradient_norm"]=[float(u.norm()) for u in torch.autograd.grad(d,tracked,retain_graph=True)]
                before=[p.detach().clone() for p in tracked]
        opt=opt_all if joint else opt_g
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if step==a.gain_steps:
            audit["first_joint_change_norm"]=[float((u.detach()-v).norm()) for u,v in zip(tracked,before)]
        if step==0 or (step+1)%20==0 or step+1 in (a.gain_steps,total):
            rec=dict(step=step+1,phase="joint" if joint else "gain",loss=float(loss.detach()),
                     relative_flux_rms_pct=(100*frac.square().mean(1).sqrt()).detach().tolist(),elapsed_s=perf_counter()-start)
            history.append(rec)
            print(rec,flush=True)
        if step+1 in (a.gain_steps,a.stop_after,total) or (step+1)%60==0:
            replace_file(dict(step=step+1,model=net.state_dict(),opt_g=opt_g.state_dict(),opt_all=opt_all.state_dict(),
                              history=history,audit=audit),a.out/"resume.pt")
        if step+1==a.stop_after and step+1<total:
            return
    with torch.no_grad():
        final_flux=planes.flow(net,times)
    write_json(a.out/"flux_history.json",dict(history=history,training_times_s=tnp.tolist(),Qin=target.tolist(),
               before=initial_flux.tolist(),after=final_flux.tolist(),ordered_z_planes=z,gradient_audit=audit))
    replace_file(dict(kind="full_field_mlp",config=conf,state=net.cpu().state_dict()),a.out/"model.pt")
    write_json(a.out/"freeze.json",dict(stage="joint_pinn",model_sha256=sha(a.out/"model.pt"),source_sha256=sha(a.source),
               config_sha256=sha(a.out/"config.json"),noisy_manifest_sha256=parent["noisy_manifest_sha256"],
               steps=total,gradient_audit=audit,elapsed_s=perf_counter()-start,numerical_files_read=sorted(reads)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--slices",type=Path,required=True)
    p.add_argument("--law",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    p.add_argument("--dense",action="store_true",help="Use 16 horizontal cuts through the frozen vessel wall")
    p.add_argument("--resume",action="store_true")
    for k,v in dict(gain_steps=80,joint_steps=48,batch=96,data_batch=192,sites=3072,seed=20261127,stop_after=-1).items():
        p.add_argument("--"+k.replace("_","-"),type=int,default=v)
    for k,v in dict(bound=.13,flux_weight=.035,gain_lr=.007,refine_gain_lr=.00035,joint_lr=.00001).items():
        p.add_argument("--"+k.replace("_","-"),type=float,default=v)
    train(p.parse_args())
