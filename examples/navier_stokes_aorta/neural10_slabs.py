"""All-at-once space-time PINN training in a compact spline network.

The variables optimized by Adam are the readout weights of coordinate basis
neurons shared by all collocation points. No pressure projection, marching
solver, or intermediate flow is an input or a target.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
import torch
from torch import nn

from .neural10_data import SOURCE, sha, write_json
from .neural10_model import LocalFlow, CubicGrid, load_model as load_anchor
from .neural10_time import TemporalBasis


class SlabFlow(LocalFlow):
    def __init__(self,cfg,st):
        super().__init__(cfg,st["wall_vertices"],st["wall_faces"],st["table"],st["lookup"],len(st["coefficients"]))
        self.bubbles=nn.Parameter(torch.zeros(self.coarse.size,(len(cfg["frames"])-1)*(cfg["slabs"]-1),4))
        if "background_grid" in cfg:
            bg=cfg["background_grid"]
            self.background_grid=CubicGrid(bg["origin"],bg["shape"],bg["spacing"])
            self.register_buffer("background_weights",torch.zeros(self.background_grid.size,(len(cfg["frames"])-1)*2,4))

    def encode(self,xyz,distance=None):
        f=super().encode(xyz,distance)
        if hasattr(self,"background_grid"):
            f["bi"],f["bw"]=self.background_grid(xyz)
            z=xyz[:,2]
            window=((z-self.config["zlo"])/.008).clamp(0,1)*((self.config["zhi"]-z)/.008).clamp(0,1)
            f["envelope"]=window.square()*(3-2*window)
        return f

    def anchor_modes(self,f):
        local=self._combine(self.coefficients,f["idx"],f["w"])
        modes=torch.lerp(local[:,0],local[:,1],torch.exp(-f["depth"]/.00045)[:,None,None])
        if hasattr(self,"background_grid"):
            previous=self._combine(self.background_weights,f["bi"],f["bw"])
            modes=torch.cat((modes,previous),1)
        return modes

    def clock(self,t):
        wu,wp=self.temporal(t)
        if hasattr(self,"background_grid"):
            curve=self.temporal.curvature(t)
            _,_,s=self.temporal.segment(t.double())
            h=torch.stack((curve,curve*(2*s-1).to(t.dtype)[:,None]),2).flatten(1)
            wu,wp=torch.cat((wu,h),1),torch.cat((wp,h),1)
        return wu,wp

    def decode(self,f,t):
        k=self.config["slabs"]
        left,_,frac=self.temporal.segment(t.double())
        segment=left.argmax(1)
        clock=(frac*k).clamp(0,k)
        j=clock.floor().long().clamp(0,k-1)
        s=(clock-j).float()
        depth=f["depth"]
        modes=self.anchor_modes(f)
        wu,wp=self.clock(t)
        field=torch.cat(((wu[:,:,None]*modes[:,:,:3]).sum(1),(wp*modes[:,:,3]).sum(1,keepdim=True)),1)
        for i,w in ((j,1-s),(j+1,s)):
            slot=segment*(k-1)+(i-1).clamp(0,k-2)
            vals=self.bubbles[f["ci"].long(),slot[:,None]]
            field=field+((w*((i>0)&(i<k))*f.get("envelope",1))[:,None]*(vals*f["cw"][:,:,None]).sum(1))
        return torch.cat((field[:,:3]*torch.tanh(depth/.00045)[:,None],field[:,3:]),1)


def load_model(path,device="cpu"):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    net=SlabFlow(ck["config"],ck["state"])
    net.load_state_dict(ck["state"])
    return net.to(device).eval()


class SparseProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx,a,at,x):
        ctx.save_for_backward(at)
        return torch.sparse.mm(a,x)

    @staticmethod
    def backward(ctx,grad):
        at,=ctx.saved_tensors
        return None,None,torch.sparse.mm(at,grad.contiguous())


def operator(mat,device):
    def convert(m):
        m=m.tocsr()
        return torch.sparse_csr_tensor(torch.tensor(m.indptr.astype("i4"),device=device),
            torch.tensor(m.indices.astype("i4"),device=device),torch.tensor(m.data.astype("f4"),device=device),
            size=m.shape,device=device)
    a,at=convert(mat),convert(mat.T)
    def apply(x):
        return SparseProduct.apply(a,at,x.flatten(1)).reshape(a.shape[0],*x.shape[1:])
    return apply


def encode(net,xyz,device):
    indices,weights,gate,anchors=[],[],[],[]
    with torch.no_grad():
        for i in range(0,len(xyz),1024):
            x=torch.tensor(xyz[i:i+1024],dtype=torch.float32,device=device)
            f=net.encode(x)
            if isinstance(net,SlabFlow):
                obs=net.anchor_modes(f)
            else:
                raw=net._combine(net.coefficients,f["idx"],f["w"])
                obs=torch.lerp(raw[:,0],raw[:,1],torch.exp(-f["depth"]/.00045)[:,None,None])
            g=torch.tanh(f["depth"]/.00045)
            obs[:,:,:3]*=g[:,None,None]
            anchors.append(obs.cpu().numpy())
            gate.append(g.cpu().numpy())
            indices.append(f["ci"].cpu().numpy())
            weights.append((f["cw"]*f["envelope"][:,None] if "envelope" in f else f["cw"]).cpu().numpy())
    b=sparse.csr_matrix((np.concatenate(weights).ravel(),np.concatenate(indices).ravel(),
            np.arange(0,64*len(xyz)+1,64,dtype="i4")),shape=(len(xyz),net.coarse.size))
    return b,sparse.diags(np.concatenate(gate))@b,np.concatenate(anchors)


def train(opt):
    tic=perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(opt.seed)
    rng=np.random.default_rng(opt.seed)
    dev=opt.device
    tor=lambda x:torch.as_tensor(x,dtype=torch.float32,device=dev)
    out=opt.out
    out.mkdir(parents=True,exist_ok=opt.resume)
    old=load_anchor(opt.start,"cpu")
    st=old.state_dict()
    cfg=dict(old.config,slabs=opt.slabs,pressure=opt.pressure,velocity="flow")
    if opt.jet:
        if cfg.get("harmonics")!=2:
            raise ValueError("Expected the anchor-slope background")
        cfg.update(background_grid=dict(origin=cfg["coarse_origin"],shape=cfg["coarse_shape"],spacing=cfg["coarse_spacing"]),
                   zlo=opt.zlo,zhi=opt.zhi)
    origin=(np.array(cfg["origin"])-2*opt.spacing).tolist()
    shape=(np.ceil((np.array(cfg["origin"])+np.array(cfg["shape"])*cfg["spacing"]-origin)/opt.spacing).astype(int)+4).tolist()
    cfg.update(coarse_origin=origin,coarse_shape=shape,coarse_spacing=opt.spacing)
    net=SlabFlow(cfg,st).to(dev)
    net.coefficients.data.copy_(st["coefficients"])
    if opt.jet:
        net.background_weights.copy_(st["bubbles"])
    net.eval()
    del st,old
    control={"resume","stop_after","save_every"}
    args={k:str(v) if isinstance(v,Path) else v for k,v in vars(opt).items() if k not in control}
    recipe=dict(options=args,model=cfg,start_sha256=sha(opt.start),
                source_sha256=sha(Path(__file__)),nu_m2_s=3.365e-6)
    restart=None
    if opt.resume:
        if json.loads((out/"config.json").read_text())!=recipe:
            raise ValueError("Resume configuration or training source changed")
        restart=torch.load(out/"resume.pt",weights_only=True,map_location="cpu")
    else:
        write_json(out/"config.json",recipe)
    with np.load(SOURCE/"data/geometry.npz") as g, np.load(SOURCE/"dense/spatial_ids.npz") as dense:
        raw=dense["xyz"]
        def sample(x,n):
            if opt.jet:
                x=x[(x[:,2]>opt.zlo)&(x[:,2]<opt.zhi)]
            return x[rng.choice(len(x),min(len(x),n),replace=False)]
        x=np.vstack((sample(g["bulk_xyz"],opt.bulk),sample(raw,opt.native),sample(g["layer_xyz"],opt.layer)))
        ii=rng.choice(len(g["inlet_xyz"]),1024,replace=False)
        ix=g["inlet_xyz"][ii]
        profile=tor(g["inlet_shape"][ii])
        ox=g["outlet_xyz"][rng.choice(len(g["outlet_xyz"]),1024,replace=False)]
    with torch.no_grad():
        depth=torch.cat([net.depth(tor(xx)).cpu() for xx in np.array_split(x,max(1,len(x)//1024))]).numpy()
    # Geometric radius bounds every finite-difference leg inside the lumen.
    cap=np.minimum(abs(x[:,2]-.0005*(-1)),np.maximum(.000005,x[:,2]+.1323))
    h=np.clip(.4*np.minimum(depth,cap),2e-7,opt.h).astype("f4")
    from .neural10_stencil import validate_stencils
    valid,h,audit=validate_stencils(x,h)
    x,h,depth=x[valid],h[valid],depth[valid]
    if not opt.resume:
        write_json(out/"geometry_audit.json",audit)
    _,bu,anchors=encode(net,x,dev)
    grad_u,grad_p,grad_obs=[],[],[]
    lap_u=None
    lap_obs=np.zeros_like(anchors[:,:,:3])
    for j in range(3):
        off=np.zeros_like(x)
        off[:,j]=h
        bp,up,yp=encode(net,x+off,dev)
        bm,um,ym=encode(net,x-off,dev)
        grad_p.append((sparse.diags(.5/h)@(bp-bm)).tocsr())
        grad_u.append((sparse.diags(.5/h)@(up-um)).tocsr())
        grad_obs.append((yp-ym)/(2*h[:,None,None]))
        term=sparse.diags(1/h**2)@((up-bu)+(um-bu))
        lap_u=term if lap_u is None else lap_u+term
        lap_obs+=((yp[:,:,:3]-anchors[:,:,:3])+(ym[:,:,:3]-anchors[:,:,:3]))/h[:,None,None]**2
    _,iu,ia=encode(net,ix,dev)
    op,_,oa=encode(net,ox,dev)
    mats=[bu,*grad_u,*grad_p,lap_u,iu,op]
    active=np.unique(np.concatenate([m.indices for m in mats]))
    B,*others=[operator(m[:,active],dev) for m in mats]
    Gu,Gp=others[:3],others[3:6]
    L,I,O=others[6:]
    del mats,bu,grad_u,grad_p,lap_u,iu,op,bp,bm,up,um,term
    obs=tor(anchors)
    deriv=tor(np.stack(grad_obs,1))
    lap=tor(lap_obs)
    ia,oa=tor(ia),tor(oa)
    w=tor(np.clip(depth/.00065,.025,1.))[:,None,None]
    reserves=dict(xyz=x,h=h,inlet=ix,outlet=ox,active=active)
    if opt.resume:
        with np.load(out/"collocation.npz") as saved:
            if not all(np.array_equal(saved[key],v) for key,v in reserves.items()):
                raise ValueError("Replayed collocations differ from the saved coordinates")
    else:
        np.savez_compressed(out/"collocation.npz",**reserves)
    times=net.temporal.anchors.detach().cpu().numpy()
    k=opt.slabs
    logs=[] if restart is None else restart["history"]
    previous_time=0. if restart is None else restart["elapsed_s"]
    if restart is not None:
        rng.bit_generator.state=json.loads(restart["rng_json"])
        net.bubbles.data.copy_(restart["completed_weights"])
    # Learn all time knots in each anchor interval jointly. The endpoint heads
    # are exact cardinal constraints for both U and p.
    for seg,(lo,hi) in enumerate(zip(times,times[1:])):
        if restart is not None and seg<restart["segment"]:
            continue
        if opt.warm:
            pre=load_model(opt.warm,"cpu")
            if pre.config!=cfg:
                raise ValueError("Warm start requires matching network layout")
            init=pre.bubbles.detach().numpy()[active,seg*(k-1):(seg+1)*(k-1)]
            del pre
        else:
            init=np.zeros((len(active),k-1,4),"f4")
        c=nn.Parameter(tor(init))
        optmz=torch.optim.Adam([c],lr=opt.lr)
        first_step=0
        if restart is not None and seg==restart["segment"]:
            c.data.copy_(restart["current_weights"])
            optmz.load_state_dict(restart["optimizer"])
            first_step=restart["steps_done"]
        def record_restart(steps_done):
            record=dict(segment=seg,steps_done=steps_done,completed_weights=net.bubbles.detach().cpu(),
                        current_weights=c.detach().cpu(),optimizer=optmz.state_dict(),history=logs,
                        rng_json=json.dumps(rng.bit_generator.state),elapsed_s=previous_time+perf_counter()-tic)
            torch.save(record,out/"resume.tmp")
            (out/"resume.tmp").replace(out/"resume.pt")
        tgrid=torch.linspace(lo,hi,k+1,device=dev,dtype=torch.float64)
        dt=(hi-lo)/k
        def objective(fr):
            tt=tgrid[:-1]+fr*dt
            wu,wp=net.clock(tt)
            # CFD pressure at a forcing-table knot uses the left derivative.
            # At the left endpoint of the complete physical window the
            # one-sided derivative stays inside the window.
            sign=torch.where(tt<=net.temporal.anchors[0]+1e-12,1.,-1.)
            dwu=(net.clock(tt+sign*1e-5)[0]-wu)/(sign[:,None]*1e-5)
            wu,wp,dwu=wu.float(),wp.float(),dwu.float()
            # Shared neural coefficients impose zero correction at each anchor.
            padded=torch.nn.functional.pad(c,(0,0,1,1))
            cf=torch.lerp(padded[:,:-1],padded[:,1:],fr)
            cd=(padded[:,1:,:3]-padded[:,:-1,:3])/dt
            def mix(base,wt):
                return torch.einsum("nac,ta->ntc",base,wt)
            u=mix(obs[:,:,:3],wu)+B(cf[:,:,:3])
            ut=mix(obs[:,:,:3],dwu)+B(cd)
            mom=ut-3.365e-6*(mix(lap,wu)+L(cf[:,:,:3]))
            div=0
            for j in range(3):
                du=mix(deriv[:,j,:,:3],wu)+Gu[j](cf[:,:,:3])
                dp=deriv[:,j,:,3]@wp.T+Gp[j](cf[:,:,3:])[:,:,0]
                mom=mom+u[:,:,j,None]*du
                mom[:,:,j]=mom[:,:,j]+dp
                div=div+du[:,:,j]
            def penalty(a):
                return 2*(torch.sqrt(1+a.square())-1)
            ires=mix(ia[:,:,:3],wu)+I(cf[:,:,:3])
            ires[:,:,2]=ires[:,:,2]-profile[:,None]*net.temporal.signal(tt)[0].float()
            pres=oa[:,:,3]@wp.T+O(cf[:,:,3:])[:,:,0]
            m=(w*penalty(mom/opt.mom_scale)).mean()
            d=(w[:,:,0]*penalty(div/opt.div_scale)).mean()
            reg=(cf[:,:,:3]/opt.u_scale).square().mean()+ (cf[:,:,3]/opt.p_scale).square().mean()
            loss=m+opt.div_weight*d+opt.reg*reg+opt.bc*(ires.square().mean()/.04**2+pres.square().mean()/.03**2)
            return loss,[m,d,reg]
        print("segment ready",seg,"neurons",len(active),"setup_s",round(perf_counter()-tic,1),flush=True)
        for step in range(first_step,opt.steps):
            # Uniform interior clock jitter is reproducible and field-independent.
            fr=.5 if step%3==0 else float(rng.uniform(.1,.9))
            if step%24==22: fr=0.
            if step%24==23: fr=1.
            optmz.zero_grad(set_to_none=True)
            loss,rs=objective(fr)
            loss.backward()
            optmz.step()
            if step+1==opt.steps//2:
                optmz.param_groups[0]["lr"]*=.45
            if (step+1)%50==0 or step+1==opt.steps:
                logs.append(dict(segment=seg,step=step+1,loss=float(loss.detach()),terms=[float(i.detach()) for i in rs],elapsed_s=previous_time+perf_counter()-tic))
                print(logs[-1],flush=True)
            stop=opt.stop_after==seg*opt.steps+step+1
            if stop or (step+1)%opt.save_every==0 or step+1==opt.steps:
                record_restart(step+1)
            if stop:
                print("Saved restart at total update",opt.stop_after,flush=True)
                return
        net.bubbles.data[torch.as_tensor(active.copy(),device=dev).long(),seg*(k-1):(seg+1)*(k-1),:]=c.detach()
    torch.save(dict(config=cfg,state=net.cpu().state_dict()),out/"model.tmp")
    (out/"model.tmp").replace(out/"model.pt")
    write_json(out/"history.json",logs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("start",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--warm",type=Path)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--save-every",type=int,default=100)
    p.add_argument("--stop-after",type=int,help="Save optimizer/RNG state and exit after this total number of updates")
    p.add_argument("--jet",action="store_true")
    p.add_argument("--zlo",type=float,default=-.100)
    p.add_argument("--zhi",type=float,default=-.047)
    p.add_argument("--device",default="cuda")
    p.add_argument("--pressure",default="lagged_diameter")
    for k,v in dict(bulk=10000,native=8000,layer=1200,slabs=10,steps=200,seed=201135).items():
        p.add_argument("--"+k,type=int,default=v)
    for k,v in dict(spacing=.0017,h=.00055,mom_scale=10.,div_scale=15.,div_weight=.8,
                    reg=.005,u_scale=.15,p_scale=.04,bc=.12,lr=.003).items():
        p.add_argument("--"+k.replace("_","-"),type=float,default=v)
    train(p.parse_args())
