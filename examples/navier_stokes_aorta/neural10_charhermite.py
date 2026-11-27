"""Advect the endpoint Hermite interpolant of the trained coordinate PINN, retaining its prescribed fast forcing."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from .neural10_data import SOURCE, sha, write_json
from .neural10_model import LocalFlow, load_model as load_spline


def cap_disks(geom):
    result = []
    for points in (geom["inlet_xyz"],*np.array_split(geom["outlet_xyz"],2)):
        center = points.mean(0)
        normal = np.linalg.svd(points-center,full_matrices=False)[2][-1]
        radius = np.linalg.norm(points-center,axis=1).max()*1.02
        result.append(np.r_[center,normal,radius])
    return torch.tensor(np.stack(result),dtype=torch.float32)


class CharacteristicHermite(nn.Module):
    def __init__(self, base, cfg, caps):
        super().__init__()
        self.base, self.cfg = base, dict(cfg)
        self.register_buffer("caps",caps)
        self.gain = nn.Parameter(torch.tensor(float(cfg.get("initial_gain",1.))))
        t = base.temporal.anchors
        step = 1e-5
        def deriv(times,sign):
            def basis(at):
                return torch.cat([base.temporal(at)[0],base.bubble_weights(at)],1)
            return (sign*(4*basis(times+sign*step)-basis(times+sign*2*step)-3*basis(times))/(2*step)).float()
        self.register_buffer("left_slopes",deriv(t[:-1],1))
        self.register_buffer("right_slopes",deriv(t[1:],-1))

    def cap_margin(self,x):
        rel = x[:,None]-self.caps[:,:3]
        signed = (rel*self.caps[:,3:6]).sum(2)
        radial = torch.linalg.vector_norm(rel-signed[:,:,None]*self.caps[:,3:6],dim=2)
        return torch.sqrt(signed**2+(radial-self.caps[:,6]).clamp_min(0)**2).amin(1)

    def velocities(self, xyz):
        feats = self.base.encode(xyz)
        m,b,g = self.base.spatial(feats)
        return torch.cat([m[:,:,:3],b[:,:,:3]],1)*g[:,None,None],feats["depth"]

    @staticmethod
    def pick(x,i):
        return x[torch.arange(len(x),device=x.device),i]

    def endpoint(self, xyz, direction, ix, weights):
        values,depth = self.velocities(xyz)
        u = self.pick(values,ix)
        ut = (values*weights[:,:,None]).sum(1)
        speed = torch.linalg.vector_norm(direction,dim=1)
        h = torch.minimum(torch.full_like(speed,.00022),.18*depth.clamp_min(1e-7)) / speed.clamp_min(.001)
        h = h.clamp(max=.002)
        shift = direction*h[:,None]
        ext,_ = self.velocities(torch.cat((xyz+shift,xyz-shift)))
        plus,minus = self.pick(ext,torch.cat((ix,ix))).chunk(2)
        return u,ut,(plus-minus)/(2*h[:,None])

    def bounded(self, xyz, flow, dt, depth, cap):
        length = torch.linalg.vector_norm(flow,dim=1)*dt
        max_reach = (.86*cap).clamp(1e-11,self.cfg["max_m"])
        radius = self.cfg["wall_factor"]*depth
        if self.cfg.get("wall_rays",1)>1:
            # Trace a chain of interior distance balls along the direction.
            unit = flow/torch.linalg.vector_norm(flow,dim=1,keepdim=True).clamp_min(1e-14)
            reachable = []
            for sign in (-1,1):
                along = torch.minimum(radius,max_reach)
                for _ in range(self.cfg["wall_rays"]-1):
                    point = xyz+(sign*along[:,None])*unit
                    along = torch.minimum(max_reach,along+self.cfg["wall_factor"]*self.base.depth(point))
                reachable.append(along)
            radius = torch.minimum(*reachable)
        limit = torch.minimum(radius,max_reach).clamp(1e-11,self.cfg["max_m"])
        ratio = torch.where(length>1e-15,limit*torch.tanh(length/limit)/length.clamp_min(1e-15),1.)
        return flow*ratio[:,None]

    def components(self, xyzt):
        xyz,t = xyzt[:,:3],xyzt[:,3]
        feats = self.base.encode(xyz)
        base = self.base.decode(feats,t)
        if self.cfg["speed"]==0:
            return base,torch.zeros_like(base[:,:3])
        m,b,g = self.base.spatial(feats)
        velocities = torch.cat((m[:,:,:3],b[:,:,:3]),1)*g[:,None,None]
        a = self.base.temporal.anchors
        left,_,s = self.base.temporal.segment(t.double())
        s=s.float().clamp(0,1)
        j = left.argmax(1)
        dt = (a[j+1]-a[j]).float()
        u0,u1 = self.pick(velocities,j),self.pick(velocities,j+1)
        d0,d1 = self.left_slopes[j],self.right_slopes[j]
        ut0,ut1 = [(velocities*w[:,:,None]).sum(1) for w in (d0,d1)]
        # An interior wall-distance ball supplies a conservative admissible
        # full-interval displacement. Also bound displacement at the open ends.
        flow = torch.lerp(u0,u1,self.cfg.get("right_fraction",.5))*self.cfg["speed"]
        depth, cap = feats["depth"],self.cap_margin(xyz)
        c = self.bounded(xyz,flow,dt,depth,cap)
        c0,c1 = c,c
        if self.cfg.get("flight") in ("straight","midpoint"):
            delta0,delta1 = dt*s,dt*(1-s)
            left_speed,right_speed = flow,flow
            if self.cfg["flight"]=="midpoint":
                mids = torch.cat((xyz-c*(.5*delta0)[:,None],xyz+c*(.5*delta1)[:,None]))
                far,_=self.velocities(mids)
                ids=torch.cat((j,j))
                stage=torch.cat((.5*s,.5*(1+s))) + self.cfg.get("right_fraction",.5)-.5
                adv=self.cfg["speed"]*torch.lerp(self.pick(far,ids),self.pick(far,ids+1),stage.clamp(0,1)[:,None])
                left_speed,right_speed=adv.chunk(2)
            c0=self.bounded(xyz,left_speed,delta0,depth,cap)
            c1=self.bounded(xyz,right_speed,delta1,depth,cap)
        departure = xyz-c0*(s*dt)[:,None]
        arrival = xyz+c1*((1-s)*dt)[:,None]
        ua,shifted_ut0,adv0 = self.endpoint(departure,c0,j,d0)
        ub,shifted_ut1,adv1 = self.endpoint(arrival,c1,j+1,d1)
        h0,h1 = (1+2*s)*(1-s).square(),s.square()*(3-2*s)
        k0,k1 = dt*s*(1-s).square(),dt*s.square()*(s-1)
        # H_along - H_fixed leaves all non-Hermite inlet forcing in the base.
        strength = self.cfg.get("euler_slope",1.)
        delta = (h0[:,None]*(ua-u0)+h1[:,None]*(ub-u1)
                 +k0[:,None]*(strength*(shifted_ut0-ut0)+adv0)+k1[:,None]*(strength*(shifted_ut1-ut1)+adv1))
        linear_mix = self.cfg.get("linear_mix",0.)
        if linear_mix:
            delta = torch.lerp(delta,(1-s[:,None])*(ua-u0)+s[:,None]*(ub-u1),linear_mix)
        exact = (t.double()[:,None]-a[None]).abs().amin(1)<3e-7
        delta = torch.where(exact[:,None],0.,delta)
        return base, delta

    def forward(self,xyzt):
        chunks=[]
        for x in xyzt.split(768):
            base,d=self.components(x)
            chunks.append(torch.cat((base[:,:3]+self.gain*d,base[:,3:]),1))
        return torch.cat(chunks)

    def save(self,p):
        torch.save(dict(kind="neural10_charhermite",base_config=self.base.config,config=self.cfg,
                        state=self.base.state_dict(),caps=self.caps.detach(),gain=self.gain.detach()),p)


def load_model(p,device="cpu"):
    data=torch.load(p,map_location="cpu",weights_only=True)
    if data["kind"]!="neural10_charhermite":
        raise ValueError("Expected a characteristic Hermite checkpoint")
    st=data["state"]
    base=LocalFlow(data["base_config"],st["wall_vertices"],st["wall_faces"],st["table"],
                   st["lookup"],len(st["coefficients"]))
    base.load_state_dict(st)
    net=CharacteristicHermite(base,data["config"],data["caps"])
    net.gain.data.copy_(data["gain"])
    return net.to(device).eval()


def residual_polynomial(net,x,h,t,device):
    @torch.inference_mode()
    def components(xyz,times):
        q=torch.tensor(np.column_stack((xyz,times)),device=device,dtype=torch.float32)
        raw=[net.components(z) for z in q.split(512)]
        return [torch.cat(v).cpu().double().numpy() for v in zip(*raw)]
    center,dc=components(x,t)
    shift=np.eye(3)[None]*h[:,None,None]
    plus,dp=components((x[:,None]+shift).reshape(-1,3),t.repeat(3))
    minus,dm=components((x[:,None]-shift).reshape(-1,3),t.repeat(3))
    n=len(x)
    plus,minus=[a.reshape(n,3,4) for a in (plus,minus)]
    dp,dm=[a.reshape(n,3,3) for a in (dp,dm)]
    grad=(plus-minus)/(2*h[:,None,None])
    gd=(dp-dm)/(2*h[:,None,None])
    lap=(plus[:,:,:3]+minus[:,:,:3]-2*center[:,None,:3]).sum(1)/h[:,None]**2
    ld=(dp+dm-2*dc[:,None]).sum(1)/h[:,None]**2
    lo=np.maximum(t-.00018,np.float32(4.10))
    hi=np.minimum(t+.00018,np.float32(4.20))
    early,de=components(x,lo)
    late,dl=components(x,hi)
    ut=(late[:,:3]-early[:,:3])/(hi-lo)[:,None]
    dt=(dl-de)/(hi-lo)[:,None]
    adv=lambda v,j:(v[:,:,None]*j).sum(1)
    nu=3.365e-6
    a0=ut+adv(center[:,:3],grad[:,:,:3])+grad[:,:,3]-nu*lap
    a1=dt+adv(dc,grad[:,:,:3])+adv(center[:,:3],gd)-nu*ld
    a2=adv(dc,gd)
    div0=grad[:,:,:3].trace(axis1=1,axis2=2)
    div1=gd.trace(axis1=1,axis2=2)
    return [torch.tensor(a,dtype=torch.float64) for a in (a0,a1,a2,div0,div1)]


def train(args):
    tic=time.perf_counter()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    rng=np.random.default_rng(args.seed)
    base=load_spline(args.start,args.device)
    cfg=dict(speed=args.speed,wall_factor=args.wall_factor,max_m=args.max_mm/1000,initial_gain=args.initial_gain,
             wall_rays=args.wall_rays,right_fraction=args.right_fraction,euler_slope=args.euler_slope,
             linear_mix=args.linear_mix,flight=args.flight)
    with np.load(SOURCE/"data/geometry.npz") as geometry,np.load(SOURCE/"data/stencil_mask.npz") as masks:
        sites,arms,indices={}, {}, {}
        for region in ("bulk","layer"):
            indices[region]=rng.choice(np.flatnonzero(masks[region+"_valid"]),args.sites,replace=False)
            sites[region]=geometry[region+"_xyz"][indices[region]]
            arms[region]=masks[region+"_h_m"][indices[region]]
        caps=cap_disks(geometry)
    net=CharacteristicHermite(base,cfg,caps).to(args.device)
    meta=dict(hypothesis="Cubic Hermite along the two neural endpoint velocities, preserving the quick prescribed forcing",
              options={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              start_sha256=sha(args.start),source_sha256=sha(Path(__file__)),config=cfg,
              optimizer="Adam, true full-field momentum and divergence in SI, bounded gain, robust loss")
    write_json(args.out/"config.json",meta)
    if args.save_initial:
        net.save(args.out/"initial.pt")
    signature={}
    arrays={}
    for region in sites:
        t=rng.uniform(4.10,4.20,args.sites).astype("f4")
        t[:11]=np.arange(410,421)/100
        arrays.update({region+"_xyz":sites[region],region+"_h":arms[region],region+"_times":t,region+"_ids":indices[region]})
        signature[region]=residual_polynomial(net,sites[region],arms[region],t,args.device)
    np.savez_compressed(args.out/"collocation.npz",**arrays)
    gain=nn.Parameter(torch.tensor(args.initial_gain,dtype=torch.float64))
    optimizer=torch.optim.Adam([gain],lr=.025)
    def objective():
        loss=gain*0
        for k,(a,b,c,d,e) in signature.items():
            m=a+gain*b+gain.square()*c
            div=d+gain*e
            scale,div_scale=(35.,24.) if k=="bulk" else (80.,80.)
            huber=lambda z:(torch.sqrt(1+z.square())-1).mean()
            loss=loss+(1 if k=="bulk" else .20)*(huber(m/scale)+.2*huber(div/div_scale))
        return loss+args.kinematic_prior*(gain-1.)**2
    before=float(objective().detach())
    for _ in range(args.steps):
        optimizer.zero_grad()
        objective().backward()
        optimizer.step()
        gain.data.clamp_(0.,1.5)
    net.gain.data.fill_(float(gain.detach()))
    net.save(args.out/"model.pt")
    report=dict(initial_loss=before,final_loss=float(objective().detach()),gain=float(gain.detach()),
                seconds=time.perf_counter()-tic,collocation_sha256=sha(args.out/"collocation.npz"))
    write_json(args.out/"stage.json",report)
    print(report,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("start",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--speed",type=float,default=.6)
    p.add_argument("--wall-factor",type=float,default=.9)
    p.add_argument("--wall-rays",type=int,choices=(1,2,3,4),default=1)
    p.add_argument("--max-mm",type=float,default=6.)
    p.add_argument("--linear-mix",type=float,default=0.)
    p.add_argument("--euler-slope",type=float,default=1.)
    p.add_argument("--right-fraction",type=float,default=.5)
    p.add_argument("--kinematic-prior",type=float,default=0.,help="Regularize full transport to unit amplitude")
    p.add_argument("--flight",choices=("common","straight","midpoint"),default="common")
    p.add_argument("--sites",type=int,default=640)
    p.add_argument("--steps",type=int,default=180)
    p.add_argument("--seed",type=int,default=201155)
    p.add_argument("--initial-gain",type=float,default=1.)
    p.add_argument("--save-initial",action="store_true")
    p.add_argument("--device",default="cuda")
    opt=p.parse_args()
    if opt.sites<11 or min(opt.max_mm,opt.wall_factor)<=0:
        p.error("At least 11 sites per stratum and positive geometric limits required")
    with threadpool_limits(2):
        train(opt)
