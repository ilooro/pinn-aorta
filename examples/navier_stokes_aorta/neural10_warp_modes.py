"""Train translating spatial spline modes jointly on all permitted observations."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits
import torch
from torch import nn

from . import neural10_train as train
from .neural10_data import DEFAULT, load, sha, write_json, read_json
from .neural10_model import CubicGrid, LocalFlow


class MovingModes(LocalFlow):
    def __init__(self,cfg,st,centers,table):
        super().__init__(cfg,st["wall_vertices"],st["wall_faces"],st["table"],st["lookup"],len(st["coefficients"]))
        self.load_state_dict(st,strict=False)
        self.requires_grad_(False)
        self.register_buffer("centerline",torch.as_tensor(centers,dtype=torch.float32))
        self.register_buffer("distance_table",torch.as_tensor(table,dtype=torch.float64))
        self.travel=CubicGrid(cfg["moving_origin"],cfg["moving_shape"],cfg["moving_spacing"])
        self.carriers=nn.Parameter(torch.zeros(len(cfg["speeds"]),self.travel.size,3))
        self.amplitudes=nn.Parameter(torch.ones(len(cfg["speeds"])))

    @staticmethod
    def interpolate(x,knots,y):
        ind=(torch.searchsorted(knots.contiguous(),x.contiguous())-1).clamp(0,len(knots)-2)
        w=((x-knots[ind])/(knots[ind+1]-knots[ind])).clamp(0,1)
        return y[ind]+w[:,None]*(y[ind+1]-y[ind]) if y.ndim>1 else y[ind]+w*(y[ind+1]-y[ind])

    def canonical(self,x):
        c=self.interpolate(x[:,2],self.centerline[:,0],self.centerline[:,1:])
        return torch.cat((x[:,:2]-c,x[:,2:]),1)

    def travel_value(self,t):
        return self.interpolate(t.double(),self.distance_table[:,0],self.distance_table[:,1]).float()

    def encode(self,xyz,distance=None):
        f=super().encode(xyz,distance)
        m,b,g=self.spatial(f)
        return dict(m=m,b=b,g=g,body=self.canonical(xyz))

    def shifted(self,body,offset,mode):
        coords=torch.cat((body[:,:2],body[:,2:]+offset[:,None]*self.config["speeds"][mode]),1)
        i,w=self.travel(coords)
        return self._combine(self.carriers[mode],i,w)

    def decode(self,f,t):
        left,right,s=self.temporal.segment(t.double())
        idx=left.argmax(1)
        a=s.float()[:,None]
        times=self.temporal.anchors
        q,_=self.temporal.signal(t)
        qa,_=self.temporal.signal(times)
        flow=q.abs().float().pow(self.config["power"])
        flowa=qa.abs().float().pow(self.config["power"])
        body=f["body"]
        n=len(t);row=torch.arange(n,device=t.device)
        vel=f["m"][:,:,:3]*f["g"][:,None,None]
        base=torch.lerp(vel[row,idx]/flowa[idx,None],vel[row,idx+1]/flowa[idx+1,None],a)
        dist=self.travel_value(t)
        da=self.travel_value(times)
        for j in range(len(self.config["speeds"])):
            linear=torch.lerp(self.shifted(body,da[idx],j),self.shifted(body,da[idx+1],j),a)
            base=base+f["g"][:,None]*self.amplitudes[j]*(self.shifted(body,dist,j)-linear)
        moving=flow[:,None]*base
        w,pw=self.temporal(t)
        steady=(w[:,:,None]*vel).sum(1)
        z=body[:,2]
        def smooth(r):
            v=r.clamp(0,1)
            return v.square()*(3.-2.*v)
        near=smooth((z+.115)/.015)*smooth((-.035-z)/.015)
        u=torch.lerp(steady,moving,near[:,None])
        curve=self.bubble_weights(t)
        delta=(curve[:,:,None]*f["b"]).sum(1)
        p=(pw*f["m"][:,:,3]).sum(1)+delta[:,3]
        return torch.cat((u+f["g"][:,None]*delta[:,:3],p[:,None]),1)

    def save(self,path):
        tmp=path.with_suffix(".tmp")
        torch.save(dict(kind="neural10_travel",state=self.state_dict(),config=self.config),tmp)
        tmp.replace(path)


def load_model(path,device="cpu"):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["kind"]!="neural10_travel": raise ValueError("Expected moving-mode PINN")
    s=ck["state"]
    net=MovingModes(ck["config"],s,s["centerline"],s["distance_table"])
    net.load_state_dict(s)
    return net.to(device).eval()


def design(grid,x):
    ii=[];ww=[]
    for k in range(0,len(x),4096):
        ix,w=grid(torch.as_tensor(x[k:k+4096],dtype=torch.float32))
        ii.append(ix.numpy().astype("i4"));ww.append(w.numpy())
    ind=np.concatenate(ii).ravel()
    return sparse.csr_matrix((np.concatenate(ww).ravel(),ind,np.arange(0,len(ind)+1,64,dtype="i4")),
                             shape=(len(x),grid.size))


def init(ck,x,y,d,g,frames,rows,args):
    sites=g["bulk_xyz"]
    z=np.arange(-.144,.008,.0015)
    centers=np.stack([np.interp(z,z[ok],gaussian_filter1d(series[ok],1.)) for series,ok in
                      [slice_center(sites,z,axis) for axis in (0,1)]],1)
    ct=np.column_stack((z,centers))
    table=ck["state"]["table"].cpu().numpy()
    grid_t=np.linspace(4.10,4.20,201)
    speed=np.abs(np.interp(grid_t,table[:,0],table[:,1]))
    travel=np.r_[0.,np.cumsum(np.diff(grid_t)*(speed[:-1]+speed[1:])/2)]
    travel-=np.interp(4.15,grid_t,travel)
    clocks=np.asarray(frames)/100.
    offset=np.interp(clocks,grid_t,travel)
    flow=np.abs(np.interp(clocks,table[:,0],table[:,1]))**args.power
    xyz=x[rows].copy()
    for i in (0,1): xyz[:,i]-=np.interp(xyz[:,2],z,centers[:,i])
    h=args.spacing
    low=xyz.min(0)-4*h
    high=xyz.max(0)+4*h
    low[2]+=min(args.speeds)*0+max(args.speeds)*offset.min()
    high[2]+=max(args.speeds)*offset.max()
    shape=(np.ceil((high-low)/h).astype(int)+2).tolist()
    cfg=dict(ck["config"],moving_origin=low.tolist(),moving_shape=shape,moving_spacing=h,
             speeds=args.speeds,power=args.power)
    model=MovingModes(cfg,ck["state"],ct,np.stack((grid_t,travel),1))
    rhs_y=y[rows,:,:3]/flow[None,:,None]
    delta=np.concatenate([rhs_y[:,i+1]-rhs_y[:,i] for i in range(len(frames)-1)]).astype("f4")
    gate=np.tanh(d[rows]/.00045)
    ops=[]
    for v in args.speeds:
        design_matrices=[design(model.travel, xyz+np.array([0,0,v*dt],dtype="f4")) for dt in offset]
        ops.append(sparse.vstack([sparse.diags(gate)@(b-a) for a,b in zip(design_matrices,design_matrices[1:])],format="csr"))
    A=sparse.hstack(ops,format="csr");del ops,design_matrices
    T=A.T.tocsr()
    diag=np.asarray(A.power(2).sum(0)).ravel()
    ridge=args.ridge*(diag+.4)
    pre=(1./(diag+ridge))[:,None]
    rhs=T@delta
    c=np.zeros_like(rhs);r=rhs.copy();p=r*pre
    old=np.sum(r*p,axis=0,dtype="f8")
    for _ in range(args.fit_steps):
        image=T@(A@p)+ridge[:,None]*p
        alpha=(old/np.maximum(np.sum(p*image,axis=0,dtype="f8"),1e-28)).astype("f4")
        c+=p*alpha;r-=image*alpha
        nxt=np.sum(r*r*pre,axis=0,dtype="f8")
        p=r*pre+p*(nxt/np.maximum(old,1e-28)).astype("f4")
        old=nxt
    with torch.no_grad():model.carriers.copy_(torch.as_tensor(c.reshape(model.carriers.shape)))
    score=np.linalg.norm(A@c-delta)/np.linalg.norm(delta)
    print(f"Moving modes explain {(1.-score**2)*100:.1f}% of allowed temporal-difference energy",flush=True)
    return model, float(score)


def slice_center(sites,z,axis):
    groups=np.digitize(sites[:,2],.5*(z[1:]+z[:-1]))
    n=np.bincount(groups,minlength=len(z))
    return np.bincount(groups,weights=sites[:,axis],minlength=len(z))/np.maximum(n,1), n>=8


def fit(args):
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    tic=time.perf_counter()
    ck=torch.load(args.start,map_location="cpu",weights_only=True)
    if ck["kind"]!="neural10_spline":raise ValueError("Expected allowed neural anchor weights")
    xyz,y,d,ids,g,frames=load(args.data)
    if tuple(ck["config"]["frames"])!=frames:raise ValueError("Anchor time mismatch")
    args.out.mkdir(exist_ok=args.resume,parents=True)
    config=dict(options={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ("resume","until","device")},
                data_sha256=sha(args.data),source_sha256=sha(Path(__file__)),start_sha256=sha(args.start),
                hypothesis="Local translating spline neurons in body-centred coordinates learned jointly from the three permitted CFD states")
    draw=train.pools(g,ids,d,args)
    rng=np.random.default_rng(args.seed)
    mask=(xyz[:,2]>-.118)&(xyz[:,2]<-.032)&(d>.0001)
    rows=rng.choice(np.flatnonzero(mask),size=min(mask.sum(),args.fit_sites),replace=False)
    draw["moving_fit_row"]=rows;draw["moving_fit_native_id"]=ids[rows]
    first=0;prior=0.
    if args.resume:
        if read_json(args.out/"config.json")!=config:raise ValueError("Configuration mismatch")
        st=torch.load(args.out/"resume.pt",weights_only=True,map_location="cpu")
        first,prior=st["step"],st["training_s"]
        net=load_model(args.out/f"model_{first:06d}.pt",args.device)
    else:
        write_json(args.out/"config.json",config)
        np.savez_compressed(args.out/"split.npz",**draw)
        net,initial=init(ck,xyz,y,d,g,frames,rows,args)
        write_json(args.out/"initial.json",dict(difference_rel_l2=initial,sites=len(rows),iterations=args.fit_steps))
        net.to(args.device)
    cache=train.build_cache(net,g,xyz,y,draw,args.device)
    opt=torch.optim.Adam([dict(params=[net.carriers],lr=args.lr),dict(params=[net.amplitudes],lr=args.amp_lr)])
    if args.resume:opt.load_state_dict(st["optimizer"])
    ready=time.perf_counter()
    table=net.table.detach().cpu().numpy()
    for step in range(first+1,args.until+1):
        loss,stats=train.run_batch(net,cache,args,frames,table,draw,step)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    dt=prior+time.perf_counter()-ready
    net.save(args.out/f"model_{args.until:06d}.pt")
    torch.save(dict(step=args.until,training_s=dt,optimizer=opt.state_dict()),args.out/"resume.pt")
    write_json(args.out/"stage.json",dict(step=args.until,setup_s=ready-tic,training_s=dt,amplitudes=net.amplitudes.tolist(),
                                        metrics={k:float(v.detach()) for k,v in stats.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("start","out"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--data",type=Path,default=DEFAULT/"three.json")
    p.add_argument("--device",default="cuda")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--speeds",type=float,nargs="+",default=[.36,.85])
    for name,val in dict(seed=201126,until=20,fit_sites=55000,fit_steps=32,batch=96,
                         boundary=32,observations=32,bulk_sites=2048,layer_sites=640,obs_sites=2048).items():
        p.add_argument("--"+name.replace("_","-"),type=int,default=val)
    for name,val in dict(power=.75,spacing=.0018,ridge=.035,lr=.0001,amp_lr=.001,physics=.035,
                         bc_weight=.1,observation_weight=.1,layer_fraction=.25,layer_physics=.2,div_weight=.25).items():
        p.add_argument("--"+name.replace("_","-"),type=float,default=val)
    with threadpool_limits(2):fit(p.parse_args())
