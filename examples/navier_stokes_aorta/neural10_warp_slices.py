"""Body-fitted registration of neural jet profiles across permitted observations."""
import argparse
from pathlib import Path
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch
from torch import nn

from . import neural10_train as train
from .neural10_data import DEFAULT, load, read_json, sha, write_json
from .neural10_model import LocalFlow


def slice_statistics(x,u,depth,g):
    z=np.linspace(-.116,-.03,101)
    dz=z[1]-z[0]
    sample=g["bulk_xyz"]
    contour=[]
    for h in z:
        take=abs(sample[:,2]-h)<.0014
        xy=sample[take,:2]
        contour.append([*xy.mean(0),np.sqrt(2*np.mean(np.sum((xy-xy.mean(0))**2,axis=1)))])
    contour=gaussian_filter1d(np.array(contour),1.2,axis=0,mode="nearest")
    profiles=[];descriptions=[]
    for j in range(u.shape[1]):
        feature=[];stats=[]
        for h,(cx,cy,rad) in zip(z,contour):
            s=(abs(x[:,2]-h)<.00115)&(depth>.00035)
            v=u[s,j];pts=(x[s,:2]-[cx,cy])/rad
            speed=np.linalg.norm(v,axis=1)
            scale=np.maximum(np.mean(speed),.01)
            energy=(speed/scale).clip(0,6.)**4
            cen=np.average(pts,weights=energy,axis=0)
            vec=pts-cen
            cov=(vec.T*energy)@vec/np.sum(energy)+.015*np.eye(2)
            chol=np.linalg.cholesky(cov)
            direction=np.average(v/(speed[:,None]+.006),weights=energy,axis=0)
            feature.append([*np.quantile(speed/scale,[.25,.5,.75,.9,.98]),
                            *direction,*cen,*np.linalg.eigvalsh(cov)])
            stats.append([*cen,chol[0,0],chol[1,0],chol[1,1]])
        profiles.append(gaussian_filter1d(stats,.9,axis=0,mode="nearest"))
        descriptions.append(gaussian_filter1d(feature,1.4,axis=0,mode="nearest"))
    # Conventional registration only initializes a 1D neural coordinate map.
    # Pair a left section with a downstream right section, with monotone order.
    features=np.array(descriptions)
    features=features/(np.std(features,axis=(0,1))+.14)
    maps=[]
    for left,right in zip(features,features[1:]):
        cost=np.mean((left[:,None]-right[None,:])**2,axis=2)
        n=len(z);origin=np.arange(n)
        starts=origin[None,:]
        offsets=(origin[:,None]-starts)*dz
        cost+=.18*(offsets/.016)**2
        cost[(offsets<-.003)|(offsets>.031)]+=100.
        best=np.full((n,n),1e8);path=np.zeros((n,n),int)
        best[0,:]=cost[0,:]+origin
        for i in range(1,n):
            for j in range(n):
                options=np.arange(max(0,j-3),j+1)
                val=best[i-1,options]+.18*(j-options-1)**2
                p=options[np.argmin(val)]
                path[i,j]=p
                best[i,j]=val.min()+cost[i,j]
        j=n-1;routes=[j]
        for i in reversed(range(1,n)):
            j=path[i,j];routes.append(j)
        mapped=gaussian_filter1d(z[np.array(routes[::-1])]-z,2,mode="nearest")
        maps.append(mapped)
    return np.asarray(z,"f4"),np.asarray(contour,"f4"),np.asarray(profiles,"f4"),np.asarray(maps,"f4")


class SliceFlow(LocalFlow):
    def __init__(self,cfg,st,stats):
        super().__init__(cfg,st["wall_vertices"],st["wall_faces"],st["table"],st["lookup"],len(st["coefficients"]))
        self.load_state_dict(st,strict=False);self.requires_grad_(False)
        for name,value in zip(("axis","outline","profiles","maps"),stats):
            self.register_buffer(name,torch.as_tensor(value,dtype=torch.float32))
        self.gains=nn.Parameter(torch.full((len(cfg["frames"])-1,),cfg["blend"]))
        self.axial=nn.Parameter(torch.ones(len(cfg["frames"])-1))
        self.lateral=nn.Parameter(torch.ones(len(cfg["frames"])-1))

    def at(self,values,z,phase=None):
        q=((z-self.axis[0])/(self.axis[1]-self.axis[0])).clamp(0,len(self.axis)-1.0001)
        i=q.long();a=q-i
        if phase is None: v0,v1=values[i],values[i+1]
        else: v0,v1=values[phase,i],values[phase,i+1]
        if v0.ndim>1:a=a[:,None]
        return torch.lerp(v0,v1,a)

    def encode(self,x,distance=None):
        f=super().encode(x,distance)
        m,b,g=self.spatial(f)
        return dict(x=x,m=m,b=b,d=f["depth"],g=g)

    def spatial_at(self,x,d,frame):
        idx,w=self.grid(x)
        v=self.coefficients[self.lookup[idx].long(),:,frame[:,None],:3]
        v=torch.bmm(w[:,None,:],v.flatten(2)).reshape(-1,2,3)
        vel=torch.lerp(v[:,0],v[:,1],torch.exp(-d/.00045)[:,None])*torch.tanh(d/.00045)[:,None]
        mag=torch.linalg.vector_norm(vel,dim=1).clamp_min(1e-8)
        return vel*torch.clamp(2.5/mag,max=1.)[:,None]

    def decode(self,f,t):
        left,right,s=self.temporal.segment(t.double())
        j=left.argmax(1);r=torch.arange(len(j),device=j.device);a=s.float()
        qa,_=self.temporal.signal(self.temporal.anchors)
        if self.config.get("timing",0.):
            # Estimate the normalized rate of progression from the two observed
            # velocity increments at this point. The harmonic secant slope
            # limits overshoot where a jet first reaches the section.
            norm=f["m"][:,:,:3]/qa.abs().float().pow(.65)[None,:,None]
            delta=norm[:,1:]-norm[:,:-1]
            cross=(delta[:,0]*delta[:,1]).sum(1)
            scale=delta.square().sum(2)+.01
            ratio=(cross/scale[r,j]).clamp(-1,3)
            middle=2*ratio.clamp_min(0)/(1+ratio.clamp_min(0))
            edge=(1.5-.5*ratio).clamp(0,2.4)
            m0=torch.where(j==0,edge,middle)
            m1=torch.where(j==0,middle,edge)
            age=a+a*(1-a)*((1-a)*(m0-1)-a*(m1-1))
            # In the geometric variant a previous secant is available only
            # for the second half. Use ordinary time before the middle anchor.
            amount=self.config["timing"]*(j.float() if self.config.get("dilated") else 1.)
            a=torch.lerp(a,age,amount).clamp(0,1)
        x=f["x"];z=x[:,2];d=f["d"]
        strength=self.axial[j].clamp(0,1.6)*self.config["warp"]
        zl=z
        for _ in range(4):
            zl=z-a*strength*self.at(self.maps,zl,j)
        zr=zl+strength*self.at(self.maps,zl,j)
        outline=self.at(self.outline,z)
        d0=self.at(self.outline,zl);d1=self.at(self.outline,zr)
        p0=self.at(self.profiles,zl,j);p1=self.at(self.profiles,zr,j+1)
        pt=torch.lerp(p0,p1,a[:,None])
        coord=(x[:,:2]-outline[:,:2])/outline[:,2:]
        aligned=coord-pt[:,:2]
        a00=aligned[:,0]/pt[:,2];a11=(aligned[:,1]-pt[:,3]*a00)/pt[:,4]
        def endpoint(prof,geo,zh,phase):
            scaled=torch.stack((prof[:,2]*a00,prof[:,3]*a00+prof[:,4]*a11),1)
            xy=prof[:,:2]+torch.lerp(aligned,scaled,self.config["affine"])
            xy=geo[:,:2]+geo[:,2:]*torch.lerp(coord,xy,self.lateral[j,None].clamp(0,1.5))
            where=torch.cat((xy,zh[:,None]),1)
            return self.spatial_at(where,d,phase)*(geo[:,2:]/outline[:,2:]).square()
        u0=endpoint(p0,d0,zl,j);u1=endpoint(p1,d1,zr,j+1)
        q,_=self.temporal.signal(t)
        amp=(q/(qa[j]*(1-s)+qa[j+1]*s)).float()
        registered=torch.lerp(u0,u1,a[:,None])*torch.lerp(torch.ones_like(amp),amp,.65)[:,None]
        w,pw=self.temporal(t)
        delta=(self.bubble_weights(t)[:,:,None]*f["b"]).sum(1)
        base=(w[:,:,None]*f["m"][:,:,:3]).sum(1)*f["g"][:,None]+delta[:,:3]*f["g"][:,None]
        def smooth(x):
            x=x.clamp(0,1);return x.square()*(3-2*x)
        region=smooth((z+.112)/.012)*smooth((-.036-z)/.014)*smooth(d/.0013)
        if self.config.get("dilated"):
            # Diameter relative to the undilated incoming vessel and transverse
            # displacement of the allowed jet centroids determine the support.
            relative_radius=outline[:,2]/self.config["incoming_radius"]
            lateral_motion=(p1[:,:2]-p0[:,:2]).norm(dim=1)
            region*=smooth((relative_radius-1.65)/.45)*smooth((lateral_motion-.08)/.36)
        # A bounded blend localized to the expanding segment.
        u=torch.lerp(base,registered,(self.gains[j].clamp(0,1)*region)[:,None])
        p=(pw*f["m"][:,:,3]).sum(1)+delta[:,3]
        return torch.cat((u,p[:,None]),1)

    def save(self,path):
        tmp=path.with_suffix(".tmp")
        torch.save(dict(kind="neural10_slice",config=self.config,state=self.state_dict()),tmp)
        tmp.replace(path)


def load_model(path,device="cpu"):
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if ck["kind"]!="neural10_slice":raise ValueError("Expected registered neural section model")
    st=ck["state"]
    net=SliceFlow(ck["config"],st,[st[k] for k in ("axis","outline","profiles","maps")])
    net.load_state_dict(st)
    return net.to(device).eval()


def fit(args):
    tic=time.perf_counter();torch.manual_seed(args.seed);torch.set_num_threads(2)
    ck=torch.load(args.start,map_location="cpu",weights_only=True)
    if ck["kind"]!="neural10_spline":raise ValueError("Expected an allowed neural spline start")
    x,y,d,ids,g,fs=load(args.data)
    if list(fs)!=ck["config"]["frames"]:raise ValueError("Time mismatch")
    args.out.mkdir(parents=True,exist_ok=args.resume)
    cfg=dict(ck["config"],blend=args.blend,warp=args.warp,affine=args.affine,timing=args.timing,dilated=args.dilated)
    opts={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k not in ("device","until","resume")}
    config=dict(options=opts,source_sha256=sha(Path(__file__)),start_sha256=sha(args.start),data_sha256=sha(args.data),
                hypothesis="Register cross-sectional jet shape and ordered axial features across permitted observations; optimize deformation weights using full PINN NS and independent boundaries")
    first=0;prior=0.
    draw=train.pools(g,ids,d,args)
    if args.resume:
        if read_json(args.out/"config.json")!=config:raise ValueError("Changed run config")
        state=torch.load(args.out/"resume.pt",map_location="cpu",weights_only=True)
        first,prior=state["step"],state["training_s"]
        net=load_model(args.out/f"model_{first:06d}.pt",args.device)
    else:
        write_json(args.out/"config.json",config)
        stats=slice_statistics(x,y[:,:,:3],d,g)
        incoming=(stats[0]>-.053)&(stats[0]<-.046)
        cfg["incoming_radius"]=float(stats[1][incoming,2].mean())
        net=SliceFlow(cfg,ck["state"],stats).to(args.device)
        np.savez_compressed(args.out/"split.npz",**draw)
    table=net.table.cpu().numpy()
    cache=train.build_cache(net,g,x,y,draw,args.device)
    opt=torch.optim.Adam([net.gains,net.axial,net.lateral],lr=args.lr)
    if args.resume:opt.load_state_dict(state["optimizer"])
    ready=time.perf_counter()
    for step in range(first+1,args.until+1):
        loss,stats=train.run_batch(net,cache,args,fs,table,draw,step)
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    dt=prior+time.perf_counter()-ready
    net.save(args.out/f"model_{args.until:06d}.pt")
    torch.save(dict(step=args.until,training_s=dt,optimizer=opt.state_dict()),args.out/"resume.pt")
    write_json(args.out/"stage.json",dict(steps=args.until,setup_s=ready-tic,training_s=dt,
                                        gains=net.gains.tolist(),axial=net.axial.tolist(),lateral=net.lateral.tolist(),
                                        metrics={k:float(v.detach()) for k,v in stats.items()}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("start","out"):p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--data",type=Path,default=DEFAULT/"three.json")
    p.add_argument("--device",default="cuda");p.add_argument("--resume",action="store_true")
    p.add_argument("--dilated",action="store_true")
    for k,v in dict(until=30,seed=201126,batch=144,boundary=32,observations=32,
                    bulk_sites=3072,layer_sites=640,obs_sites=1536).items():p.add_argument("--"+k.replace("_","-"),type=int,default=v)
    for k,v in dict(blend=.7,warp=1.,affine=.7,timing=0.,lr=.001,physics=.05,bc_weight=.15,observation_weight=.1,
                    layer_fraction=.2,layer_physics=.2,div_weight=.25).items():p.add_argument("--"+k.replace("_","-"),type=float,default=v)
    fit(p.parse_args())
