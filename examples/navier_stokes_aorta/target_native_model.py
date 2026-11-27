"""Physical lifting of a boundary-fitted trajectory onto isolated spatial anchors."""
import argparse
import json
from pathlib import Path
from collections import OrderedDict
import hashlib
import numpy as np
import torch

from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from .target_anchor import Anchors, OLD
from .three_frame_prepare import REPO


class Trajectory:
    def __init__(self,directory):
        loc=Path(directory)
        self.times=np.load(loc/"times.npy")
        self.field=np.load(loc/"fields.npy",mmap_mode="r")
        with np.load(loc/"sites.npz") as sites:
            self.xyz=sites["xyz"];self.d=sites["depth"]
        self.tree=cKDTree(self.feature(self.xyz,self.d))
        self.neighbours=24

    @staticmethod
    def feature(x,d):
        return np.column_stack((x*1000,1.1*np.log1p(np.minimum(.0018,d)/.000075)))

    @staticmethod
    def vel_factor(d):
        return np.tanh(d/.00035)

    def weights(self,x,d):
        coord=self.feature(x,d)
        dist,idx=self.tree.query(coord,k=self.neighbours)
        delta=(self.tree.data[idx]-coord[:,None])/np.maximum(dist[:,-1:],1e-8)[:,:,None]
        r=dist/np.maximum(dist[:,-1:],1e-8)
        w=np.exp(-3*r*r)/(.04+r*r)
        design=np.concatenate((np.ones_like(r)[:,:,None],delta),axis=2)
        at=(w[:,:,None]*design).transpose(0,2,1)
        gram=at@design
        diag=np.arange(5);gram[:,diag,diag]+=np.array([0,.025,.025,.025,.06])
        e=np.zeros((len(d),5,1));e[:,0]=1
        wt=(np.linalg.solve(gram,e).transpose(0,2,1)@at)[:,0]
        wf=wt*self.vel_factor(d)[:,None]/np.maximum(self.vel_factor(self.d[idx]),.012)
        return idx,wt,wf

    def at(self,weight,t):
        idx,wp,wu=weight
        t=np.clip(t,self.times[0],self.times[-1])
        k=np.clip(np.searchsorted(self.times,t,side="right")-1,0,len(self.times)-2)
        s=(t-self.times[k])/(self.times[k+1]-self.times[k])
        def load(k):
            if np.ndim(k)==0: v=self.field[k,idx]
            else: v=self.field[k[:,None],idx]
            return np.column_stack((np.einsum("nk,nkc->nc",wu,v[:,:,:3]),
                                    np.einsum("nk,nk->n",wp,v[:,:,3])))
        f0=load(k);f1=load(k+1)
        return f0+(f1-f0)*np.asarray(s).reshape(-1,1)


class Lift(torch.nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.frames=spec["frames"];self.ts=np.array(self.frames)/100.
        self.anchor=Anchors(self.frames)
        self.runs=[Trajectory(REPO/p) for p in spec["runs"]]
        self.memory=OrderedDict()
        self.power=spec.get("power",1.)
        self.wall_power=spec.get("wall_power",self.power)
        self.wall_shift=spec.get("wall_shift",0.)
        self.reference_interval=spec.get("reference_interval_s")
        self.layer_plateau=spec.get("layer_plateau",False)
        self.response_scale=spec.get("response_scale_m",.00065)
        self.extra=OrderedDict()
        self.responses=[]
        if spec.get("responses"):
            from .target_native_calibration import Response
            for path in spec["responses"]:
                with np.load(REPO/path) as values:
                    self.responses.append(Response(values))
        self.wall_runs=[]
        if spec.get("wall_runs"):
            from .target_wall_flow import WallTrajectory
            self.wall_runs=[WallTrajectory(REPO/path) for path in spec["wall_runs"]]
        self.wall_fraction=spec.get("wall_fraction",0.)
        self.wall_end_power=spec.get("wall_end_power",1.)

    def prepare_extra(self,x):
        d=self.anchor.wall.depths(x)
        skin=np.exp(-d/self.response_scale)[:,None]
        layer=skin
        if self.layer_plateau:
            w=np.clip((.0012-d[:,None])/.0007,0,1)
            layer=w*w*(3-2*w)
        power=self.power+(self.wall_power-self.power)*layer
        response=[r.transform(x,d)[:,0,0,0,None] for r in self.responses]
        walls=[r.weights(x,d) for r in self.wall_runs]
        return skin,power,response,walls

    def prepare(self,x):
        d=self.anchor.wall.depths(x)
        fs=self.anchor.predict(x,d)
        spatial,depth=x,d
        if self.wall_shift:
            from .target_wall_shift import normal
            take=d<.0025
            spatial=x.copy()
            delta=np.zeros_like(d)
            delta[take]=self.wall_shift*d[take]*np.exp(-d[take]/.0004)
            spatial[take]+=normal(self.anchor.wall,x[take])*delta[take,None]
            depth=d+delta
        parts=[]
        for j,run in enumerate(self.runs):
            weights=run.weights(spatial,depth)
            a=run.at(weights,self.ts[j]); b=run.at(weights,self.ts[j+1])
            parts.append((weights,a,b))
        return fs,parts

    def fields(self,x,t):
        key=(len(x),hashlib.blake2b(np.ascontiguousarray(x),digest_size=12).digest())
        if key not in self.memory:
            self.memory[key]=self.prepare(x)
            self.extra[key]=self.prepare_extra(x)
            if len(self.memory)>40:
                expired,_=self.memory.popitem(last=False)
                del self.extra[expired]
        self.memory.move_to_end(key)
        fs,parts=self.memory[key]
        skin,power,response,walls=self.extra[key]
        out=np.empty((len(t),4),"f4")
        interval=np.clip(np.searchsorted(self.ts,t,side="right")-1,0,len(self.ts)-2)
        for j,run in enumerate(self.runs):
            pick=np.where(interval==j)[0]
            if not len(pick): continue
            w,a,b=parts[j]
            s=np.clip((t[pick]-self.ts[j])/(self.ts[j+1]-self.ts[j]),0,1)[:,None]
            exponent=power[pick]
            if self.reference_interval:
                # Preserve the proxy's decorrelation time when moving from
                # the 100 ms endpoint diagnostic to a 50 ms anchor interval.
                span=self.ts[j+1]-self.ts[j]
                exponent=1+(exponent-1)*span/self.reference_interval
            corr=s**exponent
            pred=run.at(tuple(m[pick] for m in w),t[pick])
            out[pick]=pred+(1-corr)*(fs[pick,j]-a[pick])+corr*(fs[pick,j+1]-b[pick])
            if response:
                departure=pred[:,:3]-(1-s)*a[pick,:3]-corr*b[pick,:3]
                out[pick,:3]+=skin[pick]*response[j][pick]*departure
            if walls:
                wall=self.wall_runs[j]
                ww=tuple(q[pick] for q in walls[j])
                end_weight=s**self.wall_end_power
                wp=wall.at(ww,t[pick])+(1-end_weight)*(fs[pick,j,:3]-wall.at(ww,self.ts[j]))
                wp+=end_weight*(fs[pick,j+1,:3]-wall.at(ww,self.ts[j+1]))
                # Only blend the boundary-layer approximation within its domain.
                d=-self.response_scale*np.log(np.maximum(skin[pick],1e-18))
                frac=self.wall_fraction*np.clip((.00115-d)/.00065,0,1)
                out[pick,:3]=(1-frac)*out[pick,:3]+frac*wp
        return out

    def forward(self,xyzt):
        v=xyzt.detach().cpu().numpy()
        return torch.from_numpy(self.fields(v[:,:3],v[:,3].astype(float))).to(xyzt.device)


def load_model(path,device="cpu"):
    return Lift(json.loads(Path(path).read_text())).eval()


def diagnostic(run,output):
    spec=dict(frames=[410,420],runs=[str(run)])
    model=Lift(spec)
    rows={}
    for kind in ("projected","native"):
        with np.load(OLD/f"data/midpoint/dev_{kind}_415.npz") as z:
            x=z["xyz"];truth=np.column_stack((z["U"],z["p"]))
        d=model.anchor.wall.depths(x)
        w=model.runs[0].weights(x,d)
        raw=model.runs[0].at(w,4.15)
        f=model.fields(x,np.full(len(x),4.15))
        rows[kind]={}
        for name,estimate in (("forecast",raw),("two_anchor",f)):
            rows[kind][name]=[float(np.linalg.norm((estimate-truth)[:,idx])/np.linalg.norm(truth[:,idx]))
                              for idx in (slice(0,3),3)]
    print(json.dumps(rows,indent=2))
    with output.open("x") as f: json.dump(rows,f,indent=2)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("output",type=Path)
    args=p.parse_args()
    with threadpool_limits(limits=2): diagnostic(args.run,args.output)
