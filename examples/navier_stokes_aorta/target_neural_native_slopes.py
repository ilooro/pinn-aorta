"""Endpoint Hermite correction from observed spatial derivatives and physical NS."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from .target_anchor import Anchors,OLD
from .target_native_model import Trajectory
from .target_native_calibration import Response
from .target_neural_wall_diffusion import closest
from .interval_training import NU
from .interval_select import read_dev
from .three_frame_prepare import sha


class Slopes:
    def __init__(self,run,frames):
        self.run=run;self.frames=tuple(frames);self.anchor=Anchors(frames)
        self.x=self.anchor.xyz;self.d=self.anchor.d
        self.tree=cKDTree(self.feature(self.x,self.d))
        self.values=[]
        for frame in frames:
            with np.load(OLD/f"dense/native_{frame}.npz") as z:
                self.values.append(np.column_stack((z["U"],z["p"])))
        self.values=np.stack(self.values,1)
        self.coarse=None

    def cache_forecasts(self):
        fields=[]
        for i in range(0,len(self.x),2048):
            w=self.run.weights(self.x[i:i+2048],self.d[i:i+2048])
            fields.append(np.stack([self.run.at(w,t/100) for t in self.frames],axis=1))
        self.coarse=np.concatenate(fields).astype("f4")

    @staticmethod
    def feature(x,d):
        return np.column_stack((1000*x,3*np.log1p(np.minimum(d,.0015)/.00010)))

    def estimates(self,x,d):
        _,normal,_=closest(self.anchor.wall,x)
        align=np.zeros_like(normal);align[np.arange(len(x)),np.abs(normal).argmin(1)]=1
        e1=np.cross(normal,align);e1/=np.maximum(np.linalg.norm(e1,axis=1,keepdims=True),1e-10)
        e2=np.cross(normal,e1);rot=np.stack((e1,e2,normal),axis=1)
        ds,idx=self.tree.query(self.feature(x,d),k=96)
        delta=self.x[idx]-x[:,None]
        local=np.einsum("nki,nji->nkj",delta,rot)
        within=d<.0012
        local[within,:,2]=self.d[idx[within]]-d[within,None]
        radius=np.maximum(np.sqrt((local*local).mean(1)),.000018)
        q=local/radius[:,None]
        a,b,c=q.transpose(2,0,1)
        basis=np.stack((np.ones_like(a),a,b,c,a*a,b*b,c*c,a*b,a*c,b*c,c**3,a*c*c,b*c*c),2)
        w=np.exp(-2*(ds/np.maximum(ds[:,-1:],1e-6))**2)
        at=(w[:,:,None]*basis).transpose(0,2,1);gram=at@basis
        di=np.arange(basis.shape[-1])
        gram[:,di,di]+=np.array([0,.015,.015,.015,.12,.12,.12,.12,.12,.12,.5,.5,.5])
        kernel=np.linalg.solve(gram,at)
        if self.coarse is None:
            ids,reverse=np.unique(idx,return_inverse=True)
            fields=[]
            for j in range(0,len(ids),2048):
                ix=ids[j:j+2048]
                fw=self.run.weights(self.x[ix],self.d[ix])
                fields.append(np.stack([self.run.at(fw,f/100) for f in self.frames],axis=1))
            coarse=np.concatenate(fields)[reverse.reshape(idx.shape)]
        else:
            coarse=self.coarse[idx]
        native=self.values[idx]
        def ns(values):
            co=np.einsum("njk,nkfc->njfc",kernel,values)
            jac=co[:,1:4]/radius[:,:,None,None]
            jac=np.einsum("nlfi,nlj->njfi",jac,rot)
            lap=2*np.sum(co[:,4:7,:,:3]/radius[:,:,None,None]**2,axis=1)
            ad=-np.einsum("nfj,njfi->nfi",co[:,0,:,:3],jac[:,:,:,:3])
            gp=-jac[:,:,:,3].transpose(0,2,1)
            return NU*lap,ad,gp
        return ns(native),ns(coarse),normal


class SlopeCorrection:
    """Physical velocity correction; uses one compact archive per forecast interval."""
    def __init__(self, archive, mode="viscous", gain=.1):
        with np.load(archive) as z:
            self.x=z["xyz"];self.d=z["d"];self.delta=z[mode]
            self.lo,self.hi=z["frames"].astype(float)/100
        self.gain=gain
        self.tree=cKDTree(Slopes.feature(self.x,self.d))

    def spatial(self,x,d):
        result=np.zeros((len(x),3),"f4")
        near=d<.00095
        if np.any(near):
            q=Slopes.feature(x[near],d[near])
            dist,ids=self.tree.query(q,k=20)
            r=dist/np.maximum(dist[:,-1:],1e-8)
            w=np.exp(-3*r*r)/(.04+r*r);w/=w.sum(1,keepdims=True)
            decay=np.clip((.00095-d[near])/.00045,0.,1.)
            decay=decay**2*(3-2*decay)
            result[near]=(np.einsum("nk,nkc->nc",w,self.delta[ids])*
                          (np.tanh(d[near]/.00018)*decay)[:,None])
        return result

    def __call__(self,x,d,t):
        s=np.clip((np.asarray(t)-self.lo)/(self.hi-self.lo),0.,1.)
        return self.spatial(x,d)*(self.gain*4*s*(1-s)).reshape(-1,1)


def build(runpath,out,frames,n):
    cfg=json.loads((runpath/"config.json").read_text())
    if not set(frames)<={410,415,420} or cfg["first"]!=frames[0] or cfg["end"]<frames[1]:
        raise ValueError("Invalid independent trajectory interval")
    run=Trajectory(runpath);model=Slopes(run,frames)
    model.cache_forecasts()
    pool=np.where(model.d<.00105)[0]
    ids=np.random.default_rng(291119).choice(pool,min(n,len(pool)),replace=False)
    stored={}
    for start in range(0,len(ids),448):
        idx=ids[start:start+448];x=model.x[idx];d=model.d[idx]
        high,low,normal=model.estimates(x,d)
        dd=[a-b for a,b in zip(high,low)]
        values={"viscous":dd[0],"gradp":dd[2],"residual":sum(dd)}
        mag=np.linalg.norm(model.values[idx,:,:3],axis=-1).mean(1,keepdims=True)
        for name,f in values.items():
            c=(frames[1]-frames[0])*.00125*(f[:,0]-f[:,1])
            c-=np.exp(-d/.0005)[:,None]*(c*normal).sum(1,keepdims=True)*normal
            c*=np.minimum(1.,(.02+mag)/np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1e-9))
            stored.setdefault(name,[]).append(c.astype("f4"))
    if out.exists(): raise FileExistsError(out)
    np.savez_compressed(out,xyz=model.x[ids],d=model.d[ids],frames=np.asarray(frames),train_indices=ids,
                        source_sha256=sha(Path(__file__)),trajectory_sha256=sha(runpath/"fields.npy"),
                        **{k:np.concatenate(v) for k,v in stored.items()})


def check_archive(runpath,archive,calib,out):
    modes=[SlopeCorrection(archive,n) for n in ("viscous","gradp","residual")]
    if (modes[0].lo,modes[0].hi)!=(4.10,4.20): raise ValueError("Endpoint proxy only")
    anchor=Anchors((410,420));run=Trajectory(runpath);response=Response(np.load(calib));result={}
    for kind in ("native","projected"):
        x,truth=read_dev(OLD/"data/midpoint",kind,415);d=anchor.wall.depths(x)
        w=run.weights(x,d);r=run.at(w,4.15)[:,:3];a=run.at(w,4.10)[:,:3];b=run.at(w,4.20)[:,:3]
        pair=anchor.predict(x,d)[:,:,:3]
        da,db=pair[:,0]-a,pair[:,1]-b
        s=.5**(4-2*np.exp(-d/.001))[:,None]
        base=r+(1-s)*da+s*db
        m=response.transform(x,d)[:,0]
        dot=lambda v:np.einsum("ni,nij->nj",v,m)
        base+=np.exp(-d/.00065)[:,None]*(dot(r)-.5*dot(a)-s*dot(b))
        scores={"baseline":float(np.linalg.norm(base-truth[:,:3])/np.linalg.norm(truth[:,:3]))}
        pieces=[k.spatial(x,d) for k in modes]
        for name,vec in zip(("viscous","gradp","residual","average"),pieces+[.5*(pieces[0]+pieces[1])]):
            for g in (.1,.25,.5):
                scores[f"{name}_{g}"]=float(np.linalg.norm(base+g*vec-truth[:,:3])/np.linalg.norm(truth[:,:3]))
        result[kind]=scores
        print(kind,scores,flush=True)
    with out.open("x") as f: json.dump(result,f,indent=2)


def inspect(runpath,calib,out):
    cfg=json.loads((runpath/"config.json").read_text())
    if [cfg["first"],cfg["end"]]!=[410,420]: raise ValueError("Expected endpoint run")
    out.mkdir(parents=True,exist_ok=False)
    run=Trajectory(runpath);model=Slopes(run,(410,420))
    response=Response(np.load(calib)) if calib else None
    result={}
    for kind in ("native","projected"):
        x,truth=read_dev(OLD/"data/midpoint",kind,415);truth=truth[:,:3]
        d=model.anchor.wall.depths(x);fw=run.weights(x,d)
        pred=run.at(fw,4.15)[:,:3];v0=run.at(fw,4.10)[:,:3];v1=run.at(fw,4.20)[:,:3]
        vv=np.stack((v0,v1),1)
        exact=model.anchor.predict(x,d)[:,:,:3]
        d0,d1=(exact-vv).transpose(1,0,2)
        ratef=(run.at(fw,4.104)[:,:3]-v0)/.004
        ratel=(v1-run.at(fw,4.196)[:,:3])/.004
        knownrate=np.stack((ratef,ratel),1)
        high,low,n=model.estimates(x,d)
        dd=[a-b for a,b in zip(high,low)]
        baselines={"fixed":pred+(1-.5**2)*d0+.5**2*d1,
                   "depth":pred+(1-.5**(4-2*np.exp(-d/.001)))[:,None]*d0+(.5**(4-2*np.exp(-d/.001)))[:,None]*d1}
        if response:
            m=response.transform(x,d)[:,0]
            dot=lambda v: np.einsum("ni,nij->nj",v,m)
            baselines["scale"]=baselines["fixed"]+np.exp(-d/.00065)[:,None]*(dot(pred)-.5*dot(v0)-.25*dot(v1))
        parts={"viscous":dd[0],"advective":dd[1],"visc_adv":dd[0]+dd[1],"residual":sum(dd),
               "gradp":dd[2],"corrected_rate":sum(high)-knownrate}
        def error(v):return float(np.linalg.norm(v-truth)/np.linalg.norm(truth))
        scores={}
        for base,v in baselines.items():
            scores[base]=error(v)
            for name,force in parts.items():
                hermite=.1*.125*(force[:,0]-force[:,1])
                gate=np.tanh(d/.00018)[:,None]
                # Near the wall the persistent velocity component is tangent.
                c=hermite-np.exp(-d/.0005)[:,None]*(hermite*n).sum(1,keepdims=True)*n
                # Limit acceleration corrections beyond the observed local
                # signal; strong stencil outliers arise from native mesh noise.
                mag=np.linalg.norm(exact,axis=-1).mean(1,keepdims=True)
                c*=np.minimum(1.,(.02+mag)/np.maximum(np.linalg.norm(c,axis=1,keepdims=True),1e-9))
                for gain in (.1,.25,.5,1.):
                    scores[f"{base}_{name}_{gain}"]=error(v+gain*gate*c)
        np.savez_compressed(out/f"{kind}.npz",xyz=x,d=d,truth_reference_norm=np.linalg.norm(truth),
                            **baselines,**parts)
        result[kind]=scores
        print(kind,sorted(scores.items(),key=lambda a:a[1])[:10],flush=True)
        (out/"midpoint.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path);p.add_argument("out",type=Path);p.add_argument("--calibration",type=Path)
    p.add_argument("--build",nargs=2,type=int,metavar=("START","END"))
    p.add_argument("--sites",type=int,default=32000)
    p.add_argument("--check-archive",type=Path)
    a=p.parse_args()
    with threadpool_limits(limits=2):
        if a.build:build(a.run,a.out,a.build,a.sites)
        elif a.check_archive:check_archive(a.run,a.check_archive,a.calibration,a.out)
        else:inspect(a.run,a.calibration,a.out)
