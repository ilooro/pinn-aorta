"""Train neural temporal modes by collocation along material directions in space-time."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from .neural10_model import load_model
from .neural10_model import CubicGrid
from .neural10_data import SOURCE, sha, write_json
from .neural10_time import TemporalBasis


def evaluate(net, x, t, segment, device, with_basis=True):
    """Evaluate the network and the Jacobian in its segment's velocity weights."""
    degree = net.config["harmonics"]
    fields, ids, weights, depths = [], [], [], []
    with torch.no_grad():
        for start in range(0,len(x),2048):
            sl = slice(start,start+2048)
            xx = torch.as_tensor(x[sl],dtype=torch.float32,device=device)
            tt = torch.as_tensor(t[sl],dtype=torch.float32,device=device)
            e = net.encode(xx)
            fields.append(net.decode(e,tt).cpu().numpy())
            depths.append(e["depth"].cpu().numpy())
            if with_basis:
                tw = net.bubble_weights(tt)[:,segment*degree:(segment+1)*degree]
                sw = (torch.tanh(e["depth"]/.00045)[:,None]*e["cw"])[:,:,None]
                weights.append((sw*tw[:,None,:]).reshape(len(xx),-1).cpu().numpy())
                ids.append((degree*e["ci"][:,:,None]+torch.arange(degree,device=device)).reshape(len(xx),-1).int().cpu().numpy())
    matrix = None
    if with_basis:
        size = 64*degree
        matrix = sparse.csr_matrix((np.concatenate(weights).ravel(),np.concatenate(ids).ravel(),
                     np.arange(0,len(x)*size+1,size,dtype=np.int32)),shape=(len(x),net.coarse.size*degree))
    return np.concatenate(fields),matrix,np.concatenate(depths)


def circulation(net, rng, sites, seg, lo, hi, opt):
    # Kelvin circulation supplies a complementary pressure-independent test
    # of transport in the core. Physical viscous momentum remains in the main loss.
    n = len(sites)
    t = rng.uniform(lo,hi,n)
    _,_,depth = evaluate(net,sites,t,seg,opt.device,False)
    sel = (depth>.0018)&(sites[:,2]>-.13)&(sites[:,2]<-.004)
    x,t,depth = sites[sel],t[sel],depth[sel]
    if not len(x):
        raise ValueError("No deep interior sites for circulation.")
    a = rng.normal(size=(len(x),3))
    a /= np.linalg.norm(a,axis=1)[:,None]
    b = np.cross(a,rng.normal(size=a.shape))
    b /= np.linalg.norm(b,axis=1)[:,None]
    angles = np.arange(6)*np.pi/3.
    radius = np.minimum(.22*depth,rng.uniform(.0008,.0025,len(x)))
    loop = (x[:,None]+radius[:,None,None]*(a[:,None]*np.cos(angles)[None,:,None]+b[:,None]*np.sin(angles)[None,:,None])).astype("f4")
    v,_,d = evaluate(net,loop.reshape(-1,3),np.repeat(t,6),seg,opt.device,False)
    v = v[:,:3].reshape(-1,6,3)
    cap = np.minimum(.001+abs(loop[:,:,2]+.0005),np.maximum(.0001,loop[:,:,2]+.1323))
    d = np.minimum(d.reshape(-1,6),cap)
    dt = np.minimum(opt.dt, (.9*d/np.maximum(.01,np.linalg.norm(v,axis=2))).min(1))
    t0,t1 = np.maximum(lo,t-dt/2),np.minimum(hi,t+dt/2)
    x0 = loop-(t-t0)[:,None,None]*v
    x1 = loop+(t1-t)[:,None,None]*v
    directions = []
    for coords in (x0,x1):
        dirs = .5*(np.roll(coords,-1,axis=1)-np.roll(coords,1,axis=1))
        directions.append(dirs/(6*radius*(t1-t0))[:,None,None])
    mats=[None]*3
    residual=np.zeros(len(x))
    for j in range(6):
        f0,a0,_=evaluate(net,x0[:,j],t0,seg,opt.device)
        f1,a1,_=evaluate(net,x1[:,j],t1,seg,opt.device)
        for k in range(3):
            w0,w1=[d[:,j,k].astype("f4") for d in directions]
            op=sparse.diags(w1)@a1-sparse.diags(w0)@a0
            mats[k]=op if mats[k] is None else mats[k]+op
            residual+=f1[:,k]*w1-f0[:,k]*w0
    weight=(opt.kelvin*.025/(1+(residual/opt.huber)**2)**.25).astype("f4")
    return [(sparse.diags(weight)@m).tocsr() for m in mats],(weight*residual).astype("f4")


def fit(opt):
    tic = perf_counter()
    opt.out.mkdir(parents=True,exist_ok=False)
    args = {k:str(v) if isinstance(v,Path) else v for k,v in vars(opt).items()}
    write_json(opt.out/"config.json",dict(options=args,initial_sha256=sha(opt.start),code_sha256=sha(Path(__file__)),
        hypothesis="Minimize a space-time material momentum residual of the subnetworks and the spatial divergence of their full velocity."))
    torch.set_num_threads(2)
    model = load_model(opt.start,opt.device)
    cfg = model.config
    cfg["pressure"] = opt.pressure
    model.temporal = TemporalBasis(cfg["frames"],model.table,opt.velocity,opt.pressure).to(opt.device)
    cfg["velocity"] = opt.velocity
    if opt.coarse_spacing and opt.coarse_spacing != model.coarse.spacing:
        if model.bubbles.detach().abs().max()>1e-7:
            raise ValueError("A new spatial correction basis requires zero original bubbles")
        origin=(np.asarray(cfg["origin"])-3*opt.coarse_spacing).tolist()
        end=np.asarray(cfg["origin"])+np.asarray(cfg["shape"])*cfg["spacing"]
        shape=(np.ceil((end-origin)/opt.coarse_spacing).astype(int)+3).tolist()
        cfg.update(coarse_origin=origin,coarse_shape=shape,coarse_spacing=opt.coarse_spacing)
        model.coarse=CubicGrid(origin,shape,opt.coarse_spacing).to(opt.device)
        model.bubbles=torch.nn.Parameter(torch.zeros(model.coarse.size,len(cfg["frames"])-1,4,device=opt.device))
    model.extend_bubbles(opt.degree)
    anchors = np.array(cfg["frames"])/100
    with np.load(SOURCE/"data/geometry.npz") as g:
        bulk = g["bulk_xyz"]
        layer = g["layer_xyz"]
        inlet,outlet = g["inlet_xyz"],g["outlet_xyz"]
    dense = np.load(SOURCE/"dense/spatial_ids.npz")
    rng = np.random.default_rng(opt.seed)
    history = []
    draws = {}
    for epoch in range(opt.epochs):
        for seg,(lo,hi) in enumerate(zip(anchors,anchors[1:])):
            sites = np.concatenate((bulk[rng.integers(len(bulk),size=opt.samples//2)],
                                    dense["xyz"][rng.integers(len(dense["xyz"]),size=opt.samples*2//5)],
                                    layer[rng.integers(len(layer),size=opt.samples//10)]))
            n = len(sites)
            clocks = rng.uniform(lo,hi,n)
            nt = n//8
            clocks[:nt] = rng.integers(round(lo*100),round(hi*100)+1,size=nt)/100.
            center,_,depth = evaluate(model,sites,clocks,seg,opt.device,False)
            v = center[:,:3]
            speed = np.maximum(.01,np.linalg.norm(v,axis=1))
            capdist = np.minimum(abs(sites[:,2]-inlet[:,2].mean()), np.maximum(.00002,sites[:,2]-outlet[:,2].max()))
            margin = np.minimum(depth,capdist)
            # Every spatial probe stays inside a ball in the lumen. Near the
            # ends of the time interval, use the corresponding one-sided pair.
            dt = np.maximum(1e-6,np.minimum(rng.uniform(.45,1.0,n)*opt.dt,.85*margin/speed))
            earlier = np.maximum(lo,clocks-dt/2)
            later = np.minimum(hi,clocks+dt/2)
            delta = later-earlier
            x0 = sites-(clocks-earlier)[:,None]*v
            x1 = sites+(later-clocks)[:,None]*v
            v0,a0,_ = evaluate(model,x0,earlier,seg,opt.device)
            v1,a1,_ = evaluate(model,x1,later,seg,opt.device)
            material = (v1[:,:3]-v0[:,:3])/delta[:,None]
            momentum_matrix = sparse.diags((1/delta).astype("f4"))@(a1-a0)
            del a1,a0
            h = np.clip(.38*margin,1e-7,opt.h)
            gradp = np.zeros_like(v)
            lap = np.zeros_like(v)
            div = np.zeros(n,dtype="f4")
            derivatives = []
            for axis in range(3):
                off = np.zeros_like(sites)
                off[:,axis] = h
                plus,ap,_ = evaluate(model,sites+off,clocks,seg,opt.device)
                minus,am,_ = evaluate(model,sites-off,clocks,seg,opt.device)
                gradp[:,axis] = (plus[:,3]-minus[:,3])/(2*h)
                lap += ((plus[:,:3]-center[:,:3])+(minus[:,:3]-center[:,:3]))/h[:,None]**2
                div += (plus[:,axis]-minus[:,axis])/(2*h)
                derivatives.append((sparse.diags((.5/h).astype("f4"))@(ap-am)).tocsr())
            residual = material+gradp-3.365e-6*lap
            # Reduce leverage of unresolved derivative spikes and very small
            # differences on the triangulated boundary.
            weight = (.025*np.sqrt(np.clip(depth/.0005,.025,1))/
                         (1+(np.linalg.norm(residual,axis=1)/opt.huber)**2)**.25).astype("f4")
            momentum_matrix = (sparse.diags(weight)@momentum_matrix).tocsr()
            div_weight = (opt.div_weight*weight).astype("f4")
            derivatives = [(sparse.diags(div_weight)@a).tocsr() for a in derivatives]
            continuity=(div_weight*div).astype("f4")
            if opt.kelvin:
                K,kr=circulation(model,rng,sites[:opt.loops],seg,lo,hi,opt)
                derivatives=[sparse.vstack((d,k),format="csr") for d,k in zip(derivatives,K)]
                continuity=np.r_[continuity,kr]
            used = np.unique(np.concatenate([m.indices for m in [momentum_matrix,*derivatives]]))
            A = momentum_matrix[:,used].tocsr()
            D = [m[:,used].tocsr() for m in derivatives]
            del derivatives,momentum_matrix
            AT = A.T.tocsr()
            DT = [m.T.tocsr() for m in D]
            rhs = AT@(-weight[:,None]*residual).astype("f4")
            rhs += np.stack([m@(-continuity) for m in DT],1)
            diag = np.asarray(A.power(2).sum(0)).ravel()
            ridge = np.maximum(.02,diag)*opt.ridge+.002
            def normal(x):
                divergence = sum(m@x[:,i] for i,m in enumerate(D))
                return AT@(A@x)+np.stack([m@divergence for m in DT],1)+ridge[:,None]*x
            precond = 1/(diag[:,None]+ridge[:,None]+np.stack([np.asarray(m.power(2).sum(0)).ravel() for m in D],1))
            coef = np.zeros_like(rhs)
            r = rhs.copy()
            d = precond*r
            dot = (r*d).sum(dtype="f8")
            for _ in range(opt.iterations):
                image = normal(d)
                alpha = dot/max((d*image).sum(dtype="f8"),1e-30)
                coef += d*alpha
                r -= image*alpha
                z = precond*r
                nxt = (r*z).sum(dtype="f8")
                d = z+(nxt/max(dot,1e-30))*d
                dot = nxt
            full = np.zeros((model.coarse.size*opt.degree,3),"f4")
            full[used] = coef*opt.step
            with torch.no_grad():
                index = slice(seg*opt.degree,(seg+1)*opt.degree)
                model.bubbles[:,index,:3] += torch.as_tensor(full.reshape(-1,opt.degree,3),device=opt.device)
            key = f"e{epoch}_s{seg}"
            draws[key+"_sites"] = sites
            draws[key+"_times"] = clocks
            draws[key+"_dt"] = dt
            history.append(dict(epoch=epoch+1,segment=seg,n=n,dt_median=float(np.median(dt)),step_rms=float(np.sqrt(np.mean(coef**2))),
                mom_rms=float(np.sqrt(np.mean(residual**2))),div_rms=float(np.sqrt(np.mean(div**2))),elapsed_s=perf_counter()-tic))
            print(history[-1],flush=True)
        model.save(opt.out/f"model_{epoch+1:03d}.pt")
        write_json(opt.out/"history.json",history)
    np.savez_compressed(opt.out/"collocation.npz",**draws)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("start",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--velocity",default="flow")
    p.add_argument("--pressure",default="lagged_diameter")
    for k,v in dict(samples=30000,degree=3,iterations=28,epochs=1,seed=201126,loops=9000).items():
        p.add_argument("--"+k,type=int,default=v)
    for k,v in dict(dt=.004,h=.00065,ridge=1.,step=.85,div_weight=.35,huber=12.,kelvin=0.,coarse_spacing=0.).items():
        p.add_argument("--"+k.replace("_","-"),type=float,default=v)
    with threadpool_limits(limits=2):
        fit(p.parse_args())
