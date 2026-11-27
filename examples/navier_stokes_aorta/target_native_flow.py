"""Incompressible finite-volume time evolution on a body-fitted coarse OpenFOAM graph."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
import torch

from .inlet_profile import ContinuousInletProfile
from .three_frame_prepare import REPO, DATA
from .interval_dense_spatial import NativeSpatial
from .target_native_mesh import accumulate


OLD = REPO/"artifacts/aorta_20261119"
NU = 3.365e-6


class MultigridProjection:
    """Conjugate gradient with geometric aggregation and a symmetric V-cycle."""
    def __init__(self,matrix,xyz,depth,spacing):
        matrix=matrix.tocsr()
        self.levels=[]
        self.previous=None
        self.iterations=[]
        self.device=torch.device("cuda")
        def sparse_tensor(a):
            a=a.tocsr()
            return torch.sparse_csr_tensor(torch.as_tensor(a.indptr,device=self.device),
                                           torch.as_tensor(a.indices,device=self.device),
                                           torch.as_tensor(a.data,dtype=torch.float64,device=self.device),
                                           size=a.shape,device=self.device)
        self.sparse_tensor=sparse_tensor
        factor=1.8
        while matrix.shape[0]>800:
            d=np.minimum(depth,.0016)
            keys=np.column_stack((np.floor(xyz/(spacing*factor)),np.floor(np.log1p(d/.00006)/(factor*.55)))).astype("i4")
            _,group=np.unique(keys,axis=0,return_inverse=True)
            nc=group.max()+1
            P=csr_matrix((np.ones(len(group)),(np.arange(len(group)),group)))
            # A Gershgorin bound yields a positive symmetric Jacobi smoother.
            diag=matrix.diagonal()
            norm=np.max(np.asarray(abs(matrix).sum(axis=1)).ravel()/diag)
            smoother=torch.as_tensor(1.5/norm/diag,device=self.device)[:,None]
            self.levels.append((sparse_tensor(matrix),smoother,sparse_tensor(P),sparse_tensor(P.T)))
            counts=np.bincount(group)
            xyz=accumulate(group,xyz,nc)/counts[:,None]
            depth=accumulate(group,depth,nc)/counts
            matrix=(P.T@matrix@P).tocsr()
            factor*=1.8
        self.cholesky=torch.linalg.cholesky(torch.as_tensor(matrix.toarray(),device=self.device))
        print("CUDA pressure hierarchy",*[a.shape[0] for a,_,_,_ in self.levels],len(matrix.diagonal()),flush=True)

    def cycle(self,index,b):
        if index==len(self.levels):
            return torch.cholesky_solve(b,self.cholesky)
        a,w,p,r=self.levels[index]
        x=w*b
        x+=w*(b-a@x)
        x+=p@self.cycle(index+1,r@(b-a@x))
        x+=w*(b-a@x)
        return x+w*(b-a@x)

    def solve(self,b):
        rhs=torch.as_tensor(b.copy(),device=self.device)
        return self.solve_tensor(rhs).cpu().numpy()

    def solve_tensor(self,b):
        a=self.levels[0][0]
        rhs=b[:,None]
        x=torch.zeros_like(rhs) if self.previous is None else self.previous.clone()
        res=rhs-a@x
        z=self.cycle(0,res)
        p=z.clone()
        rz=(res*z).sum()
        tol=1.e-6*torch.linalg.vector_norm(rhs).item()
        for step in range(1,401):
            ap=a@p
            alpha=rz/(p*ap).sum()
            x+=alpha*p
            res-=alpha*ap
            if step%5==0 and torch.linalg.vector_norm(res).item()<tol: break
            z=self.cycle(0,res)
            updated=(res*z).sum()
            p=z+(updated/rz)*p
            rz=updated
        else: raise RuntimeError("GPU projection failed to reach relative residual 1e-6")
        self.previous=x
        self.iterations.append(step)
        return x[:,0]


class Volume:
    def __init__(self, mesh, dt, adjoint, incremental=False, gpu=False, mobility=0.):
        for k in mesh.files:
            setattr(self,k,mesh[k])
        n = len(self.cc)
        self.n=n
        i,j=self.i,self.j
        area=np.linalg.norm(self.sf,axis=1)
        d=self.cc[j]-self.cc[i]
        length=np.maximum(np.linalg.norm(d,axis=1),1e-8)
        area=np.maximum(area,1e-13)
        perp=np.einsum("ij,ij->i",self.sf,d)/area
        k = area / np.maximum(perp,.50*length)
        self.nonorth = self.sf-k[:,None]*d
        self.diff=k*NU
        # Linear distance weights using the common face centre.
        a=np.linalg.norm(self.cc[i]-self.fc,axis=1)
        b=np.linalg.norm(self.cc[j]-self.fc,axis=1)
        self.w = np.clip(a/np.maximum(a+b,1e-10),.03,.97)
        bo=self.boundary_owner
        bd=self.boundary_fc-self.cc[bo]
        ba=np.linalg.norm(self.boundary_sf,axis=1)
        bn=self.boundary_sf/ba[:,None]
        height=np.maximum(abs(np.einsum("ij,ij->i",bd,bn)),.06*np.linalg.norm(bd,axis=1))
        self.bk=ba/np.maximum(height,2e-6)
        inc=self.boundary_patch==0
        out=self.boundary_patch>=2
        self.inc,self.out=inc,out
        self.oi=bo[out]
        self.ins=bo[inc]
        self.out_sf=self.boundary_sf[out]
        self.out_nonorth=self.out_sf-self.bk[out,None]*bd[out]
        profile=ContinuousInletProfile(DATA/"inlet/cont_param/transportProperties")
        self.profile=profile
        self.shape=profile.shape(*self.boundary_fc[inc,:2].T)
        self.in_sf=self.shape*self.boundary_sf[inc,2]
        self.bdiff=accumulate(bo[~out],NU*self.bk[~out],n)
        self.idiff=accumulate(self.ins,NU*self.bk[inc]*self.shape,n)
        self.dsum=accumulate(i,self.diff,n)+accumulate(j,self.diff,n)+self.bdiff
        # Time-independent diagonal approximation for Rhie-Chow pressure correction.
        self.dt=dt
        charflux=.18*area
        incident=accumulate(i,charflux,n)+accumulate(j,charflux,n)
        self.r=self.volume/(self.volume/dt+self.dsum+incident)
        self.r=(1-mobility)*self.r+mobility*dt
        rf=self.r[i]*(1-self.w)+self.r[j]*self.w
        self.kp=k*rf
        self.rface=rf
        self.kout=self.bk[out]*self.r[self.oi]
        diag=accumulate(i,self.kp,n)+accumulate(j,self.kp,n)+accumulate(self.oi,self.kout,n)
        graph=coo_matrix((np.r_[diag,-self.kp,-self.kp],
                          (np.r_[np.arange(n),i,j],np.r_[np.arange(n),j,i])),shape=(n,n)).tocsc()
        self.adjoint=adjoint
        self.incremental=incremental
        self.reg=.08
        if adjoint:
            self.divops=[]
            self.correct=[]
            projection=self.reg*graph
            invmass=self.r/self.volume
            for k in range(3):
                left=(1-self.w)*self.sf[:,k]
                right=self.w*self.sf[:,k]
                diag=accumulate(i,left,n)-accumulate(j,right,n)+accumulate(self.oi,self.out_sf[:,k],n)
                op=coo_matrix((np.r_[diag,right,-left],(np.r_[np.arange(n),i,j],np.r_[np.arange(n),j,i])),
                              shape=(n,n)).tocsr()
                corr=(diags(invmass)@op.T).tocsr()
                self.divops.append(op)
                self.correct.append(corr)
                projection=projection+op@corr
            graph=projection.tocsr() if gpu else projection.tocsc()
            del projection,op,corr
            del d,length,area,ba,bn,bd,perp,k,charflux,incident,rf,left,right,diag
            self.nonorth=None
        print(f"Factoring {n} pressure unknowns ({graph.nnz} entries)",flush=True)
        self.lu=(MultigridProjection(graph,self.cc,self.wall_depth,float(self.spacing)) if gpu else
                 splu(graph,permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0,options={"SymmetricMode":True}))
        self.rows=np.r_[i,j]
        self.cols=np.r_[j,i]
        self.sort=np.lexsort((self.cols,self.rows))
        self.indices=self.cols[self.sort]
        self.ptr=np.r_[0,np.cumsum(np.bincount(self.rows,minlength=n))].astype("i4")
        if self.adjoint:
            return
        # Weighted least squares avoids large Gauss-gradient errors on agglomerates with atypical shapes.
        wt=area/length**2
        gram=np.zeros((n,3,3))
        for a in range(3):
            for b in range(3):
                moment=wt*d[:,a]*d[:,b]
                gram[:,a,b]=accumulate(i,moment,n)+accumulate(j,moment,n)
                bc=ba*bn[:,a]*bn[:,b]
                gram[:,a,b]+=accumulate(bo,bc,n)
        gram+=np.eye(3)[None]*np.maximum(gram.trace(axis1=1,axis2=2)*1e-5,1e-16)[:,None,None]
        inv=np.linalg.inv(gram)
        cv=wt[:,None]*d
        ci=np.einsum("nij,nj->ni",inv[i],cv)
        cj=np.einsum("nij,nj->ni",inv[j],cv)
        cb=np.einsum("nij,nj->ni",inv[self.oi],self.bk[out,None]*bn[out])
        self.grad=[]
        for a in range(3):
            diag=-accumulate(i,ci[:,a],n)+accumulate(j,cj[:,a],n)-accumulate(self.oi,cb[:,a],n)
            self.grad.append(coo_matrix((np.r_[diag,ci[:,a],-cj[:,a]],
                              (np.r_[np.arange(n),i,j],np.r_[np.arange(n),j,i])),shape=(n,n)).tocsr())

    def gradient(self,p):
        return np.column_stack([g@p for g in self.grad])

    def face(self,u):
        return u[self.i]+self.w[:,None]*(u[self.j]-u[self.i])

    def pressure(self,free,last_grad,amplitude,nonorth):
        # Hold the prescribed inlet and wall flux fixed during pressure projection.
        if self.adjoint:
            vin=self.in_sf*amplitude
            div=accumulate(self.ins,vin,self.n)
            for k,op in enumerate(self.divops): div+=op@free[:,k]
            p=self.lu.solve(-div)
            delta_u=np.column_stack([op@p for op in self.correct])
            u=free+delta_u
            phi=np.einsum("ij,ij->i",self.face(u),self.sf)+self.reg*self.kp*(p[self.i]-p[self.j])
            qout=np.einsum("ij,ij->i",u[self.oi],self.out_sf)+self.reg*self.kout*p[self.oi]
            grad_new=self.incremental*(-delta_u/self.r[:,None]) if self.incremental else np.zeros_like(u)
            return u,p,grad_new,phi,qout
        phi=np.einsum("ij,ij->i",self.face(free),self.sf)
        qout=np.einsum("ij,ij->i",free[self.oi],self.out_sf)
        if nonorth:
            phi-=nonorth*self.rface*np.einsum("ij,ij->i",self.face(last_grad),self.nonorth)
            qout-=nonorth*self.r[self.oi]*np.einsum("ij,ij->i",last_grad[self.oi],self.out_nonorth)
        vin=self.in_sf*amplitude
        div=(accumulate(self.i,phi,self.n)-accumulate(self.j,phi,self.n)
             +accumulate(self.oi,qout,self.n)+accumulate(self.ins,vin,self.n))
        p=self.lu.solve(-div)
        phi+=self.kp*(p[self.i]-p[self.j])
        qout+=self.kout*p[self.oi]
        gp=self.gradient(p)
        return free-self.r[:,None]*gp,p,gp,phi,qout

    def step(self,u,gp,phi,qout,amplitude,central,nonorth):
        i,j=self.i,self.j
        direction=getattr(self,"direction",1)
        phi=direction*phi
        qout=direction*qout
        pos,neg=np.maximum(phi,0),np.maximum(-phi,0)
        c1=self.diff+neg; c2=self.diff+pos
        off=csr_matrix((np.r_[c1,c2][self.sort],self.indices,self.ptr),shape=(self.n,self.n))
        diag=(self.volume/self.dt+self.dsum+accumulate(i,pos,self.n)+accumulate(j,neg,self.n)
              +accumulate(self.oi,np.maximum(qout,0),self.n))
        rhs=self.volume[:,None]/self.dt*u
        qin=direction*amplitude*self.in_sf
        rhs[:,2]+= self.idiff*amplitude - accumulate(self.ins,qin*self.shape*amplitude,self.n)
        if direction<0:
            # Original zero-normal-gradient outlets become convective inflows
            # in reverse time. Extrapolate their previous velocity.
            rhs+=accumulate(self.oi,np.maximum(-qout,0)[:,None]*u[self.oi],self.n)
        if central:
            # Deferred bounded central correction to first-order upwind on the coarse mesh.
            extra=(u[j]-u[i])*(self.w*pos+(1-self.w)*neg)[:,None]
            rhs-=central*(accumulate(i,extra,self.n)-accumulate(j,extra,self.n))
        # Implicit predictor with the previous pressure, then project face fluxes.
        residual=rhs-self.volume[:,None]*gp
        pred=u
        for _ in range(7):
            pred=(residual+off@pred)/diag[:,None]
        free=pred+self.r[:,None]*gp
        return self.pressure(free,gp,amplitude,nonorth)


def anchor_native(coords,depth,frame):
    if frame not in (410,415,420):
        raise ValueError("Disallowed anchor")
    with np.load(OLD/f"dense/native_{frame}.npz") as a:
        xyz,near=a["xyz"],a["is_wall_layer"]
        u,p,d=a["U"],a["p"],a["distance_m"]
    sp=NativeSpatial(dict(xyz=torch.from_numpy(xyz),values=torch.from_numpy(np.column_stack((u,p))[:,None,:])))
    field=sp.pos(coords)[0][:,0]
    use=depth<.00025
    def feat(x,h):
        return np.column_stack((x*1000,1.25*np.log1p(h/.00005)))
    r,idx=cKDTree(feat(xyz[near],d[near])).query(feat(coords[use],depth[use]),k=20)
    w=np.exp(-3*(r/r[:,-1:])**2)/np.maximum(r,0.04)**2
    w/=w.sum(1)[:,None]
    shear=(u[near]/d[near,None])[idx]
    vel=np.einsum("nk,nkc,n->nc",w,shear,depth[use])
    blend=np.clip((depth[use]-.00010)/.00015,0,1)
    field[use,:3]=vel*(1-blend[:,None])+field[use,:3]*blend[:,None]
    return field.astype("f8")


def restricted_anchor(args,volume):
    from .target_anchor import OLD
    from .three_frame_prepare import sha
    root=REPO/"artifacts/target10"
    data=root/"solver/foam_init"
    manifest=json.loads((data/f"anchors_{args.first}.json").read_text())
    if manifest["frames"]!=[args.first] or manifest["source"][str(args.first)]!=sha(OLD/f"dense/native_{args.first}.npz"):
        raise ValueError("Restart is not linked to the permitted disjoint anchor vertices")
    original=np.load(root/"native/original/vol.npy",mmap_mode="r")
    group=np.load(args.restriction,mmap_mode="r")
    if not np.allclose(accumulate(group,original,len(volume)),volume,rtol=1e-12,atol=0):
        raise ValueError("Native to coarse restriction map does not match these cell volumes")
    u,p=[np.load(data/f"{name}_{args.first}.npy",mmap_mode="r") for name in ("U","p")]
    fields=[accumulate(group,v*original,len(volume))/volume for v in (*u.T,p)]
    return np.column_stack(fields)


def integrate(args):
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    cfg=vars(args).copy()
    cfg={k:str(v) if isinstance(v,Path) else v for k,v in cfg.items()}
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    if args.steps%2==0 or args.steps%5==0:
        raise ValueError("Use an odd step count coprime with five to skip held timestamps")
    t0,t1=args.first/100,args.end/100
    if t0==t1: raise ValueError("Coincident endpoints")
    with np.load(args.mesh) as mesh:
        sys=Volume(mesh,abs(t1-t0)/args.steps,args.adjoint,args.incremental,args.gpu,args.mobility)
    sys.direction=np.sign(t1-t0)
    anchor=(restricted_anchor(args,sys.volume) if args.restriction else
            anchor_native(sys.cc,sys.wall_depth,args.first))
    u,p=anchor[:,:3].copy(),anchor[:,3].copy()
    gp=np.zeros_like(u) if args.adjoint else sys.gradient(p)
    amp=sys.profile.coefficient(t0)
    resident=None
    if args.resident:
        if not args.gpu or not args.adjoint or args.incremental or t0>t1:
            raise ValueError("Resident integration requires a forward, nonincremental CUDA adjoint projection")
        from .target_native_cuda import CudaVolume
        resident=CudaVolume(sys)
        u=torch.as_tensor(u.copy(),device=resident.device)
        _,_,phi,qout=resident.pressure(u,amp)
        # Keep the geometry and the timing/BC inputs on the host.
        for key in ("divops","correct","rows","cols","sort","indices","ptr","sf","fc","i","j"):
            delattr(sys,key)
    else:
        _,_,gp,phi,qout=sys.pressure(u if args.adjoint else u+sys.r[:,None]*gp,gp,amp,args.nonorth)
    saved_steps=[0,*range(args.stride,args.steps+1,args.stride)]
    if saved_steps[-1]!=args.steps: saved_steps.append(args.steps)
    times=t0+sys.direction*sys.dt*np.asarray(saved_steps)
    position={step:(i if t1>t0 else len(saved_steps)-1-i) for i,step in enumerate(saved_steps)}
    fields=np.lib.format.open_memmap(out/"fields.npy",mode="w+",dtype="f4",
                                    shape=(len(saved_steps),sys.n,4))
    fields[position[0]]=anchor
    diagnostics=[]
    for step in range(1,args.steps+1):
        t=t0+sys.direction*step*sys.dt
        amp=sys.profile.coefficient(t)
        if resident:
            u,p,phi,qout=resident.step(u,phi,qout,amp,args.central)
        else:
            u,p,gp,phi,qout=sys.step(u,gp,phi,qout,amp,args.central,args.nonorth)
        if step%args.stride==0 or step==args.steps:
            host_u,host_p=(u.cpu().numpy(),p.cpu().numpy()) if resident else (u,p)
            vmax=float(np.linalg.norm(host_u,axis=1).max())
            if not np.isfinite(vmax) or vmax>12:
                raise FloatingPointError(f"Diverged at {step}/{args.steps}: {vmax}")
            fields[position[step],:,:3]=host_u
            fields[position[step],:,3]=host_p
            diagnostics.append([step,t,vmax,float(host_p.min()),float(host_p.max()),float(qout.sum())+amp*sys.in_sf.sum()])
        if step%25==0 or step==args.steps:
            vmax=torch.linalg.vector_norm(u,dim=1).max().item() if resident else np.linalg.norm(u,axis=1).max()
            print(f"Step {step}/{args.steps}, elapsed {perf_counter()-start:.1f}s, max U {vmax:.3f}",flush=True)
    order=1 if t1>t0 else -1
    fields.flush()
    np.save(out/"times.npy",times[::order])
    np.savez_compressed(out/"sites.npz",xyz=sys.cc.astype("f4"),depth=sys.wall_depth.astype("f4"))
    (out/"summary.json").write_text(json.dumps(dict(elapsed_s=perf_counter()-start,
        cg_iterations=getattr(sys.lu,"iterations",None),
        columns=["step","time_s","max_U","min_p","max_p","flux_imbalance_m3_s"],history=diagnostics),indent=2))


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--mesh",type=Path,required=True)
    a.add_argument("--output",type=Path,required=True)
    a.add_argument("--first",type=int,choices=(410,415,420),default=410)
    a.add_argument("--end",type=int,choices=(410,415,420),default=420)
    a.add_argument("--steps",type=int,default=251)
    a.add_argument("--stride",type=int,default=4)
    a.add_argument("--central",type=float,default=.25)
    a.add_argument("--nonorth",type=float,default=.5)
    a.add_argument("--adjoint",action="store_true")
    a.add_argument("--incremental",type=float,nargs="?",const=1.,default=0.,
                   help="Include the previous pressure gradient in the implicit momentum predictor.")
    a.add_argument("--gpu",action="store_true",help="Use geometric multigrid and double-precision CG on CUDA.")
    a.add_argument("--resident",action="store_true",help="Run momentum and projection together on the CUDA device.")
    a.add_argument("--restriction",type=Path,help="Initialize with volume-weighted permitted fine-grid anchor values.")
    a.add_argument("--mobility",type=float,default=0.,help="Fraction of the physical dt used in the cell pressure projection.")
    with threadpool_limits(limits=2):
        integrate(a.parse_args())
