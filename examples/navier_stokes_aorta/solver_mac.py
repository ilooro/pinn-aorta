"""Finite-volume pressure projection prior on an immersed Cartesian staggered mesh.

Only the approved native vertex packs provide anchor values. Boundary geometry uses
4.10 s surfaces with field arrays disabled. Time stepping and output nodes are
independent of the hidden CFD data; exact hidden timestamps are excluded.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pyvista as pv
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from scipy import sparse
from scipy.sparse.linalg import cg, LinearOperator, splu
from scipy.spatial import cKDTree
from scipy.ndimage import label
from threadpoolctl import threadpool_limits
import torch

from .three_frame_prepare import ROOT, REPO, NATIVE, DATA, read_mesh
from .inlet_profile import ContinuousInletProfile
from .interval_dense_spatial import fit, restore

PRIOR = REPO / "artifacts/aorta_20261119"
OUT = REPO / "artifacts/target10/solver"
NU = 3.365e-6


def geometry(h):
    patches = [read_mesh(NATIVE / part / "source_4.10.vtp").triangulate()
               for part in ("aortaWall", "inlet", "outlet1", "outlet2")]
    obj = patches[0].merge(patches[1:]).clean().extract_surface().triangulate()
    bounds = np.array(obj.bounds).reshape(3, 2)
    shape = np.ceil(np.diff(bounds, axis=1)[:, 0]/h).astype(int)+6
    origin = bounds[:, 0]-2*h
    origin[2] = bounds[2, 1] - (shape[2]-3.5)*h
    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(obj)
    stencil.SetOutputOrigin(*origin)
    stencil.SetOutputSpacing(h,h,h)
    stencil.SetOutputWholeExtent(0,int(shape[0])-1,0,int(shape[1])-1,0,int(shape[2])-1)
    out = vtk.vtkImageStencilToImage()
    out.SetInputConnection(stencil.GetOutputPort())
    out.SetInsideValue(1)
    out.SetOutsideValue(0)
    out.SetOutputScalarTypeToUnsignedChar()
    out.Update()
    mask = vtk_to_numpy(out.GetOutput().GetPointData().GetScalars()).reshape(shape,order="F").copy()
    regions, number = label(mask)
    if number > 1:
        mask = regions == (1+np.bincount(regions.ravel())[1:].argmax())
    ijk = np.argwhere(mask)
    xyz = origin+ijk*h
    return origin,shape,ijk,xyz,patches


class Projection:
    """Cell aggregation V-cycle for the symmetric pressure Poisson matrix."""
    def __init__(self, A, ijk):
        self.levels=[]
        while len(ijk)>280:
            coarse,inv=np.unique(ijk//2,axis=0,return_inverse=True)
            prolong=sparse.csr_matrix((np.ones(len(inv)),(np.arange(len(inv)),inv)),
                                      shape=(len(inv),len(coarse)))
            self.levels.append((A, .72/A.diagonal(), prolong, prolong.T.tocsr()))
            A=(prolong.T@A@prolong).tocsr()
            ijk=coarse
        self.low=splu(A.tocsc())
        self.op=LinearOperator(self.levels[0][0].shape,matvec=lambda x:self.cycle(0,x))
    def cycle(self,i,b):
        if i==len(self.levels):
            return self.low.solve(b)
        A,s,P,R=self.levels[i]
        x=s*b
        x+=s*(b-A@x)
        x+=P@self.cycle(i+1,R@(b-A@x))
        x+=s*(b-A@x)
        x+=s*(b-A@x)
        return x
    def solve(self,b,guess):
        p,info=cg(self.levels[0][0],b,x0=guess,rtol=2e-6,atol=1e-12,M=self.op,maxiter=100)
        if info: raise RuntimeError(f"Pressure solver convergence {info}")
        return p


class Mesh:
    def __init__(self,h,nu_num):
        self.h,self.nu_num=h,nu_num
        self.conservative=True
        self.origin,self.shape,self.ijk,self.xyz,patches=geometry(h)
        n=len(self.xyz)
        ids=np.full(self.shape,-1,dtype=np.int32)
        ids[tuple(self.ijk.T)]=np.arange(n)
        self.left=[]; self.right=[]; self.axis=[]; self.sign=[]; kinds=[]
        wall=cKDTree(patches[0].points)
        caps=[cKDTree(p.points) for p in patches[1:]]
        self.adj=np.empty((n,3,2),np.int32)
        self.face=np.empty_like(self.adj)
        for a in range(3):
            ea=np.eye(3,dtype=int)[a]
            for s in (-1,1):
                j=ids[tuple((self.ijk+s*ea).T)]
                self.adj[:,a,(1+s)//2]=j
                sel=np.flatnonzero((j<0) | (s==1))
                r=j[sel]; active=r>=0
                pos=self.xyz[sel]+s*h*.5*ea
                kind=np.zeros(len(sel),np.int8)
                ext=~active
                if ext.any():
                    dist=np.column_stack([tree.query(pos[ext])[0] for tree in [wall,*caps]])
                    kind[ext]=dist.argmin(1)+1
                    # Inlet is an axial plane at the top of the domain.
                    kind[ext & (kind==2) & ((a!=2)|(s!=1))]=1
                start=sum(map(len,self.left))
                indexes=np.arange(start,start+len(sel))
                self.face[sel,a,(1+s)//2]=indexes
                if active.any():self.face[r[active],a,0]=indexes[active]
                self.left.append(sel); self.right.append(r); self.axis.append(np.full(len(sel),a,np.int8))
                self.sign.append(np.full(len(sel),s,np.int8));kinds.append(kind)
        self.l=np.concatenate(self.left);self.r=np.concatenate(self.right)
        self.axis=np.concatenate(self.axis);self.sign=np.concatenate(self.sign);self.kind=np.concatenate(kinds)
        a=self.kind==0
        self.active=a
        self.ln,self.rn=self.l[a],self.r[a]
        self.out=self.kind>=3; self.inlet=self.kind==2;self.wall=self.kind==1
        self.profile=ContinuousInletProfile(DATA/"inlet/cont_param/transportProperties")
        in_xyz=self.xyz[self.l[self.inlet]]
        self.inlet_shape=self.profile.factor*self.profile.shape(in_xyz[:,0],in_xyz[:,1])
        self.inlet_shape*=self.profile.area/(self.inlet_shape.sum()*h*h)
        # Preserve integrated prescribed flux across the stair-step inlet.
        rows=np.r_[self.ln,self.rn]; cols=np.r_[self.rn,self.ln]
        diag=np.bincount(rows,minlength=n)+2*np.bincount(self.l[self.out],minlength=n)
        A=sparse.diags(diag,format="csr")-sparse.csr_matrix((np.ones(len(rows)),(rows,cols)),shape=(n,n))
        self.pressure=Projection(A,self.ijk)
        self.facesigns=np.where(self.r>=0,1,self.sign)
        print("Geometry",self.shape,"cells",n,"patch counts",np.bincount(self.kind),flush=True)

    def amplitude(self,t):
        return np.interp(t,self.profile.temporal_np[:,0],self.profile.temporal_np[:,1])

    def inlet_bc(self,t):
        return self.inlet_shape*self.amplitude(t)

    def net(self,q):
        return np.bincount(self.l,weights=q,minlength=len(self.xyz))-np.bincount(self.rn,weights=q[self.active],minlength=len(self.xyz))

    def project(self,q,t,dt,guess):
        q[self.wall]=0
        q[self.inlet]=self.inlet_bc(t)
        h=self.h
        p=self.pressure.solve(-self.net(q)*h/dt,guess)
        q[self.active]+=(dt/h)*(p[self.ln]-p[self.rn])
        q[self.out]+=(2*dt/h)*p[self.l[self.out]]
        return q,p

    def q_from_centers(self,u):
        q=u[self.l,self.axis].copy()
        a=self.active
        q[a]=.5*(q[a]+u[self.rn,self.axis[a]])
        return q*self.sign

    def centers(self,q):
        signed=q*self.sign
        return signed[self.face].mean(2)

    def accel(self,q,t,direction=1):
        h=self.h
        u=self.centers(q)
        acceleration=np.zeros_like(u)
        for a in range(3):
            pair=[]
            for k in (0,1):
                j=self.adj[:,a,k]
                v=u[j].copy()
                kind=self.kind[self.face[:,a,k]]
                v[kind==1]=-u[kind==1]
                v[kind>=3]=u[kind>=3]
                if np.any(kind==2):
                    inlet=kind==2
                    v[inlet]=-u[inlet]
                    v[inlet,2]+=2*self.inlet_bc(t)
                pair.append(v)
            vm,vp=pair
            second=vp+vm-2*u
            if self.conservative:
                qp=(q*self.sign)[self.face[:,a,1],None]
                qm=(q*self.sign)[self.face[:,a,0],None]
                fluxp=.5*qp*(u+vp)-direction*self.nu_num*abs(qp)*(vp-u)
                fluxm=.5*qm*(u+vm)-direction*self.nu_num*abs(qm)*(u-vm)
                acceleration-=(fluxp-fluxm)/h
                acceleration+=direction*NU/h**2*second
            else:
                acceleration-=u[:,a,None]*(vp-vm)/(2*h)
                acceleration+=direction*(NU/h**2+self.nu_num*np.abs(u[:,a,None])/h)*second
        out=self.q_from_centers(acceleration)
        out[self.inlet|self.wall]=0
        return out

    def forward(self,u,t0,t1,steps,start_p):
        dt=(t1-t0)/steps
        base_flux=self.q_from_centers(u)
        q,p=self.project(base_flux.copy(),t0,dt,np.zeros(len(u)))
        init=self.centers(q)
        prev=None
        selected=np.unique(np.rint(np.linspace(1,steps,30)).astype(int))
        snapshots=[]; times=[]
        for j in range(steps):
            t=t0+j*dt
            accel=self.accel(q,t,np.sign(dt))
            proposal=q+dt*(accel if prev is None else 1.5*accel-.5*prev)
            if dt<0:
                proposal[self.out]=base_flux[self.out]*self.amplitude(t+dt)/self.amplitude(t0)
            q,p=self.project(proposal,t+dt,dt,p)
            prev=accel
            if j+1 in selected:
                snapshots.append(np.column_stack((self.centers(q),p)).astype("f4"))
                times.append(t+dt)
            if (j+1)%50==0: print(j+1,steps,float(np.abs(q).max()),flush=True)
            if not np.isfinite(q).all() or np.abs(q).max()>10:raise RuntimeError(f"Unstable integration at {j}")
        return np.array([t0,*times]),np.concatenate((np.column_stack((init,start_p))[None],snapshots)).astype("f4")

def make(args):
    start=time.perf_counter()
    frames=(410,420) if args.frames=="two" else (410,415,420)
    directory=PRIOR/"dense"
    out=args.output;out.mkdir(parents=True,exist_ok=False)
    mesh=Mesh(args.spacing,args.upwind)
    mesh.conservative=args.conservative
    base={}; payload=fit(directory,frames,base)
    fields=restore(payload).pos(mesh.xyz)[0]
    seg_payload={}
    for s,(lo,hi) in enumerate(zip(frames,frames[1:])):
        n=int(np.ceil((hi-lo)/100/(args.spacing*.34/2.0)))
        while any(np.isclose(np.arange(1,n)*((hi-lo)/n)+lo,
                             np.rint(np.arange(1,n)*((hi-lo)/n)+lo),atol=8e-5,rtol=0)):
            n+=1
        if args.reverse:
            times,sol=mesh.forward(fields[:,s+1,:3],hi/100,lo/100,n,fields[:,s+1,3])
            times,sol=times[::-1].copy(),sol[::-1].copy()
        else:
            times,sol=mesh.forward(fields[:,s,:3],lo/100,hi/100,n,fields[:,s,3])
        # Endpoint correction applied at inference; retain raw signal for audits.
        seg_payload[f"t{s}"]=times
        seg_payload[f"v{s}"]=sol
        print("defect",s, np.linalg.norm(sol[-1,:,:3]-fields[:,s+1,:3])/np.linalg.norm(fields[:,s+1,:3]),flush=True)
    unit=np.zeros(len(mesh.l));unit[mesh.inlet]=mesh.inlet_shape
    phi=mesh.pressure.solve(-mesh.net(unit)*mesh.h,np.zeros(len(mesh.xyz)))
    np.savez_compressed(out/"mac.npz",origin=mesh.origin,h=mesh.h,shape=mesh.shape,ijk=mesh.ijk,phi=phi.astype("f4"),
                        frames=frames,anchors=fields,reverse=args.reverse,**seg_payload)
    info=dict(frames=frames,steps_per_interval=n,spacing=mesh.h,numerical_upwind=args.upwind,
              conservative=args.conservative,reverse=args.reverse,source_files=payload["sources"],seconds=time.perf_counter()-start)
    (out/"config.json").write_text(json.dumps(info,indent=2),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames",choices=["two","three"],required=True)
    p.add_argument("--spacing",type=float,default=.0012)
    p.add_argument("--conservative",action="store_true",help="Use divergence form with exact zero wall advective flux")
    p.add_argument("--reverse",action="store_true",help="Backward advection with positive pseudo-time diffusion")
    p.add_argument("--upwind",type=float,default=.12)
    p.add_argument("--output",type=Path,required=True)
    with threadpool_limits(limits=2):make(p.parse_args())
