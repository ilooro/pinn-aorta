"""Device-resident implementation of the positive-time adjoint finite-volume updates."""
import torch


class CudaVolume:
    def __init__(self, system):
        self.n=system.n
        self.solver=system.lu
        dev=system.lu.device
        self.device=dev
        for name in ("diff","dsum","idiff","in_sf","shape","kp","kout","w","sf","out_sf"):
            setattr(self,name,torch.as_tensor(getattr(system,name),device=dev,dtype=torch.float64))
        for name in ("i","j","oi","ins","sort"):
            setattr(self,name,torch.as_tensor(getattr(system,name),device=dev,dtype=torch.long))
        self.reg=system.reg
        self.mass=torch.as_tensor(system.volume/system.dt,device=dev)
        self.divops=[self.solver.sparse_tensor(a) for a in system.divops]
        self.correct=[self.solver.sparse_tensor(a) for a in system.correct]
        self.off=torch.sparse_csr_tensor(torch.as_tensor(system.ptr,device=dev),
                  torch.as_tensor(system.indices,device=dev),torch.zeros(len(system.indices),device=dev,dtype=torch.float64),
                  size=(self.n,self.n),device=dev)
        self.in_sum=torch.zeros(self.n,device=dev,dtype=torch.float64).index_add_(0,self.ins,self.in_sf)
        self.in_advection=torch.zeros_like(self.in_sum).index_add_(0,self.ins,self.in_sf*self.shape)

    def pressure(self,free,amplitude):
        div=self.in_sum*amplitude
        for k,op in enumerate(self.divops):
            div+=(op@free[:,k:k+1].contiguous())[:,0]
        p=self.solver.solve_tensor(-div)
        u=free+torch.cat([op@p[:,None] for op in self.correct],dim=1)
        phi=((u[self.i]+self.w[:,None]*(u[self.j]-u[self.i]))*self.sf).sum(1)
        phi+=self.reg*self.kp*(p[self.i]-p[self.j])
        qout=(u[self.oi]*self.out_sf).sum(1)+self.reg*self.kout*p[self.oi]
        return u,p,phi,qout

    def step(self,u,phi,qout,amplitude,central):
        pos=phi.clamp_min(0)
        neg=(-phi).clamp_min(0)
        self.off.values().copy_(torch.cat((self.diff+neg,self.diff+pos))[self.sort])
        diag=self.mass+self.dsum
        diag.index_add_(0,self.i,pos)
        diag.index_add_(0,self.j,neg)
        diag.index_add_(0,self.oi,qout.clamp_min(0))
        rhs=self.mass[:,None]*u
        rhs[:,2]+=self.idiff*amplitude-self.in_advection*amplitude**2
        if central:
            extra=(u[self.j]-u[self.i])*(central*(self.w*pos+(1-self.w)*neg))[:,None]
            rhs.index_add_(0,self.i,extra,alpha=-1)
            rhs.index_add_(0,self.j,extra)
        pred=u
        for _ in range(7):
            pred=(rhs+self.off@pred)/diag[:,None]
        return self.pressure(pred,amplitude)
