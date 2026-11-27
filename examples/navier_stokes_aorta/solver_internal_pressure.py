"""Isolate inlet inertance and slow pressure on a body-fitted numerical forecast."""
import argparse
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from .efficient_reduced import Wall
from .target_anchor import OLD
from .target_native_model import Trajectory
from .target_pressure import load_pressure
from .three_frame_prepare import REPO


TARGET=REPO/"artifacts/target10"


def decomposition(trajectory,approx,dt):
    times=trajectory.times
    q=approx.wave(times)[0]
    prev=approx.wave(times-dt)[0]
    rate=(q-prev)/dt
    rate[0]=approx.wave(times[:1])[1][0]
    numerator=0.;denominator=0.
    knots,qtable=approx.table.T
    slopes=np.diff(qtable)/np.diff(knots)
    jumps=knots[1:-1][~np.isclose(slopes[:-1],slopes[1:],rtol=1e-8,atol=1e-10)]
    for knot in jumps[(jumps>times[0]+.008)&(jumps<times[-1]-.008)]:
        ids=np.flatnonzero((abs(times-knot)<.0069)&(times>times[0]+.003))
        if len(ids)<5: continue
        t=(times[ids]-knot)/.006
        local=np.column_stack((np.ones_like(t),t,np.maximum(t,0)))
        r=rate[ids]-local@np.linalg.lstsq(local,rate[ids],rcond=None)[0]
        numerator+=r@np.asarray(trajectory.field[ids,:,3],"f8")
        denominator+=r@r
    if denominator<1e-12: raise ValueError("No resolved numerical pressure jumps")
    return numerator/denominator,rate


class Reconstruction:
    def __init__(self,run,pot,frames=None,trajectory_class=Trajectory):
        self.trajectory=trajectory_class(run)
        self.fine=load_pressure(pot) if isinstance(pot,(str,Path)) else pot
        self.approx=self.fine.approx
        cfg=json.loads((Path(run)/"config.json").read_text())
        if cfg["first"] not in (410,415) or cfg["end"] not in (415,420): raise ValueError("Unknown anchor")
        self.times=self.trajectory.times
        self.phi,self.rates=decomposition(self.trajectory,self.approx,(self.times[-1]-self.times[0])/cfg["steps"])
        self.frames=np.rint(100*self.times[[0,-1]]).astype(int) if frames is None else np.array(frames,int)
        self.interval=self.frames/100.
        if (self.interval[0]<self.times[0]-1e-8 or self.interval[1]>self.times[-1]+1e-8
                or self.interval[1]<=self.interval[0]):
            raise ValueError("Invalid sub-interval for a physical forecast")
        if not set(self.frames)<=set(np.rint(self.fine.approx.frames*100).astype(int)):
            raise ValueError("Pressure checkpoint and trajectory anchors differ")
        # One inlet radius divided by the prescribed peak bulk speed. The
        # endpoint defect obeys c''=c/tau², with both measured defects enforced.
        table=self.approx.table
        flow=(table[:,0]>=4.10)&(table[:,0]<=4.20)
        self.tau=np.sqrt(.000124809864588571/np.pi)/np.max(abs(table[flow,1]))

    def prepared(self,x,d):
        idx,w,_=self.trajectory.weights(x,d)
        phi=np.einsum("ij,ij->i",w,self.phi[idx])
        raw=np.stack([np.einsum("ij,ij->i",w,f[idx,3]) for f in self.trajectory.field],axis=1)
        ta=self.interval
        slots=np.searchsorted(self.approx.frames,ta)
        anchors=self.fine.anchors(x)[:,slots]
        endpoint=np.column_stack([self.raw_at(raw,phi,t) for t in ta])
        return raw,phi,anchors-endpoint,self.fine.cap_factor(x)

    def raw_at(self,raw,phi,t):
        t=np.broadcast_to(t,len(raw))
        lo=np.searchsorted(self.times,t).clip(1,len(self.times)-1)-1
        b=(t-self.times[lo])/(self.times[lo+1]-self.times[lo])
        pos=np.arange(len(t))
        p=(1-b)*raw[pos,lo]+b*raw[pos,lo+1]
        p+=phi*(self.approx.wave(t)[1]-((1-b)*self.rates[lo]+b*self.rates[lo+1]))
        return p

    def target(self,prepared,t):
        raw,phi,bias,cap=prepared
        ta=self.interval
        t=np.clip(np.broadcast_to(t,len(raw)),*ta)
        p=self.raw_at(raw,phi,t)
        denom=np.sinh((ta[1]-ta[0])/self.tau)
        p+=(np.sinh((ta[1]-t)/self.tau)*bias[:,0]+np.sinh((t-ta[0])/self.tau)*bias[:,1])/denom
        return cap*p

    def components(self,x,d,t):
        traj=self.trajectory
        idx,w,_=traj.weights(x,d)
        def interp(values): return np.einsum("ij,ij->i",w,values[idx])
        phi=interp(self.phi)
        geometry_phi=self.approx.spatial(x)
        raw=np.stack([interp(f[:,3]) for f in traj.field],axis=1)
        # The start-time pressure is a prescribed initial field. Extrapolate the
        # smooth computed component across the first pressure-projection impulse.
        conv=raw-phi[:,None]*self.rates
        conv[:,0]=2*conv[:,2]-conv[:,4]
        target=np.broadcast_to(t,len(x))
        dq=self.approx.wave(target)[1]
        lo=np.searchsorted(self.times,target).clip(1,len(self.times)-1)-1
        b=(target-self.times[lo])/(self.times[lo+1]-self.times[lo])
        row=np.arange(len(x))
        def at(f): return (1-b)*f[row,lo]+b*f[row,lo+1]
        ta=self.times[[0,-1]]
        phase=(target-ta[0])/(ta[1]-ta[0])
        lag=self.approx.lagged_phase(ta,.5)
        s=(self.approx.lagged_phase(target,.5)-lag[0])/(lag[1]-lag[0])
        a=self.fine.anchors(x)
        slots=np.searchsorted(self.approx.frames,ta)
        anchors=a[:,slots]
        cap=self.fine.cap_factor(x)
        differential=at(conv)-(1-s)*conv[:,0]-s*conv[:,-1]
        baseline=self.fine.predict(x,target)
        phase_bias=anchors-geometry_phi[:,None]*self.approx.wave(ta)[1]-conv[:,[0,-1]]
        lifted=geometry_phi*dq+at(conv)+(1-phase)*phase_bias[:,0]+phase*phase_bias[:,1]
        rawcorr=at(raw)+phi*(dq-((1-b)*self.rates[lo]+b*self.rates[lo+1]))
        return dict(harmonic=baseline,raw=at(raw),knot_corrected=rawcorr,kernel_anchored=self.target(self.prepared(x,d),t),
                    physical_inertance=geometry_phi*dq+at(conv),
                    harmonic_plus_convective=baseline+cap*differential,time_bias_lifted=cap*lifted)


def main(run,output):
    model=Reconstruction(run,TARGET/"pressure/pressure_two.npz")
    if list(model.frames)!=[410,420]:raise ValueError("Development must exclude the 415 anchor")
    with np.load(OLD/"data/geometry.npz") as z:
        f=z["wall_faces"];wall=Wall(z["wall_vertices"],np.column_stack((np.full(len(f),3),f)).ravel())
    result={}
    for kind in ("projected","native"):
        with np.load(OLD/f"data/midpoint/dev_{kind}_415.npz") as z:
            xyz=z["xyz"];truth=z["p"].ravel()
        predictions=model.components(xyz,wall.depths(xyz),4.15)
        result[kind]={k:float(np.linalg.norm(pred-truth)/np.linalg.norm(truth)) for k,pred in predictions.items()}
    print(json.dumps(result,indent=2),flush=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(run=str(run),frames=[410,420],held=415,relative_l2=result),indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=TARGET/"native/massdt_coarse")
    parser.add_argument("--output",type=Path,default=TARGET/"solver/convective_pressure/massdt_415.json")
    args=parser.parse_args()
    with threadpool_limits(limits=2): main(args.run,args.output)
