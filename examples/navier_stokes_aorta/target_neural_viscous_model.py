"""Load the body-fitted momentum trajectory, viscous wall PINN, and pressure head."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from .target_anchor import Anchors
from .target_neural_viscous import Interval,DirectionalCorrection,pressure_model,pressure_features,pressure_values
from .three_frame_prepare import REPO


class NativeViscousFlow(torch.nn.Module):
    def __init__(self,checkpoint):
        super().__init__()
        self.cfg=json.loads(Path(checkpoint).with_name("config.json").read_text())
        self.anchor=Anchors(self.cfg["frames"]);self.ts=np.array(self.cfg["frames"])/100
        self.parts=[Interval(v,self.anchor) for v in self.cfg["segments"]]
        self.corrections=[DirectionalCorrection(REPO/v["archive"],checkpoint) for v in self.cfg["segments"]]
        self.pressure=pressure_model(REPO/self.cfg["pressure"])
        self.cache=OrderedDict()

    def spatial(self,x):
        key=hashlib.blake2b(np.ascontiguousarray(x),digest_size=16).digest()
        if key not in self.cache:
            d=self.anchor.wall.depths(x)
            info=[(seg.prepare(x,d),corr.slope.spatial(x,d)) for seg,corr in zip(self.parts,self.corrections)]
            press=pressure_features(self.pressure,x,d)
            self.cache[key]=(d,info,press)
            if len(self.cache)>40:self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        return self.cache[key]

    @torch.inference_mode()
    def forward(self,xyzt):
        q=xyzt.detach().cpu().numpy();x=q[:,:3];t=q[:,3].astype("f8")
        t=np.where(abs(t-np.round(t,2))<3e-7,np.round(t,2),t)
        d,info,press=self.spatial(x)
        chunks=np.clip(np.searchsorted(self.ts,t,side="right")-1,0,len(self.parts)-1)
        u=np.empty((len(x),3),"f4")
        for j,(seg,closure) in enumerate(zip(self.parts,self.corrections)):
            idx=np.flatnonzero(chunks==j)
            if not len(idx):continue
            props,dirn=info[j]
            row=(tuple(g[idx] for g in props[0]),*[g[idx] for g in props[1:]])
            base=seg.base(row,t[idx])
            s=np.clip((t[idx]-seg.lo)/(seg.hi-seg.lo),0.,1.)
            amp=closure.net(*(torch.tensor(v,dtype=torch.float32) for v in (x[idx],d[idx],s))).numpy()
            u[idx]=base+dirn[idx]*amp*(4*s*(1-s))[:,None]
        pressure=pressure_values(self.pressure,press,t)
        return torch.as_tensor(np.column_stack((u,pressure)),dtype=xyzt.dtype,device=xyzt.device)


def load_model(checkpoint,device="cpu"):
    return NativeViscousFlow(checkpoint).eval()
