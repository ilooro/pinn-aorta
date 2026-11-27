"""Apply the supplied inlet Dirichlet trace in a narrow physical collar."""
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from .inlet_profile import ContinuousInletProfile
from .target_anchor import OLD
from .target_pressure import INLET
from .three_frame_prepare import REPO


class InletFlow(torch.nn.Module):
    def __init__(self,base,width):
        super().__init__()
        self.base=base
        self.width=width
        self.profile=ContinuousInletProfile(INLET)
        with np.load(OLD/"data/geometry.npz") as g:
            xyz=g["inlet_xyz"].astype(float)
        self.center=xyz.mean(0)
        self.normal=np.linalg.svd(xyz-self.center,full_matrices=False)[2][-1]
        self.radius=np.linalg.norm(xyz-self.center,axis=1).max()

    @torch.inference_mode()
    def forward(self,xyzt):
        y=self.base(xyzt)
        v=xyzt.detach().cpu().numpy()
        pos=v[:,:3].astype(float);delta=pos-self.center
        z=delta@self.normal
        take=(abs(z)<self.width)&(np.linalg.norm(delta,axis=1)<1.02*self.radius)
        ids=np.flatnonzero(take)
        if not len(ids): return y
        foot=pos[ids]-z[ids,None]*self.normal
        keep=self.profile.shape(*foot[:,:2].T)>0
        ids=ids[keep];foot=foot[keep]
        if not len(ids): return y
        inlet=np.column_stack((foot,v[ids,3])).astype("f4")
        at=self.base(torch.as_tensor(inlet,device=xyzt.device))[:,:3]
        true=self.profile.velocity_np(foot[:,0],foot[:,1],v[ids,3])
        w=np.clip(1-abs(z[ids])/self.width,0,1)
        w=w*w*(3-2*w)
        y=y.clone()
        ind=torch.as_tensor(ids,device=y.device)
        obs=torch.as_tensor(true,dtype=y.dtype,device=y.device)
        factor=torch.as_tensor(w[:,None],dtype=y.dtype,device=y.device)
        y[ind,:3]+=factor*(obs-at)
        return y


def load_model(path,device="cpu"):
    spec=json.loads(Path(path).read_text(encoding="utf-8-sig"))
    module,fn=spec["loader"].split(":")
    base=getattr(importlib.import_module(module),fn)(REPO/spec["checkpoint"],device)
    return InletFlow(base,spec.get("inlet_width_m",.00015)).eval()
