"""Coordinate velocity and pressure with prescribed geometry. SI units throughout."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch import nn
from torch.nn.functional import linear

from . import coordinate as base
from .geometry import StaticLumen, Inertance
from .common import INERTANCE
from .coordinate import T0, T1, xt_at


class StaticPhysics:
    """Adapter for externally supplied geometry and boundary conditions in this experiment."""

    def prepare_wave(self, eps=.0005):
        self.eps = eps
        self.knots = self.wave[:, 0].contiguous()
        v = self.wave[:, 1]
        self.slope = v.diff()/self.knots.diff()
        self.integral = torch.cat((v.new_zeros(1),
                                   ((v[1:]+v[:-1])*.5*self.knots.diff()).cumsum(0)))
        self.origin_volume = self.volume(v.new_tensor([4.15]))

    def volume(self, t):
        k = (torch.searchsorted(self.knots, t.contiguous())-1).clamp(0, len(self.slope)-1)
        dt = t-self.knots[k]
        return self.integral[k]+dt*(self.wave[k, 1]+.5*dt*self.slope[k])

    def travel(self, t):
        return -(self.volume(t)-self.origin_volume)/.7

    def pressure_source(self, x, t, derivatives):
        # Mean inflow acceleration on [t-eps, t]. Each wave segment exceeds eps.
        k = (torch.searchsorted(self.knots, t.contiguous())-1).clamp(1, len(self.slope)-1)
        f = (t-self.knots[k])/self.eps
        d = self.slope[k]-self.slope[k-1]
        a = self.slope[k-1]+f.clamp(0, 1)*d
        response = self.inertance.value(x, derivatives)
        if not derivatives:
            return a*response
        I, gx, lap = response
        da = d/self.eps*((f>0)&(f<1))
        return a*I, torch.cat((a[:, None]*gx, (da*I)[:, None]), 1), a*lap

    def extension(self, x, t, derivatives):
        # None is exactly zero. For a prescribed field supply V or (V, dV/dxt, Lap V).
        return None

    def section_target(self, t, section):
        return self.inflow(t)


class Domain(StaticPhysics, StaticLumen):
    def __init__(self, device, use_source=True):
        super().__init__(device)
        self.prepare_wave()
        if use_source:
            self.inertance = Inertance(torch.load(INERTANCE, weights_only=True, map_location="cpu"), device)

    def paired_quadrature(self, t, ids, n):
        # Two independent estimates of a full liquid-voxel average.
        start = self.offsets[ids]
        size = self.offsets[ids+1]-start
        r = torch.rand((len(t),2,n),device=self.device)
        u = (r+torch.arange(n,device=self.device))/n
        index = (u.flatten(1)*size[:,None]).long().minimum(size[:,None]-1)
        return self.quad[start[:,None]+index]

    def export(self):
        d = dict(origin=self.origin.cpu(), spacing=self.spacing, coeff=self.distance_coeff.cpu(),
                 wave=self.wave.cpu())
        if hasattr(self, "inertance"):
            d["inertance"] = {k:v.cpu() for k,v in self.inertance.payload.items()}
        return d


class Saved(StaticPhysics, base.SavedGeometry):
    def __init__(self, payload, device):
        super().__init__(payload, device)
        self.prepare_wave()


class Field(base.Field):
    """The shape velocity MLP plus a smooth space-time pressure branch.

    Local correction and long-range pressure are trained simultaneously. All
    pressure is evaluated in the prescribed outlet gauge, without labels.
    """
    def __init__(self, pressure_width=48, local_q=.12, use_source=True,
                 travel=True, **cfg):
        if set(cfg) - {"width","depth","wall_gate","bands","fourier_scale","transport_speeds"}:
            raise ValueError("Only velocity trunk options are accepted in **cfg")
        super().__init__(**cfg, split_pressure=True, flow=True, wall_feature=True)
        self.travel = travel
        self.use_source = use_source
        self.local_q = local_q
        self.smooth = nn.ModuleList([nn.Linear(5, pressure_width), nn.Linear(pressure_width,pressure_width),
                                     nn.Linear(pressure_width, pressure_width), nn.Linear(pressure_width,1)])
        with torch.no_grad():
            self.smooth[-1].weight.mul_(.25)
            self.smooth[-1].bias.zero_()

    def features(self, xt, geometry, derivatives, distance, flow, flow_t):
        if not self.travel or self.omega is None:
            return super().features(xt, geometry, derivatives, distance, flow, flow_t)
        # Keep physical t as input. Only phase offsets use the travel integral.
        t = xt[:, 3]
        delta = geometry.travel(t)
        x = (xt-self.center)/self.scale
        angle = x[:, :3] @ self.freq + delta[:, None]*self.omega
        s, c = angle.sin(), angle.cos()
        d, g, lap = base.wall_factor(distance, .001, derivatives)
        inputs = torch.cat((x, s, c, d[:,None], flow[:,None]),1)
        if not derivatives:
            return inputs, None
        init = torch.diag(self.scale.reciprocal())[:,None,:].expand(-1,len(x),-1)
        jets = [torch.cat((init,torch.zeros_like(init[:1])))]
        spatial = self.freq/self.scale[:3,None]
        curv = -spatial.square().sum(0)
        for f, df in ((s,c),(c,-s)):
            jets.append(torch.cat((df[None]*spatial[:,None], (df*self.omega*flow[:,None])[None],
                                   (curv*f)[None])))
        zero = torch.zeros_like(t)
        jets.extend((torch.cat((g.T,lap[None]))[:,:,None],
                     torch.stack((zero,zero,zero,flow_t,zero))[:,:,None]))
        return inputs, torch.cat(jets,2)

    def forward(self, xt, geometry, derivatives=False, velocity_only=False):
        x,t = xt[:,:3], xt[:,3]
        result = super().forward(xt,geometry,derivatives)
        if derivatives:
            y, jac, lap = result
            ju, lu = jac[:,:3], lap[:,:3]
        else:
            y = result
        u = y[:,:3]
        ext = geometry.extension(x,t,derivatives)
        if ext is not None:
            if derivatives:
                ext, dx, dl = ext
                ju, lu = ju+dx, lu+dl
            u = u+ext
        if velocity_only and not derivatives:
            return u
        v = -geometry.inflow(t)/.7
        h = torch.cat(((xt-self.center)/self.scale,v[:,None]),1)
        if derivatives:
            dv = -geometry.inflow_slope(t)/.7
            init = torch.diag(self.scale.reciprocal())[:,None,:].expand(-1,len(x),-1)
            zero = torch.zeros_like(t)
            jets = torch.cat((torch.cat((init,torch.zeros_like(init[:1]))),
                              torch.stack((zero,zero,zero,dv,zero))[:,:,None]),2)
        for layer in self.smooth[:-1]:
            h = layer(h).tanh()
            if derivatives:
                s = linear(jets,layer.weight)
                first = 1-h.square()
                lh = first*(s[4]-2*h*s[:3].square().sum(0))
                jets = torch.cat((first*s[:4],lh[None]))
        residual = self.smooth[-1](h)[:,0] + self.local_q*y[:,3]
        scale = .25+v.square()
        q = scale*residual
        if derivatives:
            dq = linear(jets,self.smooth[-1].weight)[:,:,0]
            ds = torch.stack((zero,zero,zero,2*v*dv),1)
            jq = scale[:,None]*(dq[:4].T+self.local_q*jac[:,3])+residual[:,None]*ds
            lq = scale*(dq[4]+self.local_q*lap[:,3])
        if self.use_source:
            src = geometry.pressure_source(x,t,derivatives)
            if derivatives:
                src, jsrc, lsrc = src
                jq, lq = jq+jsrc, lq+lsrc
            q = q+src
        value = torch.cat((u,q[:,None]),1)
        if not derivatives:
            return value
        return value, torch.cat((ju,jq[:,None]),1), torch.cat((lu,lq[:,None]),1)


class Reconstruction(base.Reconstruction):
    def __init__(self, checkpoint, device="cpu", geometry=None):
        cp = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if cp.get("format") != "shape-flow-v1":
            # Allows the tuned, unmodified shape ablation to share the evaluator.
            super().__init__(checkpoint,device)
            return
        self.device = device
        self.model = Field(**cp["architecture"]).to(device).eval()
        self.model.load_state_dict(cp["field"])
        self.geo = geometry if geometry is not None else Saved(cp["geometry"], device)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("time", type=float)
    p.add_argument("points", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    res = Reconstruction(a.checkpoint,a.device).query(np.load(a.points,allow_pickle=False),a.time)
    with a.output.open("xb") as stream:
        np.save(stream,res)
