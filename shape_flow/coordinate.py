"""Query a coordinate PINN at physical positions and arbitrary times."""


import numpy as np
import torch
from torch import nn
from torch.nn.functional import linear

from .geometry import Inertance, linear as waveform, spline_distance

T0, T1 = 4.10, 4.20
CENTER = (-.010, .001, -.071, 4.15)
SCALE = (.016, .013, .037, .05)


class Field(nn.Module):
    def __init__(self, width, depth, bands=0, wall_feature=False, fourier_scale=2.0,
                 wall_gate=0., flow=False, inertance=False, temporal_basis=False,
                 transport_speeds=(), pressure_flow=False, split_pressure=False):
        super().__init__()
        self.wall_feature = wall_feature
        self.bands = bands
        self.wall_gate = wall_gate
        self.flow = flow
        self.inertance = inertance
        self.temporal_basis = temporal_basis
        self.pressure_flow = pressure_flow
        self.register_buffer("center", torch.tensor(CENTER))
        self.register_buffer("scale", torch.tensor(SCALE))
        gen = torch.Generator().manual_seed(319)
        freq = torch.randn((3, bands), generator=gen, dtype=torch.float32)
        self.register_buffer("freq", freq*fourier_scale)
        if transport_speeds:
            if not bands:
                raise ValueError("Transport requires Fourier bands")
            n_speed = len(transport_speeds)
            speed = torch.tensor(transport_speeds).repeat((bands+n_speed-1)//n_speed)[:bands]
            self.register_buffer("omega", -speed*self.freq[2]/self.scale[2])
        else:
            self.omega = None
        n = (3 if temporal_basis else 4+int(flow)) + 2*bands + int(wall_feature)
        self.hidden = nn.ModuleList([nn.Linear(n, width)] +
                                    [nn.Linear(width, width) for _ in range(depth-1)])
        self.output = nn.Linear(width, (15 if temporal_basis else 3) if split_pressure else
                                (19 if temporal_basis else 4))
        self.pressure_output = nn.Linear(width, 4 if temporal_basis else 1) if split_pressure else None
        with torch.no_grad():
            self.output.weight.mul_(.25)
            self.output.bias.zero_()
            if self.pressure_output is not None:
                self.pressure_output.weight.mul_(.25)
                self.pressure_output.bias.zero_()

    def features(self, xt, geometry, derivatives, distance, flow, flow_t):
        x = (xt-self.center)/self.scale
        features = [x[:, :3] if self.temporal_basis else x]
        if derivatives:
            init = torch.diag(self.scale.reciprocal())[:, None, :].expand(-1, len(x), -1)
            jets = [torch.cat((init, torch.zeros_like(init[:1])))]
            if self.temporal_basis:
                jets[0] = jets[0][..., :3]
        if self.bands:
            angle = x[:, :3] @ self.freq
            if self.omega is not None:
                angle = angle+(xt[:, 3:]-self.center[3])*self.omega
            s, c = angle.sin(), angle.cos()
            features.extend((s, c))
            if derivatives:
                slope = self.freq / self.scale[:3, None]
                curvature = -slope.square().sum(0)
                for f, f1 in ((s, c), (c, -s)):
                    g = f1[None] * slope[:, None]
                    gt = f1*self.omega if self.omega is not None else torch.zeros_like(f)
                    jets.append(torch.cat((g, gt[None], (f*curvature)[None])))
        if self.wall_feature:
            feature, grad, lap = wall_factor(distance, .001, derivatives)
            features.append(feature[:, None])
            if derivatives:
                jets.append(torch.cat((grad.T, lap[None]))[:, :, None])
        if self.flow and not self.temporal_basis:
            features.append(flow[:, None])
            if derivatives:
                zero = torch.zeros_like(flow_t)
                jets.append(torch.stack((zero, zero, zero, flow_t, zero))[:, :, None])
        return torch.cat(features, 1), torch.cat(jets, 2) if derivatives else None

    def forward(self, xt, geometry=None, derivatives=False):
        x, t = xt[:, :3], xt[:, 3]
        distance = None
        if self.wall_feature or self.wall_gate:
            distance = geometry.distance(x, t, derivatives)
            if derivatives:
                d, grad, lap = distance
                distance = d, torch.cat((grad, geometry.distance_time(x, t)[:, None]), 1), lap
        uses_flow = self.flow or self.pressure_flow
        flow = -geometry.inflow(t)/.7 if uses_flow else None
        slope = geometry.inflow_slope(t) if (self.inertance or (uses_flow and derivatives)) else None
        flow_t = -slope/.7 if uses_flow and derivatives else None
        value, jet = self.features(xt, geometry, derivatives, distance, flow, flow_t)
        for layer in self.hidden:
            value = layer(value).tanh()
            if derivatives:
                s = linear(jet, layer.weight)
                first = 1-value.square()
                lap = first*(s[4] - 2*value*s[:3].square().sum(0))
                jet = torch.cat((first*s[:4], lap[None]))
        y = self.output(value)
        if self.pressure_output is not None:
            y = torch.cat((y, self.pressure_output(value)), 1)
        jac = lap = None
        if derivatives:
            weight = (torch.cat((self.output.weight, self.pressure_output.weight), 0)
                      if self.pressure_output is not None else self.output.weight)
            jet = linear(jet, weight)
            jac, lap = jet[:4].permute(1, 2, 0), jet[4]
        if self.temporal_basis:
            y, jac, lap = temporal_field(t, y, jac, lap, derivatives)
        if self.wall_gate or self.flow:
            f = flow if self.flow else torch.ones_like(t)
            if self.wall_gate:
                w, dw, lw = wall_factor(distance, self.wall_gate, derivatives)
            else:
                w, dw, lw = torch.ones_like(t), torch.zeros_like(xt), torch.zeros_like(t)
            multiplier = w*f
            if derivatives:
                df = (torch.cat((torch.zeros_like(x), flow_t[:, None]), 1)
                      if self.flow else torch.zeros_like(xt))
                dm = dw*f[:, None]+w[:, None]*df
                dy = jac[:, :3]*multiplier[:, None, None]+y[:, :3, None]*dm[:, None]
                ly = (lap[:, :3]*multiplier[:, None]+y[:, :3]*(lw*f)[:, None]
                      + 2*(jac[:, :3, :3]*dm[:, None, :3]).sum(2))
                jac = torch.cat((dy, jac[:, 3:]), 1)
                lap = torch.cat((ly, lap[:, 3:]), 1)
            y = torch.cat((y[:, :3]*multiplier[:, None], y[:, 3:]), 1)
        if self.pressure_flow:
            pressure_scale = .25+flow.square()
            if derivatives:
                gq = jac[:, 3]*pressure_scale[:, None]
                gt = 2*y[:, 3]*flow*flow_t
                gq = torch.cat((gq[:, :3], gq[:, 3:]+gt[:, None]), 1)
                jac = torch.cat((jac[:, :3], gq[:, None]), 1)
                lap = torch.cat((lap[:, :3], lap[:, 3:]*pressure_scale[:, None]), 1)
            y = torch.cat((y[:, :3], y[:, 3:]*pressure_scale[:, None]), 1)
        if self.inertance:
            response = geometry.inertance.value(x, derivatives)
            if derivatives:
                response, gx, lx = response
                gq = torch.cat((gx*slope[:, None], torch.zeros_like(t[:, None])), 1)
                jac = torch.cat((jac[:, :3], jac[:, 3:]+gq[:, None]), 1)
                lap = torch.cat((lap[:, :3], lap[:, 3:]+(slope*lx)[:, None]), 1)
            y = torch.cat((y[:, :3], y[:, 3:]+(slope*response)[:, None]), 1)
        return (y, jac, lap) if derivatives else y


def wall_factor(distance, length, derivatives):
    if not derivatives:
        return (distance/length).tanh(), None, None
    d, g, lap = distance
    w = (d/length).tanh()
    first = (1-w.square())/length
    second = -2*w*first/length
    return w, g*first[:, None], lap*first + second*g[:, :3].square().sum(1)


def clocks(t):
    """C¹ Hermite anchor blend and two interval corrections, plus cubic pressure."""
    p = (t-4.15)*20
    right = p >= 0
    s = torch.where(right, p, p+1)
    s2, s3 = s*s, s*s*s
    h00, h01, h10, h11 = 2*s3-3*s2+1, -2*s3+3*s2, s3-2*s2+s, s3-s2
    dh00, dh01, dh10, dh11 = 6*s2-6*s, -6*s2+6*s, 3*s2-4*s+1, 3*s2-2*s
    zero = torch.zeros_like(s)
    b, db = 16*s2*(1-s).square(), 32*s*(1-s)*(1-2*s)

    def blend(a0, a1, m0, m1, bubble):
        left = torch.stack((a0-m0-.5*m1, a1+m0, .5*m1, bubble, zero), dim=1)
        right_span = torch.stack((-.5*m0, a0-m1, a1+.5*m0+m1, zero, bubble), dim=1)
        return torch.where(right[:, None], right_span, left)

    u = blend(h00, h01, h10, h11, b)
    du = 20*blend(dh00, dh01, dh10, dh11, db)
    r = (p+1)*.5
    a = 1-r
    q = torch.stack((a**3, 3*r*a**2, 3*r*r*a, r**3), 1)
    dq = 10*torch.stack((-3*a**2, 3*a*(1-3*r), 3*r*(2-3*r), 3*r**2), 1)
    return u, du, q, dq


def temporal_field(t, coeff, jac, lap, derivatives):
    u, du, q, dq = clocks(t)

    def fold(c, u_clock, q_clock):
        vec = c[:, :15].unflatten(1, (5, 3))
        return torch.cat(((vec*u_clock[:, :, None]).sum(1),
                          (c[:, 15:]*q_clock).sum(1, keepdim=True)), 1)

    value = fold(coeff, u, q)
    if derivatives:
        cols = [fold(col, u, q) for col in jac.unbind(2)]
        cols[3] = cols[3]+fold(coeff, du, dq)
        jac = torch.stack(cols, 2)
        lap = fold(lap, u, q)
    return value, jac, lap


def xt_at(x, t):
    return torch.cat((x, torch.as_tensor(t, dtype=x.dtype, device=x.device).broadcast_to(x.shape[:-1])[..., None]), -1)


def residual(field, xt, geometry, viscosity, stabilization=None):
    y, jac, lap = field(xt, geometry, derivatives=True)
    velocity_jac = jac[:, :3, :3]
    if stabilization is not None:
        viscosity = viscosity + stabilization[:, None]*y[:, :3].norm(dim=1, keepdim=True)
    momentum = jac[:, :3, 3] + (velocity_jac*y[:, None, :3]).sum(2) + jac[:, 3, :3] - viscosity*lap[:, :3]
    div = velocity_jac.diagonal(dim1=1, dim2=2).sum(1)
    return momentum, div


class SavedGeometry:
    def __init__(self, payload, device):
        if "coeff" in payload:
            self.origin = payload["origin"].to(device)
            self.spacing = payload["spacing"]
            self.coeff = payload["coeff"].to(device)
        if "wave" in payload:
            self.wave = payload["wave"].to(device)
        if "inertance" in payload:
            self.inertance = Inertance(payload["inertance"], device)

    def distance(self, x, t, derivatives=False):
        return spline_distance(x, self.origin, self.spacing, self.coeff, derivatives)

    def distance_time(self, x, t):
        return torch.zeros_like(t)

    def inflow(self, t):
        return waveform(self.wave, t)

    def inflow_slope(self, t):
        return waveform(self.wave, t, slope=True)


class Reconstruction:
    def __init__(self, checkpoint, device="cpu"):
        cp = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model = Field(**cp["architecture"]).to(device).eval()
        self.model.load_state_dict(cp["field"])
        self.geo = SavedGeometry(cp["geometry"], device) if cp["geometry"] else None
        self.device = device

    @torch.inference_mode()
    def query(self, points_m, time_s):
        points = np.asarray(points_m, dtype=np.float32)
        t = np.asarray(time_s, dtype=np.float64)
        time_roundoff = 2.5e-7 if np.asarray(time_s).dtype == np.float32 else 1.e-12
        if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
            raise ValueError("Expected a finite, nonempty N x 3 matrix in metres")
        if t.shape not in ((), (len(points),)) or not np.isfinite(t).all() or (
            (t < T0-time_roundoff) | (t > T1+time_roundoff)
        ).any():
            raise ValueError("Expected a time or N times in [4.10, 4.20] seconds")
        x = torch.as_tensor(points, device=self.device)
        tx = xt_at(x, torch.as_tensor(t.clip(T0, T1), device=self.device))
        return torch.cat([self.model(p, self.geo).cpu() for p in tx.split(8192)]).numpy()
