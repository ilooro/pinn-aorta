"""Cardinal temporal features from the prescribed inlet waveform. SI throughout."""
import numpy as np
import torch
from torch import nn


class TemporalBasis(nn.Module):
    def __init__(self, frames, table, velocity="flow", pressure="lagged"):
        super().__init__()
        self.velocity, self.pressure = velocity, pressure
        anchors = np.asarray(frames, dtype=float) / 100
        if tuple(frames) not in ((410, 415, 420), (410, 420)):
            raise ValueError("Expected the three permitted frames or the endpoint diagnostic.")
        table = torch.as_tensor(table).detach().cpu().double().numpy()
        times, q = table.T
        if times.min() > 4.09 or times.max() < 4.21 or not np.all(np.diff(times) > 0):
            raise ValueError("The inlet table must cover the interval and its left derivative.")
        # Low-pass the independently prescribed dynamic head over a radius transit.
        tau = np.sqrt(.000124809864588571 / np.pi) / np.max(abs(q[(times>=4.1) & (times<=4.2)]))
        if pressure == "lagged_diameter":
            tau *= 2
        grid = np.linspace(times[0], 4.21, round((4.21-times[0])/.001)+1)
        qt = np.interp(grid, times, q)
        dynamic = qt * abs(qt)
        lagged = np.empty_like(qt)
        lagged[0] = dynamic[0]
        for i, dt in enumerate(np.diff(grid), 1):
            frac = -np.expm1(-dt/tau)
            lagged[i] = lagged[i-1]*(1-frac) + dynamic[i-1]*frac + (dynamic[i]-dynamic[i-1])*(1-tau*frac/dt)
        stroke = np.r_[0., np.cumsum(np.diff(grid) * (qt[1:]**2 + qt[:-1]**2)/2)]
        stroke -= np.interp(anchors[0], grid, stroke)
        for name, value in (("anchors", anchors), ("knots", times), ("speed", q),
                            ("phase_grid", grid), ("lagged", lagged), ("stroke", stroke)):
            self.register_buffer(name, torch.tensor(value.copy(), dtype=torch.float64))
        if velocity not in ("flow", "linear", "quadratic") or pressure not in ("linear", "lagged", "lagged_diameter", "q2"):
            raise ValueError((velocity, pressure))
        if len(frames) == 3:
            self.register_buffer("uinv", torch.linalg.inv(self.u_features(self.anchors)))
            self.register_buffer("pinv", torch.linalg.inv(self.p_features(self.anchors)))

    @staticmethod
    def _interval(t, axis):
        # Represent an exact table knot on either float32 or float64 input;
        # evaluate its prescribed left derivative and retain dt for autograd.
        snapped = torch.round(t * 100) / 100
        lookup = torch.where((snapped-t).abs()<3e-7, snapped, t)
        return (torch.searchsorted(axis, lookup.contiguous())-1).clamp(0, len(axis)-2)

    def signal(self, t):
        t = t.reshape(-1).double()
        i = self._interval(t, self.knots)
        slope = (self.speed[i+1]-self.speed[i])/(self.knots[i+1]-self.knots[i])
        return self.speed[i]+slope*(t-self.knots[i]), slope

    def phase(self, t, values):
        i = self._interval(t, self.phase_grid)
        s = (t-self.phase_grid[i])/(self.phase_grid[i+1]-self.phase_grid[i])
        return torch.lerp(values[i], values[i+1], s)

    def u_features(self, t):
        q, _ = self.signal(t)
        if self.velocity == "quadratic":
            s = (t-4.15)*20
            return torch.stack((torch.ones_like(t), s, s.square()), 1)
        return torch.stack((torch.ones_like(t), q, self.phase(t,self.stroke)*20), 1)

    def p_features(self, t):
        q, dq = self.signal(t)
        phase = q*abs(q) if self.pressure == "q2" else self.phase(t,self.lagged)
        return torch.stack((torch.ones_like(t), phase, dq/10), 1)

    def segment(self, t):
        i = self._interval(t, self.anchors)
        s = (t-self.anchors[i])/(self.anchors[i+1]-self.anchors[i])
        left = nn.functional.one_hot(i,len(self.anchors))
        right = nn.functional.one_hot(i+1,len(self.anchors))
        return left, right, s

    def curvature(self, t):
        left, _, s = self.segment(t.reshape(-1).double())
        return (left[:,:-1]*(4*s*(1-s))[:,None]).to(t.dtype)

    def forward(self, t):
        dt = t.dtype
        t = t.reshape(-1).double()
        left, right, s = self.segment(t)
        linear = left*(1-s[:,None])+right*s[:,None]
        if len(self.anchors)==2:
            return linear.to(dt), linear.to(dt)
        wu = linear if self.velocity == "linear" else self.u_features(t) @ self.uinv
        wp = linear if self.pressure == "linear" else self.p_features(t) @ self.pinv
        return wu.to(dt), wp.to(dt)
