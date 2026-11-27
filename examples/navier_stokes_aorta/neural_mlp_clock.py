"""A neural temporal decoder for fixed, physics-trained spatial spline modes."""

import math

import torch
from torch import nn


class AnchoredClock(nn.Module):
    """The hidden layers predict deviations from the chord joining adjacent snapshots."""

    def __init__(self, n_modes=29, width=80, n_frequencies=12):
        super().__init__()
        self.n_modes = n_modes
        self.register_buffer("anchors", torch.tensor([4.10, 4.15, 4.20], dtype=torch.float64))
        self.register_buffer("frequencies", math.pi * torch.arange(1, n_frequencies + 1))
        self.register_buffer("q_scale", torch.ones(()))
        self.register_buffer("dq_scale", torch.ones(()))
        n_inputs = 2 + 2 * n_frequencies

        def decoder(input_dim):
            return nn.Sequential(
                nn.Linear(input_dim, width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, n_modes),
            )

        self.velocity = decoder(n_inputs)
        self.pressure = decoder(n_inputs + 1)

    @torch.no_grad()
    def calibrate(self, signal):
        t = torch.linspace(*self.anchors[[0, 2]].tolist(), 1001, dtype=torch.float64,
                           device=self.anchors.device)
        q, dq = signal(t)
        self.q_scale.copy_(q.abs().max().clamp_min(1e-12))
        self.dq_scale.copy_(dq.abs().max().clamp_min(1e-12))

    def chord(self, t):
        # All fields are stored on exactly three observed times.
        z = ((t.reshape(-1).double() - self.anchors[0]) /
             (self.anchors[1] - self.anchors[0])).clamp(0.0, 2.0)
        return (1.0 - (z[:, None] - z.new_tensor([0.0, 1.0, 2.0])).abs()).clamp_min(0).float()

    def forward(self, t, signal, enabled=True):
        t = t.reshape(-1).double()
        blend = self.chord(t)
        linear = torch.nn.functional.pad(blend, (0, self.n_modes - 3))
        if not enabled:
            return linear, linear
        # One call per head evaluates both the query and its three reference times.
        times = torch.cat([t, self.anchors])
        q, dq = signal(times)
        phase = ((times - self.anchors[1]) / (self.anchors[1] - self.anchors[0])).float()
        angles = phase[:, None] * self.frequencies
        x = torch.cat([phase[:, None], (q.reshape(-1, 1) / self.q_scale).float(),
                       angles.sin(), angles.cos()], dim=1)
        u = self.velocity(x)
        p = self.pressure(torch.cat([x, (dq.reshape(-1, 1) / self.dq_scale).float()], dim=1))
        return (linear + u[:-3] - blend @ u[-3:],
                linear + p[:-3] - blend @ p[-3:])


def mix_fields(modes, u_weights, p_weights):
    """Cartesian product of spatial sites and times, output [space, time, component]."""
    u = torch.einsum("nmc,tm->ntc", modes[..., :3], u_weights)
    p = torch.einsum("nm,tm->nt", modes[..., 3], p_weights)
    return torch.cat([u, p[..., None]], dim=-1)
