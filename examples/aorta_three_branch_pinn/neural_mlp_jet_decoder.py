"""Shared nonlinear decoder for the local, anchor-preserving jet evolution."""
from __future__ import annotations

import torch
from torch import nn


class JetDecoder(nn.Module):
    """Predict all interior velocity and pressure modes from a small node code.

    The latent vector has no time or component axis. The same two hidden layers
    and output layer are used for every spatial node in the jet region.
    """

    def __init__(self, node_positions, output_scale, *, latent_size, width):
        super().__init__()
        self.register_buffer("positions", node_positions.detach().clone())
        self.register_buffer("output_scale", output_scale.detach().clone())
        self.latent = nn.Embedding(len(node_positions), latent_size)
        nn.init.normal_(self.latent.weight, std=0.1)
        self.hidden = nn.Sequential(
            nn.Linear(latent_size + 3, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
        )
        self.readout = nn.Linear(width, output_scale.numel())

    def forward(self, node_ids=None):
        if node_ids is None:
            position, code = self.positions, self.latent.weight
        else:
            position, code = self.positions[node_ids], self.latent(node_ids)
        decoded = self.readout(self.hidden(torch.cat((position, code), dim=-1)))
        return decoded.unflatten(-1, self.output_scale.shape) * self.output_scale
