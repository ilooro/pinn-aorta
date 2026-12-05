"""Anchor predictor with a shared nonlinear jet decoder trained on full-field NS."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .neural10_slabs import SlabFlow
from .neural_mlp_jet_decoder import JetDecoder


class NeuralJet(SlabFlow):
    def __init__(self, config, state, active, positions, scale):
        super().__init__(config, state)
        # SlabFlow supplies the anchor/background field operators. Its free
        # per-node/time readout is replaced entirely by the neural decoder.
        del self.bubbles
        self.register_buffer("active", active.to(torch.long))
        lookup = torch.zeros(self.coarse.size, dtype=torch.int32)
        lookup[active] = torch.arange(1, len(active) + 1, dtype=lookup.dtype)
        self.register_buffer("node_lookup", lookup)
        self.jet_mlp = JetDecoder(
            positions, scale, latent_size=config["latent_size"], width=config["width"]
        )
        self.jet_enabled = True
        self._table_cache = None
        self.requires_grad_(False)
        self.jet_mlp.requires_grad_(True)

    def train(self, mode=True):
        self._table_cache = None
        return super().train(mode)

    def _apply(self, fn, *args, **kwargs):
        self._table_cache = None
        return super()._apply(fn, *args, **kwargs)

    def modes_table(self):
        # A frozen eval-only cache avoids repeatedly invoking the same MLP on
        # the same finite set of nodes. It is absent from state_dict.
        if self.training or torch.is_grad_enabled():
            return F.pad(self.jet_mlp(), (0, 0, 0, 0, 1, 0))
        versions = tuple(parameter._version for parameter in self.jet_mlp.parameters())
        if self._table_cache is None or self._table_cache[0] != versions:
            table = F.pad(self.jet_mlp(), (0, 0, 0, 0, 1, 0))
            self._table_cache = (versions, table)
        return self._table_cache[1]

    def decode(self, f, t):
        modes = self.anchor_modes(f)
        wu, wp = self.clock(t)
        velocity = (wu[:, :, None] * modes[:, :, :3]).sum(dim=1)
        pressure = (wp * modes[:, :, 3]).sum(dim=1, keepdim=True)
        field = torch.cat((velocity, pressure), dim=1)
        if self.jet_enabled:
            n = self.config["slabs"]
            left, _, frac = self.temporal.segment(t.double())
            phase = (frac * n).clamp(0, n)
            cell = phase.floor().long().clamp(0, n - 1)
            w_right = (phase - cell).to(field.dtype)
            offset = left.argmax(dim=1) * (n - 1)
            node = self.node_lookup[f["ci"].long()].long()
            table = self.modes_table()
            for knot, weight in ((cell, 1 - w_right), (cell + 1, w_right)):
                slot = offset + (knot - 1).clamp(0, n - 2)
                local = (table[node, slot[:, None]] * f["cw"][:, :, None]).sum(dim=1)
                gate = weight * ((knot > 0) & (knot < n)) * f["envelope"]
                field = field + gate[:, None] * local
        wall = torch.tanh(f["depth"] / 0.00045)
        return torch.cat((field[:, :3] * wall[:, None], field[:, 3:]), dim=1)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint["state"]
    net = NeuralJet(
        checkpoint["config"], state, state["active"],
        state["jet_mlp.positions"], state["jet_mlp.output_scale"]
    )
    net.load_state_dict(state)
    return net.to(device).eval()


def load_without_network(path, device="cpu"):
    net = load_model(path, device)
    net.jet_enabled = False
    return net
