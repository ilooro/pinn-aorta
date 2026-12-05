"""Nonlinear auto-decoder of the full major and wall modal branches."""
import torch
from torch import nn


class NodeDecoder(nn.Module):
    def __init__(self, n_nodes, rank, hidden, shape):
        super().__init__()
        self.shape = tuple(shape)
        width = 1
        for n in shape:
            width *= n
        self.code = nn.Embedding(n_nodes, rank)
        self.net = nn.Sequential(nn.Linear(rank, hidden), nn.SiLU(), nn.Linear(hidden, width))
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))

    def forward(self, ids=None):
        code = self.code.weight if ids is None else self.code(ids)
        return (self.net(code) * self.scale + self.center).reshape(*code.shape[:-1], *self.shape)

    @classmethod
    def initialize(cls, target, rank, hidden):
        raw = target.detach().flatten(1)
        width = raw.shape[1]
        if not 1 <= rank <= width or hidden < 2 * rank:
            raise ValueError("Decoder requires 1 <= rank <= output width and hidden width >= 2*rank")
        fit = cls(len(raw), rank, hidden, target.shape[1:]).to(raw.device)
        with torch.no_grad():
            fit.center.copy_(raw.mean(0))
            fit.scale.copy_((raw - fit.center).square().mean(0).sqrt().clamp_min(1e-6))
            y = (raw - fit.center) / fit.scale
            _, axes = torch.linalg.eigh(y.T @ y / len(y))
            basis = axes[:, -rank:].flip(1)
            fit.code.weight.copy_(y @ basis)
            a, _, b = fit.net
            identity = torch.eye(rank, device=raw.device)
            a.weight[:rank].copy_(identity)
            a.weight[rank:2 * rank].copy_(-identity)
            a.bias[:2 * rank].zero_()
            b.weight.zero_()
            b.weight[:, :rank].copy_(basis)
            b.weight[:, rank:2 * rank].copy_(-basis)
            b.bias.zero_()
        return fit
