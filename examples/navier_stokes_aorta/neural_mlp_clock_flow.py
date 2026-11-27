"""Standalone coordinate -> (u, v, w, p/rho) hybrid with trained temporal MLPs."""

import torch
from torch.nn import functional as F

from .neural10_slabs import SlabFlow
from .neural_mlp_clock import AnchoredClock


class NeuralClockFlow(SlabFlow):
    def __init__(self, config, state):
        super().__init__(config, state)
        self.requires_grad_(False)
        mode_count = len(config["frames"]) + self.background_weights.shape[1] + self.bubbles.shape[1]
        self.decoder = AnchoredClock(mode_count, config["clock_width"], config["clock_frequencies"])
        self.neural_enabled = True

    def weights(self, t):
        u, p = self.decoder(t, self.temporal.signal, enabled=self.neural_enabled)
        # Reproduce constant fields exactly across the observed spatial snapshots.
        def normalize(w):
            first = 1.0 - w[:, 1:3].sum(1, keepdim=True)
            return torch.cat([first, w[:, 1:]], dim=1)
        return normalize(u), normalize(p)

    def modes(self, f):
        observed_and_global = self.anchor_modes(f)
        local = torch.einsum("nk,nkmc->nmc", f["cw"], self.bubbles[f["ci"].long()])
        local = local * f["envelope"][:, None, None]
        all_modes = torch.cat([observed_and_global, local], dim=1)
        gate = torch.tanh(f["depth"] / .00045)[:, None, None]
        return torch.cat([all_modes[..., :3] * gate, all_modes[..., 3:]], dim=-1)

    def decode(self, f, t):
        results = []
        for start in range(0, len(t), 256):
            stop = min(start + 256, len(t))
            fields = {key: value[start:stop] for key, value in f.items()}
            modes = self.modes(fields)
            u, p = self.weights(t[start:stop])
            results.append(torch.cat([
                (modes[..., :3] * u[..., None]).sum(dim=1),
                (modes[..., 3] * p).sum(dim=1, keepdim=True),
            ], dim=1))
        return torch.cat(results, dim=0)

    @torch.no_grad()
    def teacher_weights(self, t):
        """Analytic temporal law for initialization, using prescribed forcing only."""
        k = self.config["slabs"]
        left, _, fraction = self.temporal.segment(t.reshape(-1).double())
        seg = left.argmax(1)
        time = (fraction * k).clamp(0, k)
        before = time.floor().long().clamp(0, k-1)
        frac = (time - before).float()
        local = torch.zeros((len(t), self.bubbles.shape[1]), device=t.device)
        for i, weight in ((before, 1-frac), (before+1, frac)):
            col = seg*(k-1) + (i-1).clamp(0, k-2)
            local += F.one_hot(col, local.shape[1]) * (weight*((i > 0) & (i < k)))[:, None]
        u, p = self.clock(t)
        return torch.cat([u.float(), local], 1), torch.cat([p.float(), local], 1)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = NeuralClockFlow(checkpoint["config"], checkpoint["state"])
    model.load_state_dict(checkpoint["state"])
    return model.to(device).eval()


def load_linear(path, device="cpu"):
    model = load_model(path, device=device)
    model.neural_enabled = False
    return model
