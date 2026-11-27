"""Inference-only cache of the PINN's own spatial activations at repeated coordinates."""
from collections import OrderedDict
import hashlib
import torch

from .neural10_model import load_model as load_network


class Cached(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.cache = OrderedDict()

    @torch.inference_mode()
    def forward(self, xyzt):
        xyz, t = xyzt[:, :3], xyzt[:, 3]
        points = xyz.detach().cpu().contiguous().numpy()
        identity = hashlib.blake2b(points.tobytes(), digest_size=24).digest()
        if identity not in self.cache:
            self.cache[identity] = self.net.spatial(self.net.encode(xyz))
            if len(self.cache)>96:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(identity)
        modes, bubbles, gate = self.cache[identity]
        wu, wp = self.net.temporal(t)
        curve = self.net.bubble_weights(t)
        delta = (curve[...,None]*bubbles).sum(1)
        u = gate[:,None]*((modes[...,:3]*wu[...,None]).sum(1)+delta[:,:3])
        p = (modes[...,3]*wp).sum(1)+delta[:,3]
        return torch.cat((u,p[:,None]),1)


def load_model(checkpoint, device="cpu"):
    return Cached(load_network(checkpoint,device)).eval()
