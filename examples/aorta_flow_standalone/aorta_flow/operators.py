import numpy as np
import torch
from scipy import sparse

from .model import AortaFlow


class SparseProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, at, x):
        ctx.save_for_backward(at)
        return torch.sparse.mm(a, x)

    @staticmethod
    def backward(ctx, grad):
        (at,) = ctx.saved_tensors
        return None, None, torch.sparse.mm(at, grad.contiguous())


def operator(mat, device):
    def convert(m):
        m = m.tocsr()
        return torch.sparse_csr_tensor(
            torch.tensor(m.indptr.astype("i4"), device=device),
            torch.tensor(m.indices.astype("i4"), device=device),
            torch.tensor(m.data.astype("f4"), device=device),
            size=m.shape,
            device=device,
        )

    a, at = convert(mat), convert(mat.T)

    def apply(x):
        return SparseProduct.apply(a, at, x.flatten(1)).reshape(a.shape[0], *x.shape[1:])

    return apply


def encode(net, xyz, device):
    indices, weights, gate, anchors = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(xyz), 1024):
            x = torch.tensor(xyz[i : i + 1024], dtype=torch.float32, device=device)
            f = net.encode(x)
            if isinstance(net, AortaFlow):
                obs = net.anchor_modes(f)
            else:
                raw = net._combine(net.coefficients, f["idx"], f["w"])
                obs = torch.lerp(raw[:, 0], raw[:, 1], torch.exp(-f["depth"] / 0.00045)[:, None, None])
            g = torch.tanh(f["depth"] / 0.00045)
            obs[:, :, :3] *= g[:, None, None]
            anchors.append(obs.cpu().numpy())
            gate.append(g.cpu().numpy())
            indices.append(f["ci"].cpu().numpy())
            weights.append((f["cw"] * f["envelope"][:, None] if "envelope" in f else f["cw"]).cpu().numpy())
    b = sparse.csr_matrix(
        (
            np.concatenate(weights).ravel(),
            np.concatenate(indices).ravel(),
            np.arange(0, 64 * len(xyz) + 1, 64, dtype="i4"),
        ),
        shape=(len(xyz), net.coarse.size),
    )
    return b, sparse.diags(np.concatenate(gate)) @ b, np.concatenate(anchors)
