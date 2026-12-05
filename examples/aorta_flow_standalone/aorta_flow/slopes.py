import numpy as np
import torch
from scipy import sparse

from .geometry import CubicGrid
from .operators import encode
from .time_basis import TemporalBasis


def fit_slopes(net, stencil, device):
    cfg = net.config
    cfg["pressure"] = "lagged_diameter"
    net.temporal = TemporalBasis(cfg["frames"], net.table, cfg["velocity"], cfg["pressure"]).to(device)
    cfg["harmonics"] = 2
    origin = (np.array(cfg["origin"]) - 2 * 0.0016).tolist()
    shape = (
        np.ceil(
            (np.array(cfg["origin"]) + np.array(cfg["shape"]) * cfg["spacing"] - origin) / 0.0016
        ).astype(int)
        + 4
    ).tolist()
    cfg.update(coarse_origin=origin, coarse_spacing=0.0016, coarse_shape=shape)
    net.coarse = CubicGrid(origin, shape, 0.0016).to(device)
    net.bubbles = torch.nn.Parameter(
        torch.zeros(net.coarse.size, (len(cfg["frames"]) - 1) * 2, 4, device=device)
    )
    with np.load(stencil, allow_pickle=False) as sites:
        x, h = sites["xyz"], sites["h"]
    with torch.inference_mode():
        d = (
            torch.cat(
                [
                    net.depth(torch.as_tensor(z, device=device))
                    for z in np.array_split(x, len(x) // 1024 + 1)
                ]
            )
            .cpu()
            .numpy()
        )
    _, B, f = encode(net, x, device)
    accel = np.zeros_like(f[:, :, :3])
    for axis in range(3):
        shift = np.zeros_like(x)
        shift[:, axis] = h
        _, _, p = encode(net, x + shift, device)
        _, _, m = encode(net, x - shift, device)
        grad = (p - m) / (2 * h[:, None, None])
        accel -= f[:, :, axis, None] * grad[:, :, :3]
        accel[:, :, axis] -= grad[:, :, 3]
        accel += (
            3.365e-6 * ((p[:, :, :3] - f[:, :, :3]) + (m[:, :, :3] - f[:, :, :3])) / h[:, None, None] ** 2
        )
    at = net.temporal.anchors
    with torch.inference_mode():
        lower = torch.maximum(at - 1.0e-5, at[0])
        upper = torch.where(at == at[0], at + 1.0e-5, at)
        dw = ((net.temporal(upper)[0] - net.temporal(lower)[0]) / (upper - lower)[:, None]).cpu().numpy()
    raw = accel - np.einsum("nac,ta->ntc", f[:, :, :3], dw)
    amp = np.linalg.norm(raw, axis=2, keepdims=True)
    raw *= 40.0 / np.maximum(40.0, amp)
    weights = (np.clip(d / 0.00035, 0.015, 1.0) ** 0.45).astype("f4")
    used = np.unique(B.indices)
    B = (sparse.diags(weights) @ B[:, used]).tocsr()
    bt = B.T.tocsr()
    diag = np.asarray(B.power(2).sum(0)).ravel()
    ridge = 0.002 + 0.12 * np.maximum(diag, 0.1)
    dt = np.diff(np.asarray(cfg["frames"]) / 100)
    targets = np.stack(
        [
            dt[None, :, None] * (raw[:, :-1] - raw[:, 1:]) / 8,
            -dt[None, :, None] * (raw[:, :-1] + raw[:, 1:]) / 8,
        ],
        2,
    )
    rhs = bt @ (targets.reshape(len(x), -1) * weights[:, None]).astype("f4")
    c = np.zeros_like(rhs)
    r = rhs.copy()
    scale = 1 / (diag + ridge)[:, None]
    p = scale * r
    dot = (r * p).sum(0, dtype="f8")
    for _ in range(35):
        op = bt @ (B @ p) + ridge[:, None] * p
        rate = dot / np.maximum((p * op).sum(0, dtype="f8"), 1e-30)
        c += p * rate
        r -= op * rate
        z = scale * r
        nxt = (r * z).sum(0, dtype="f8")
        p = z + p * nxt / np.maximum(dot, 1e-30)
        dot = nxt
    net.bubbles.data[torch.as_tensor(used.astype("i8"), device=device), :, :3] = torch.tensor(
        (c * 0.72).reshape(len(used), -1, 3), device=device
    )


@torch.inference_mode()
def basis(net, xyz):
    ids, values = [], []
    device = net.bubbles.device
    for chunk in np.array_split(xyz, 1 + len(xyz) // 1024):
        x = torch.as_tensor(chunk, device=device)
        index, weight = net.coarse(x)
        weight *= torch.tanh(net.depth(x) / 0.00045)[:, None]
        ids.append(index.int().cpu().numpy())
        values.append(weight.cpu().numpy())
    return sparse.csr_matrix(
        (
            np.concatenate(values).ravel(),
            np.concatenate(ids).ravel(),
            np.arange(0, 64 * len(xyz) + 1, 64, dtype="i4"),
        ),
        shape=(len(xyz), net.coarse.size),
    )


def solve(mass, gradients, prior, divergence, smoothness, ridge, steps, observations=None):
    div = sparse.hstack(gradients, format="csr")
    div_t = div.T.tocsr()
    source = prior.transpose(2, 0, 1).reshape(-1, prior.shape[1])
    n, modes = prior.shape[:2]
    mass_t = mass.T.tocsr()
    transposes = [g.T.tocsr() for g in gradients]

    def components(v):
        return v.reshape(3, n, modes).transpose(1, 0, 2).reshape(n, 3 * modes)

    def stack(v):
        return v.reshape(n, 3, modes).transpose(1, 0, 2).reshape(3 * n, modes)

    def normal(v):
        y = components(v)
        result = mass_t @ (mass @ y)
        for g, adj in zip(gradients, transposes):
            result += smoothness**2 * (adj @ (g @ y))
        return stack(result) + divergence**2 * (div_t @ (div @ v)) + ridge * v

    measured = (
        mass @ components(source)
        if observations is None
        else observations.transpose(0, 2, 1).reshape(-1, 3 * modes)
    )
    target = stack(mass_t @ measured) + ridge * source
    diag = np.asarray(mass.power(2).sum(0)).ravel() + ridge
    for g in gradients:
        diag += smoothness**2 * np.asarray(g.power(2).sum(0)).ravel()
    inv = 1 / (np.tile(diag, 3) + divergence**2 * np.asarray(div.power(2).sum(0)).ravel())
    value = source.copy()
    r = target - normal(value)
    direction = r * inv[:, None]
    dot = (r * direction).sum(0, dtype="f8")
    before = np.sqrt(np.mean((div @ source) ** 2, axis=0))
    for _ in range(steps):
        op = normal(direction)
        rate = (dot / np.maximum((direction * op).sum(0, dtype="f8"), 1e-35)).astype("f4")
        value += direction * rate
        r -= op * rate
        z = r * inv[:, None]
        nxt = (r * z).sum(0, dtype="f8")
        direction = z + direction * (nxt / np.maximum(dot, 1e-35)).astype("f4")
        dot = nxt
    after = np.sqrt(np.mean((div @ value) ** 2, axis=0))
    return value.reshape(3, n, modes).transpose(1, 2, 0), before.tolist(), after.tolist()


def project_slopes(net, stencil, device):
    with np.load(stencil, allow_pickle=False) as sites:
        xyz, h = sites["xyz"], sites["h"]
    mass = basis(net, xyz)
    gradients = []
    for axis in range(3):
        offset = np.zeros_like(xyz)
        offset[:, axis] = h
        gradients.append(sparse.diags(0.5 / h) @ (basis(net, xyz + offset) - basis(net, xyz - offset)))
    ids = np.unique(np.concatenate([m.indices for m in [mass, *gradients]]))
    mass = mass[:, ids].tocsr()
    gradients = [g[:, ids].tocsr() for g in gradients]
    prior = net.bubbles.detach().cpu().numpy()[ids, :, :3]
    result, _before, _after = solve(mass, gradients, prior, 0.008, 0.0008, 0.001, 95)
    if not np.isfinite(result).all():
        raise ValueError("Divergence regularization failed")
    with torch.no_grad():
        net.bubbles[torch.as_tensor(ids.astype("i8"), device=device), :, :3] = torch.tensor(
            result, device=device
        )
