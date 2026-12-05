import numpy as np
import torch
from scipy import sparse
from scipy.spatial import cKDTree
from torch.nn import functional as F

from .operators import encode, operator

NU = 3.365e-6


def build_averages(xyz, wall_weights, radius_mm, n_centres, neighbours, seed, device, curl_weight=0.0):
    """Build normalized positive local quadratures without using field values."""
    count = len(xyz)
    if radius_mm <= 0 or n_centres < 1 or neighbours < 2 or count < 2:
        raise ValueError("Weak quadrature requires positive length scales and multiple sites")
    radius = radius_mm / 1000
    rng = np.random.default_rng(seed + 467)
    ids = np.sort(rng.choice(count, min(n_centres, count), replace=False))
    tree = cKDTree(xyz)
    spacing = tree.query(xyz, k=[min(9, count)], workers=2)[0].ravel()
    volume = np.clip((spacing / max(np.median(spacing), 1e-8)) ** 3, 0.125, 8)
    dist, indices = tree.query(xyz[ids], k=min(neighbours, count), workers=2)
    wall = wall_weights.detach().cpu().numpy()
    delta_wall = (wall[indices] - wall[ids, None]) / 0.65
    weights = np.exp(-0.5 * ((dist / radius) ** 2 + delta_wall**2)) * volume[indices]
    weights[dist > 3 * radius] = 0
    weights /= weights.sum(axis=1, keepdims=True)
    indptr = np.arange(0, indices.size + 1, indices.shape[1], dtype=np.int32)
    mat = sparse.csr_matrix(
        (weights.ravel().astype("f4"), indices.ravel().astype("i4"), indptr), shape=(len(ids), count)
    )
    mat.eliminate_zeros()
    base = (operator(mat, device), wall_weights[torch.as_tensor(ids, device=device)])
    if not curl_weight:
        return base
    delta = (xyz[indices] - xyz[ids, None, :]).astype("f8") / radius
    delta -= np.einsum("nk,nki->ni", weights, delta)[:, None, :]
    gram = np.einsum("nki,nk,nkj->nij", delta, weights, delta)
    eig = np.linalg.eigvalsh(gram)
    selected = (wall[ids] > 0.999) & (eig[:, 0] > 0.025) & (eig[:, 2] < 25 * eig[:, 0])
    if selected.sum() < 1:
        raise ValueError("No interior curl-test neighbourhoods")
    forms = np.linalg.solve(
        gram[selected], (delta[selected] * weights[selected, :, None]).transpose(0, 2, 1)
    )
    curl_ops = []
    cols = indices[selected].ravel().astype("i4")
    ptr = np.arange(0, len(cols) + 1, indices.shape[1], dtype="i4")
    for direction in range(3):
        form = sparse.csr_matrix(
            (forms[:, direction].ravel().astype("f4"), cols, ptr), shape=(int(selected.sum()), count)
        )
        form.eliminate_zeros()
        curl_ops.append(operator(form, device))
    return (*base, curl_ops, curl_weight)


def blend_losses(momentum, divergence, point_m, point_d, smoothing, strong_fraction, inertial=None):
    """Average the complete signed NS residual before scoring each test function."""
    average, center_w = smoothing[:2]
    weak_m = average(momentum)
    weak_d = average(divergence[:, :, None])[:, :, 0]

    def huber(values):
        return 2 * (torch.sqrt(1 + values.square()) - 1)

    lm = (huber(weak_m / 10) * center_w[:, None, None]).mean()
    ld = (huber(weak_d / 15) * center_w[:, None]).mean()
    loss_m = strong_fraction * point_m + (1 - strong_fraction) * lm
    if len(smoothing) > 2:
        gx, gy, gz = (op(inertial) for op in smoothing[2])
        scaled_curl = torch.stack(
            (gy[..., 2] - gz[..., 1], gz[..., 0] - gx[..., 2], gx[..., 1] - gy[..., 0]), dim=-1
        )
        loss_m = loss_m + smoothing[3] * huber(scaled_curl / 10).mean()
    return loss_m, strong_fraction * point_d + (1 - strong_fraction) * ld


def build_operators(net, x, h, active, device):
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)

    def op(m):
        return operator(m[:, active], device)

    _, bu, obs = encode(net, x, device)
    du, dp, deriv = [], [], []
    lap_data = np.zeros_like(obs[:, :, :3])
    lap_matrix = sparse.csr_matrix(bu.shape, dtype="f4")
    inv2h = sparse.diags(0.5 / h)
    invh2 = sparse.diags(1 / h**2)
    for j in range(3):
        offset = np.zeros_like(x)
        offset[:, j] = h
        bp, up, yp = encode(net, x + offset, device)
        bm, um, ym = encode(net, x - offset, device)
        du.append(op(inv2h @ (up - um)))
        dp.append(op(inv2h @ (bp - bm)))
        deriv.append((yp - ym) / (2 * h[:, None, None]))
        lap_matrix = lap_matrix + invh2 @ ((up - bu) + (um - bu))
        lap_data += ((yp[:, :, :3] - obs[:, :, :3]) + (ym[:, :, :3] - obs[:, :, :3])) / h[
            :, None, None
        ] ** 2
    with torch.no_grad():
        depth = torch.cat([net.depth(tensor(chunk)) for chunk in np.array_split(x, max(1, len(x) // 1024))])
    return (
        op(bu),
        du,
        dp,
        op(lap_matrix),
        tensor(obs),
        tensor(np.stack(deriv, axis=1)),
        tensor(lap_data),
        (depth / 0.00065).clamp(0.025, 1),
    )


def physics_terms(
    net, operators, segment, fraction, time_samples=None, times=None, smoothing=None, strong_fraction=1.0
):
    B, Gu, Gp, L, obs, deriv, lap, w = operators
    k = net.config["slabs"]
    lo, hi = net.temporal.anchors[segment : segment + 2]
    dt = (hi - lo) / k
    samples = k if time_samples is None else time_samples
    if times is None:
        query = torch.arange(samples, device=obs.device, dtype=torch.float64) + fraction
        t = lo + query * ((hi - lo) / samples)
    else:
        t = times
    wu, wp = net.clock(t)
    sign = torch.where(t <= net.temporal.anchors[0] + 1e-12, 1.0, -1.0)
    dwu = (net.clock(t + sign * 1e-5)[0] - wu) / (sign[:, None] * 1e-5)
    wu, wp, dwu = wu.float(), wp.float(), dwu.float()
    modes = net.jet_mlp()[:, segment * (k - 1) : (segment + 1) * (k - 1)]
    padded = F.pad(modes, (0, 0, 1, 1))
    if times is None and samples == k:
        coeff = torch.lerp(padded[:, :-1], padded[:, 1:], fraction)
        ct = (padded[:, 1:, :3] - padded[:, :-1, :3]) / dt
    else:
        phase = query * k / samples if times is None else (t - lo) / dt
        cell = (phase.ceil() - 1 if fraction == 1 else phase.floor()).long().clamp(0, k - 1)
        right_weight = (phase - cell).to(padded.dtype)[None, :, None]
        lower, upper = padded[:, cell], padded[:, cell + 1]
        coeff = torch.lerp(lower, upper, right_weight)
        ct = (upper[:, :, :3] - lower[:, :, :3]) / dt

    def mix(base, temporal):
        return torch.einsum("nac,ta->ntc", base, temporal)

    u = mix(obs[:, :, :3], wu) + B(coeff[:, :, :3])
    ut = mix(obs[:, :, :3], dwu) + B(ct)
    momentum = ut - NU * (mix(lap, wu) + L(coeff[:, :, :3]))
    grad_p, div = [], 0.0
    for j in range(3):
        du = mix(deriv[:, j, :, :3], wu) + Gu[j](coeff[:, :, :3])
        grad_p.append(deriv[:, j, :, 3] @ wp.T + Gp[j](coeff[:, :, 3:])[:, :, 0])
        momentum = momentum + u[:, :, j, None] * du
        div = div + du[:, :, j]
    inertial = momentum
    momentum = inertial + torch.stack(grad_p, dim=2)

    def penalty(v):
        return 2 * (torch.sqrt(1 + v.square()) - 1)

    mom_loss = (w[:, None, None] * penalty(momentum / 10.0)).mean()
    div_loss = (w[:, None] * penalty(div / 15.0)).mean()
    if smoothing is not None:
        mom_loss, div_loss = blend_losses(
            momentum, div, mom_loss, div_loss, smoothing, strong_fraction, inertial
        )
    reg = (coeff[:, :, :3] / 0.15).square().mean() + (coeff[:, :, 3] / 0.04).square().mean()
    return mom_loss, div_loss, reg


def training_fraction(pair, rng):
    if pair % 24 in (22, 23):
        return float(pair % 24 - 22)
    return 0.5 if pair % 3 == 0 else float(rng.uniform(0.1, 0.9))


def frame_quadrature(segment):
    """One query in each of 12 time cells, with the six frame times included."""
    start = 410 + 5 * segment
    times = start / 100 + (np.arange(12) + 0.5) * (0.05 / 12)
    times[[0, 2, 4, 7, 9, 11]] = (start + np.arange(6)) / 100
    return times


def normalized_positions(active, shape):
    index = np.stack(np.unravel_index(active, shape), axis=1).astype("f4")
    return torch.from_numpy(2 * (index - index.min(0)) / np.maximum(np.ptp(index, axis=0), 1) - 1)
