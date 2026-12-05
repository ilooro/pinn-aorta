import numpy as np
from scipy.spatial import cKDTree

from .data import load_observations
from .spline_fit import (
    Divergence,
    Equations,
    curvature_penalty,
    design,
    grid_model,
    spline_nodes,
)


def quadratic_prior(nodes, xyz, obs, depth, spacing, neighbours, wall_profile):
    """Local quadratic fit to physical velocity with the wall factor in its design."""
    tree = cKDTree(xyz)
    n_frames = obs.shape[1]
    u = obs[:, :, :3].reshape(len(xyz), 3 * n_frames)
    p = obs[:, :, 3]
    wall = np.tanh(depth / 0.00045)
    surface = np.exp(-depth / 0.00045)
    prior = np.zeros((1 + len(nodes), 4 * n_frames), dtype="f4")
    wall_prior = prior.copy()
    for row in range(0, len(nodes), 192):
        q = nodes[row : row + 192]
        dist, ix = tree.query(q, k=neighbours, workers=3)
        r = np.maximum(dist[:, -1:], 0.35 * spacing)
        delta = (xyz[ix] - q[:, None, :]) / r[:, :, None]
        dx, dy, dz = delta.transpose(2, 0, 1)
        basis = np.stack((np.ones_like(dx), dx, dy, dz, dx**2, dy**2, dz**2, dx * dy, dx * dz, dy * dz), -1)
        weights = np.exp(-2.5 * (dist / r) ** 2)
        fi = basis * wall[ix, None]
        if wall_profile:
            fi = np.concatenate((fi, fi[:, :, :4] * surface[ix, None]), axis=2)
        fits, adjustments = [], []
        for features, values in ((fi, u), (basis, p)):
            adjoint = (features * weights[:, :, None]).transpose(0, 2, 1)
            gram = adjoint @ features
            reg = np.array([0.00005, 0.0008, 0.0008, 0.0008, 0.003, 0.003, 0.003, 0.003, 0.003, 0.003])
            if features.shape[2] > 10:
                reg = np.r_[reg, 0.0005, 0.003, 0.003, 0.003]
            diag = np.arange(features.shape[2])
            gram[:, diag, diag] += reg * np.maximum(gram[:, :1, :1].reshape(-1, 1), 0.1)
            beta = np.linalg.solve(gram, adjoint @ values[ix])
            deblur = (spacing / r) ** 2 / 3 * np.exp(-3 * (dist[:, :1] / r) ** 2)
            fits.append(beta[:, 0] - deblur * beta[:, 4:7].sum(1))
            adjustments.append(beta[:, 10] if features.shape[2] > 10 else np.zeros_like(beta[:, 0]))
        prior[row + 1 : row + 1 + len(q)] = np.concatenate(fits, axis=1)
        wall_prior[row + 1 : row + 1 + len(q)] = prior[row + 1 : row + 1 + len(q)] + np.concatenate(
            adjustments, axis=1
        )
    return np.stack((prior, wall_prior))


def temporal_coordinates(obs, exponent):
    """Smooth the weaker spatial modes more using the three noisy frames only."""
    values = obs.copy()
    inverses, penalties = [], []
    for channels in (slice(0, 3), slice(3, 4)):
        y = obs[:, :, channels].transpose(0, 2, 1)
        sample = y.reshape(-1, y.shape[-1]).astype("f8")
        rms = np.sqrt(np.mean(sample**2, axis=0))
        normalized = sample / rms
        gram = normalized.T @ normalized / len(normalized)
        power, axes = np.linalg.eigh(gram)
        axes = axes[:, ::-1]
        power = power[::-1]
        noise_fraction = 0.25**2 / (1 + 0.25**2)
        signal = np.maximum(power - noise_fraction, 0.02)
        factor = (signal.max() / signal) ** exponent
        transform = (axes / rms[:, None]).astype("f4")
        values[:, :, channels] = (y @ transform).transpose(0, 2, 1)
        inverses.append(np.linalg.inv(transform))
        penalties.append(factor)
    return values, inverses, penalties


def fit_anchors(data):
    xyz, obs, depth, geom = load_observations(data)
    frames = [410, 415, 420]
    vertices, faces = geom["wall_vertices"], geom["wall_faces"]
    table = np.load(data / "inlet.npy", allow_pickle=False)
    measured = obs
    obs, inverses, penalties = temporal_coordinates(obs, 0.6)
    u_penalty = np.repeat(0.06 * penalties[0], 3)
    p_penalty = 50 * penalties[1]
    coarse = 0.0028
    origin = np.minimum(vertices.min(0), xyz.min(0)) - 3 * coarse
    shape = np.ceil((np.maximum(vertices.max(0), xyz.max(0)) - origin) / coarse).astype(int) + 4
    cfg = {
        "frames": list(map(int, frames)),
        "coarse_origin": origin.tolist(),
        "coarse_shape": shape.tolist(),
        "coarse_spacing": coarse,
        "velocity": "flow",
        "pressure": "lagged_diameter",
        "harmonics": 1,
    }
    model = grid_model(xyz, 0.00057, vertices, faces, table, cfg)
    nodes, positions = spline_nodes(model)
    print(f"{len(xyz)} observations per frame, {len(nodes)} active spatial knots", flush=True)
    c = quadratic_prior(positions, xyz, obs, depth, 0.00057, 120, True)
    eq = Equations(
        design(model, xyz),
        curvature_penalty(model, nodes),
        depth,
        len(frames),
        u_penalty,
        p_penalty,
        0.006,
        0.18,
        False,
    )
    valid = np.flatnonzero(depth > 5e-6)
    sample = np.random.default_rng(20261127).choice(valid, min(len(valid), 120000), replace=False)
    div = Divergence(model, xyz[sample], 4.0)
    div.add_diag(eq.diag)

    def normal(vector):
        output = eq.normal(vector)
        div.add_normal(output, vector)
        return output

    def inner(left, right):
        dots = np.sum(left * right, axis=(0, 1), dtype="f8")
        grouped = dots[: eq.nu].reshape(-1, 3)
        grouped[:] = grouped.sum(1, keepdims=True)
        return dots

    target = np.column_stack((obs[:, :, :3].reshape(len(xyz), -1), obs[:, :, 3]))
    target[:, : eq.nu] *= eq.observation_scale[:, None]
    residual = eq.adjoint(target) + 0.006 * c - normal(c)
    direction = residual / eq.diag
    dot = inner(direction, residual)
    for step in range(1, 26 + 1):
        image = normal(direction)
        denominator = inner(direction, image)
        alpha = (dot / np.maximum(denominator, 1e-35)).astype("f4")
        c += direction * alpha
        residual -= image * alpha
        scaled = residual / eq.diag
        new = inner(scaled, residual)
        direction = scaled + direction * (new / np.maximum(dot, 1e-35)).astype("f4")
        dot = new
    if not np.isfinite(c).all():
        raise ValueError("Nonfinite anchor parameters")
    params = model.coefficients.detach().numpy()
    u = c[:, :, : eq.nu].transpose(1, 0, 2).reshape(len(params), 2, len(frames), 3)
    p = c[0, :, eq.nu :]
    u = (u.transpose(0, 1, 3, 2) @ inverses[0]).transpose(0, 1, 3, 2)
    p = p @ inverses[1]
    params[:, :, :, :3] = u
    params[:, :, :, 3] = p[:, None, :]
    return model, xyz, measured
