"""CPU checks of the static field, using only the supplied checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .field import Reconstruction, Saved, T0, T1


def fp64(data):
    if isinstance(data, dict):
        return {key: fp64(value) for key, value in data.items()}
    return data.double() if torch.is_tensor(data) and data.is_floating_point() else data


def sample(geo):
    """Choose off-grid points by signed distance in the saved static geometry."""
    rng = np.random.default_rng(20521)
    xyz = torch.tensor(rng.uniform([-.040, -.015, -.126], [.009, .021, -.014], (8192, 3)))
    depth = geo.distance(xyz, None)
    # Pair near-wall and core points to exercise both at every part of the wave.
    near = xyz[(depth > .00008) & (depth < .00045)][:24]
    core = xyz[(depth > .002) & (depth < .013)][:24]
    if len(near) != 24 or len(core) != 24:
        raise ValueError("Insufficient interior points for the static aorta test")
    return torch.stack((near, core), dim=1).flatten(0, 1)


def compare(actual, expected, atol, rtol=2e-8):
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    delta = (actual.detach() - expected.detach()).abs()
    return {"max_abs": delta.max().item(),
            "max_scaled": (delta / (1 + expected.detach().abs())).max().item()}


def derivatives(f, geo, points, times):
    xt = torch.cat((points, times[:, None]), dim=1).requires_grad_(True)
    # The ordinary forward path contains no hand-coded derivative formulas.
    y = f(xt, geo)
    jac = torch.stack([torch.autograd.grad(row.sum(), xt, create_graph=True)[0]
                       for row in y.unbind(1)], dim=1)
    lap = torch.stack([sum(torch.autograd.grad(row[:, k].sum(), xt,
                          retain_graph=True)[0][:, k] for k in range(3))
                       for row in jac.unbind(1)], dim=1)
    with torch.no_grad():
        yy, jj, ll = f(xt, geo, derivatives=True)
        results = {
            "n": len(xt),
            "value": compare(yy, y, 1e-10),
            "velocity_only": compare(f(xt, geo, velocity_only=True), y[:, :3], 1e-10),
            "grad_U": compare(jj[:, :3, :3], jac[:, :3, :3], 2e-8),
            "grad_q": compare(jj[:, 3, :3], jac[:, 3, :3], 2e-8),
            "dt_U": compare(jj[:, :3, 3], jac[:, :3, 3], 2e-8),
            "dt_q": compare(jj[:, 3, 3], jac[:, 3, 3], 2e-8),
            "lap_U": compare(ll[:, :3], lap[:, :3], 2e-5),
            "lap_q": compare(ll[:, 3], lap[:, 3], 2e-5),
        }
        if f.use_source:
            # Check the value independently of the transition interpolation.
            acc = (geo.inflow(times) - geo.inflow(times - geo.eps)) / geo.eps
            src = geo.pressure_source(points, times, False)
            results["source"] = compare(src, geo.inertance.value(points) * acc, 2e-9)
            results["source_dt_peak"] = geo.pressure_source(
                points, times, True)[1][:, 3].abs().max().item()
        return results


def queries(m, points, times):
    x = points.numpy()
    t = times.numpy()
    y = m.query(x, t)
    if y.shape != (len(x), 4) or not np.isfinite(y).all():
        raise AssertionError("Expected finite N x 4 predictions")
    singles = np.vstack([m.query(p[None], tj) for p, tj in zip(x, t, strict=True)])
    np.testing.assert_allclose(singles, y, atol=2e-5, rtol=0)
    for tj in (T0, 4.15, 4.173, T1):
        np.testing.assert_allclose(m.query(x, tj), m.query(x, np.full(len(x), tj)),
                                   atol=2e-5, rtol=0)
    bad = ((x, T0-.0001), (x, T1+.0001), (x, np.nan), (x, np.inf),
           (x, t[:-1]), (x, t[:, None]), (x[0], t[0]), (x[:, :2], t),
           (x[:0], t[0]), (np.array([[0., np.nan, 0.]]), 4.17))
    for xx, tt in bad:
        try:
            m.query(xx, tt)
        except ValueError:
            continue
        raise AssertionError("Accepted invalid coordinates or time")
    probe = x[:1]
    return {"n": len(x), "max_abs_single_batch": float(np.abs(y - singles).max()),
            "rejected_invalid": len(bad), "probe_m": probe[0].tolist(),
            "probe_time_s": 4.173, "probe_U_q": m.query(probe, 4.173)[0].tolist()}


def verify(path):
    m = Reconstruction(path, "cpu")
    cp = torch.load(path, weights_only=True, map_location="cpu")
    if cp.get("format") != "shape-flow-v1":
        raise ValueError("This check requires a shape-flow-v1 static checkpoint")
    geo = Saved(fp64(cp["geometry"]), "cpu")
    x = sample(geo)
    d = geo.distance(x, None)
    # Avoid kinks at time knots and at the two ends of the acceleration ramp.
    i = torch.arange(len(x))
    knots = geo.knots[(geo.knots > T0+.001) & (geo.knots < T1-.001)]
    start = knots[(i//2) % len(knots)]
    ramp = start + geo.eps * (.13 + .71 * ((i*17)%47) / 47)
    ordinary = start + .001 + .007 * ((i*19)%47) / 47
    report = {"checkpoint": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "device": "cpu", "geometry": "static", "source": m.model.use_source,
              "travel": m.model.travel, "min_depth_m": d.min().item(),
              "max_depth_m": d.max().item(), "near_wall": int((d < .0005).sum()),
              "query_fp32": queries(m, x, torch.where(i % 2 == 0, ramp, ordinary))}
    f = m.model.double().requires_grad_(False)
    report["ordinary_fp64"] = derivatives(f, geo, x, ordinary)
    report["ramp_fp64"] = derivatives(f, geo, x, ramp)
    if f.use_source and report["ramp_fp64"]["source_dt_peak"] == 0:
        raise AssertionError("Pressure source transition was not exercised")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    result = verify(args.checkpoint)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result, allow_nan=False))
