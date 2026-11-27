"""Small spatial network with a prescribed inlet basis and stochastic NS residuals.

Public predictions take physical (x,y,z,t) and return (U,p/rho). The fit opens
only the three supervised frame files, the immutable split and the geometry.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import pyvista as pv
import torch
from scipy.spatial import cKDTree
from torch import nn

from .dataset_indices import load_index_splits, load_pde_points, points_hash
from .inlet_profile import ContinuousInletProfile
from .wall_velocity_data import LABEL_FILE, LABEL_SHA256, verify_file

REPO = Path(__file__).resolve().parents[2]
DATA = REPO.parent / "data/Aorta_ryzhov_01_refined"
TIMES = (4.10, 4.15, 4.20)
NU = .0035 / 1040


class Wall:
    """Distance in the local tangent plane of the nearest native wall vertex."""
    def __init__(self, vertices, normals):
        self.vertices = vertices
        self.normals = normals
        self.tree = cKDTree(vertices)

    @classmethod
    def from_mesh(cls, path):
        mesh = pv.read(path).extract_surface().clean().triangulate().compute_normals(
            split_vertices=False, point_normals=True, cell_normals=False)
        return cls(np.asarray(mesh.points).copy(), np.asarray(mesh.point_data["Normals"]).copy())

    def features(self, xyz):
        # Far from the wall the local plane approximation is unnecessary.
        dist, index = self.tree.query(xyz)
        delta = xyz - self.vertices[index]
        normal = self.normals[index].copy()
        plane = (delta * normal).sum(axis=-1)
        normal *= np.where(plane < 0, -1, 1)[:, None]
        use_plane = dist < .004
        normal[~use_plane] = delta[~use_plane] / dist[~use_plane, None]
        return np.column_stack((xyz, np.where(use_plane, abs(plane), dist), normal)).astype("f4")


class TimeBasis(nn.Module):
    def __init__(self, speed):
        super().__init__()
        # Table begins at 4.09. Each entry is the prescribed inlet speed.
        speed = torch.as_tensor(speed, dtype=torch.float32)
        self.register_buffer("speed", speed)
        indices = torch.tensor([1, 6, 11])
        q = speed[indices]
        acc = (q - speed[indices - 1]) * 100
        self.register_buffer("anchor_q", q)
        self.register_buffer("inverse", torch.linalg.inv(torch.stack((q**2, acc, torch.ones(3)), -1)))

    def forward(self, t):
        # For an exact snapshot knot use the slope of the interval just ended.
        pos = (t - 4.09) * 100
        rounded = pos.round()
        pos = torch.where((pos - rounded).abs() < 4e-5, pos + (rounded-pos).detach(), pos)
        i = (pos.ceil().long() - 1).clamp(0, len(self.speed) - 2)
        dq = self.speed[i + 1] - self.speed[i]
        q = self.speed[i] + (pos - i) * dq
        s = (pos - 6) * .2
        anchors = torch.stack((.5*s*(s-1), 1-s*s, .5*s*(s+1)), -1)
        # Three extra modes vanish at every observation time. Physics and the
        # continuous inlet identify their spatial coefficients between frames.
        flow = (q - (anchors * self.anchor_q).sum(-1)) * 8
        odd = s * (1 - s*s)
        vel = torch.cat((anchors, torch.stack((flow, 2.6*odd, 4*s*odd), -1)), -1)
        pres = torch.stack((q*q, dq*100, torch.ones_like(q)), -1) @ self.inverse
        return vel, pres


class SpatialPINN(nn.Module):
    def __init__(self, speed, wall, width=128):
        super().__init__()
        self.wall = wall
        self.time = TimeBasis(speed)
        self.register_buffer("center", torch.tensor([-.017, .005, -.071]))
        self.register_buffer("freq", torch.randn(3, 48) * torch.linspace(.4, 3.2, 48))
        self.layers = nn.Sequential(nn.Linear(102, width), nn.SiLU(),
                                    nn.Linear(width, width), nn.SiLU(),
                                    nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 21))

    def modes(self, features):
        xyz = (features[..., :3] - self.center) / .025
        d = features[..., 3:4]
        gate = torch.tanh(d / .00065)
        arg = xyz @ self.freq
        encoded = torch.cat((xyz, arg.sin(), arg.cos(), gate, torch.tanh(d/.002),
                             torch.tanh(d/.006)), -1)
        coeff = self.layers(encoded)
        u = coeff[..., :18].unflatten(-1, (6, 3)) * gate.unsqueeze(-1)
        return u, coeff[..., 18:]

    def forward(self, xyzt):
        xyz = xyzt[:, :3]
        feat = torch.as_tensor(self.wall.features(xyz.detach().cpu().numpy()), device=xyz.device)
        # Carry the local tangent derivative into autograd for callers.
        d = feat[:, 3:4] + ((xyz - xyz.detach()) * feat[:, 4:]).sum(-1, keepdim=True)
        u, p = self.modes(torch.cat((xyz, d), -1))
        w, v = self.time(xyzt[:, 3])
        return torch.cat(((u * w.unsqueeze(-1)).sum(-2), (p*v).sum(-1, keepdim=True)), -1)


def load_model(checkpoint, device="cpu"):
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    wall = Wall(state["vertices"].numpy(), state["normals"].numpy())
    model = SpatialPINN(state["state"]["time.speed"], wall, state["width"])
    model.load_state_dict(state["state"])
    return model.to(device).eval()


def spatial_stencil(features):
    # Center plus +/- offsets in each physical spatial direction. Moving the
    # wall coordinate analytically within its local plane avoids extra lookups.
    h = (.28 * features[:, 3]).clamp(.000006, .00008)
    eye = torch.eye(3, device=features.device)
    unit = torch.cat((torch.zeros_like(eye[:1]), eye, -eye))
    offset = unit[None, :, :] * h[:, None, None]
    xyz = features[:, None, :3] + offset
    d = features[:, None, 3:4] + (offset * features[:, None, 4:]).sum(-1, keepdim=True)
    return torch.cat((xyz, d), -1), h


def physics(model, collocation, t):
    stencil, h = spatial_stencil(collocation)
    um, pm = model.modes(stencil)
    w, v = model.time(t)
    eps_t = .00002
    dw = (model.time(t + eps_t)[0] - model.time(t - eps_t)[0]) / (2*eps_t)
    u = (um * w[:, None, :, None]).sum(-2)
    p = (pm * v[:, None, :]).sum(-1)
    ut = (um[:, 0] * dw[:, :, None]).sum(1)
    jac = (u[:, 1:4] - u[:, 4:]) / (2*h[:, None, None])
    pressure_grad = (p[:, 1:4] - p[:, 4:]) / (2*h[:, None])
    lap = ((u[:, 1:4] - u[:, :1]) + (u[:, 4:] - u[:, :1])).sum(1) / h[:, None]**2
    momentum = ut + (u[:, 0, :, None]*jac).sum(1) + pressure_grad - NU*lap
    div = jac.diagonal(dim1=1, dim2=2).sum(-1)
    return momentum, div


def fit(args):
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    rng = np.random.default_rng(args.seed)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    train, pde, _ = load_index_splits(DATA)
    wall = Wall.from_mesh(DATA.parent / "Aorta_ryzhov_01_refined_raw/aortaWall/aortaWall_4.15.vtk")
    profile = ContinuousInletProfile(DATA / "inlet/cont_param/transportProperties")
    table = profile.temporal_np
    speed = -np.interp(np.arange(409, 422)/100, table[:, 0], table[:, 1])
    model = SpatialPINN(speed, wall, args.width).to(args.device)

    train_ids = train["t4.10"].numpy()
    # Keep the same spatial holdout at all three observed frames.
    shuffled = rng.permutation(len(train_ids))
    fit_rows, dev_rows = shuffled[2048:], shuffled[:2048]
    anchors = []
    for t in TIMES:
        ids = train[f"t{t:.2f}"].numpy()
        assert np.array_equal(ids, train_ids)
        frame = pv.read(DATA / f"data_inner/field_{t:g}.vtp")
        assert points_hash(frame.points) == pde["cfd_points_sha256"]
        anchors.append(np.column_stack((frame["U"][ids], frame["p"][ids])))
    projected = wall.features(frame.points[train_ids])
    labels = np.stack(anchors, axis=1)
    native = DATA / "near_wall_c" / LABEL_FILE
    verify_file(native, LABEL_SHA256)
    with np.load(native) as archive:
        np.testing.assert_allclose(archive["times"], TIMES, atol=1e-7)
        wall_points = wall.features(archive["points"])
        wall_ids = archive["vertex_ids"]
        wall_labels = np.moveaxis(archive["U"], 0, 1)
    wall_perm = rng.permutation(len(wall_ids))
    wall_train, wall_dev = wall_perm[256:], wall_perm[:256]
    global_all = load_pde_points(DATA, pde)
    mask = np.load(DATA / "near_wall_c/global_valid_mask.npz")["valid"]
    global_ids = rng.choice(np.flatnonzero(mask), 36000, replace=False)
    layer_all = np.load(DATA / "near_wall_c/train_pool.npz")["points"]
    layer_ids = rng.choice(len(layer_all), 8192, replace=False)
    pde_geometry = wall.features(np.concatenate((global_all[global_ids], layer_all[layer_ids])))
    inlet = wall.features(pv.read(DATA/"inlet/inlet_sobol.vtp").points[::8])
    outlet = wall.features(np.concatenate([pv.read(DATA/f"outlet/outlet{i}_sobol.vtp").points[::10]
                                           for i in (1, 2)]))
    inlet_profile = -profile.factor * profile.shape(inlet[:, 0], inlet[:, 1])
    np.savez_compressed(out / "splits.npz", projected_train=train_ids[fit_rows],
                        projected_development=train_ids[dev_rows], native_train=wall_ids[wall_train],
                        native_development=wall_ids[wall_dev], global_collocation=global_ids,
                        layer_collocation=layer_ids)

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=args.device)

    x, y = tensor(projected[fit_rows]), tensor(labels[fit_rows])
    wx, wy = tensor(wall_points[wall_train]), tensor(wall_labels[wall_train])
    colloc, ix, ox, ishape = map(tensor, (pde_geometry, inlet, outlet, inlet_profile))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=1e-6)

    def rand(n, k):
        return torch.randint(n, (k,), device=args.device)

    def check(X, Y):
        um, pm = model.modes(tensor(X))
        ref = tensor(Y)
        u = ((um[:, :3] - ref[:, :, :3]).square().sum()/ref[:, :, :3].square().sum()).sqrt()
        return float(u)

    prep = time.perf_counter()-start
    with (out / "training.csv").open("w", newline="") as fp:
        log = csv.writer(fp)
        log.writerow(("step", "wall_s", "loss", "mom_mse", "div_mse", "dev_U", "dev_wall_U"))
        for step in range(1, args.steps+1):
            frac = step / args.steps
            lr = .000075 + .001425*.5*(1+math.cos(math.pi*frac))
            optimizer.param_groups[0]["lr"] = lr
            a, b = rand(len(x), 704), rand(len(wx), 192)
            ci, co = rand(len(ix), 64), rand(len(ox), 64)
            um, pm = model.modes(torch.cat((x[a], wx[b], ix[ci], ox[co])))
            scale = y.new_tensor([.28, .27, .52])
            data_loss = (((um[:704, :3]-y[a, :, :3])/scale)**2).mean()
            wall_loss = (((um[704:896, :3]-wy[b])/scale)**2).mean()
            p_loss = (pm[:704]-y[a, :, 3]).square().mean()
            bt = 4.1 + .1*torch.rand(64, device=args.device)
            bw, bp = model.time(bt)
            iu = (um[896:960]*bw[:, :, None]).sum(1)
            speed_at_t = ((bw[:, :3]*model.time.anchor_q).sum(1) + bw[:, 3]/8)
            inlet_loss = (iu[:, :2]**2).mean() + (iu[:, 2] - ishape[ci]*speed_at_t).square().mean()
            outlet_loss = ((pm[960:]*bp).sum(1)**2).mean()
            loss = data_loss + .65*wall_loss + .8*p_loss + 2*inlet_loss + outlet_loss
            weight = min(1., max(0., (frac-.09)/.16))
            m = d = loss.detach().new_zeros(())
            if weight:
                ids = torch.cat((rand(len(global_ids), 160), len(global_ids)+rand(len(layer_ids), 32)))
                # Mid-interval collocation avoids the finite-difference time
                # stencil crossing slope jumps in the tabulated inlet.
                t = 4.1 + (.001 + .998*torch.rand(len(ids), device=args.device)
                           + rand(10, len(ids))) * .01
                mom, div = physics(model, colloc[ids], t)
                m = mom.square().mean()
                d = div.square().mean()
                loss = loss + weight*(.00012*m + .00012*d)
            # The unobserved high modes initially favor the small, smooth correction.
            loss = loss + .0005*um[:, 3:].square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            if step == 1 or step % 500 == 0 or step == args.steps:
                with torch.no_grad():
                    dev = check(projected[dev_rows], labels[dev_rows])
                    wd = check(wall_points[wall_dev], wall_labels[wall_dev])
                row = (step, time.perf_counter()-start, float(loss.detach()), float(m.detach()), float(d.detach()), dev, wd)
                log.writerow(row)
                fp.flush()
                print(step, "known train-reserve U:", round(dev, 4), "wall:", round(wd, 4), flush=True)
                if not np.isfinite(row).all():
                    raise RuntimeError("Non-finite optimization or development metric")
    torch.save(dict(state=model.state_dict(), vertices=torch.from_numpy(wall.vertices),
                    normals=torch.from_numpy(wall.normals), width=args.width), out/"model.pt")
    (out/"fit.json").write_text(json.dumps(dict(steps=args.steps, seed=args.seed, width=args.width,
        known_times=TIMES, projected_fit=len(x), native_fit=len(wx), prep_seconds=prep,
        wall_seconds=time.perf_counter()-start, device=args.device, torch=torch.__version__,
        gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
        pde_sites_per_physics_step=192, final_known_dev_U=dev, final_native_dev_U=wd), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPO/"artifacts/efficient_pinn")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--steps", type=int, default=16000)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--seed", type=int, default=61831)
    args = parser.parse_args()
    if args.steps < 1 or args.width < 1:
        parser.error("steps and width must be positive")
    fit(args)
