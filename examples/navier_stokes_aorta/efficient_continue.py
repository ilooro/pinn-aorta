"""Small-batch continuation of the original 4D PINN from its 50,000-step checkpoint.

All predictions come from one FFNN. Training uses 26,664 pressure labels per anchor and
18,984 projected plus 7,680 native velocity labels per anchor. Momentum and divergence,
no-slip, prescribed inlet, zero outlet pressure and flux are evaluated at fresh times.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyvista as pv
import torch
from omegaconf import OmegaConf
from torch import nn

from multipinn.neural_network import FFNN
from .dataset_indices import load_index_splits, load_pde_points
from .efficient_pinn import NU
from .efficient_reduced import Wall, geometry
from .efficient_warm import ANCHORS, DATA, RAW, REPO, SOURCE, SOURCE_EPOCH, sha256, training_rows
from .inlet_profile import ContinuousInletProfile
from .utils import BoundarySampler
from .wall_velocity_data import FRAME_SIZE, LABEL_FILE, LABEL_SHA256, replacement_rows, verify_file


OUTPUT = REPO / "artifacts/efficient_continue"
SEED = 20261120


class Flow(nn.Module):
    def __init__(self, params, scales):
        super().__init__()
        self.net = FFNN(**params)
        for name, value in scales.items():
            self.register_buffer(name, value)

    def forward(self, points):
        return self.net((points-self.xmean)/self.xstd)*self.ystd + self.ymean


def load_model(checkpoint, device="cpu"):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["version"] != 1:
        raise ValueError("Unknown stochastic continuation format")
    model = Flow(payload["params"], payload["scales"])
    model.net.load_state_dict(payload["net"])
    return model.to(device).eval()


def xyzt(xyz, t):
    return torch.cat((xyz, t.reshape(-1, 1).expand(len(xyz), 1)), dim=1)


def stencil(x, h):
    dt = 0.00016
    step = torch.cat((h[:, None].expand(-1, 3), torch.full_like(h[:, None], dt)), dim=1)
    offset = torch.diag_embed(step)
    return torch.cat((x[:, None, :], x[:, None, :]+offset, x[:, None, :]-offset), dim=1)


def pde(fields, h):
    centre, plus, minus = fields[:, 0], fields[:, 1:5], fields[:, 5:9]
    jac = (plus[:, :3]-minus[:, :3])/(2*h[:, None, None])
    laplacian = ((plus[:, :3, :3]-centre[:, None, :3]) +
                 (minus[:, :3, :3]-centre[:, None, :3])).sum(1)/h[:, None]**2
    ut = (plus[:, 3, :3]-minus[:, 3, :3])/0.00032
    momentum = ut + (jac[:, :, :3] * centre[:, :3, None]).sum(1) + jac[:, :, 3] - NU*laplacian
    return momentum, jac[:, :, :3].diagonal(dim1=1, dim2=2).sum(1)


def train(steps, device, out):
    if steps < 1:
        raise ValueError("steps must be positive")
    out.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(SEED)
    cfg = OmegaConf.load(SOURCE/"used_config.yaml")
    params = dict(OmegaConf.to_container(cfg.model.params), input_dim=4, output_dim=4)
    scales = {}
    for prefix, path_key in (("x", "path_pnt_sc"), ("y", "path_val_sc")):
        scale = torch.load(DATA/"scalers"/Path(cfg.paths[path_key]).name, weights_only=True, map_location="cpu")
        scales[prefix+"mean"], scales[prefix+"std"] = scale["mean"], scale["std"]
    model = Flow(params, scales).to(device)
    source_file = SOURCE/"checkpoints"/f"{SOURCE_EPOCH}.pth"
    initial = torch.load(source_file, weights_only=False, map_location="cpu")
    model.net.load_state_dict(initial["model_state_dict"])
    if int(next(iter(initial["optimizer_state_dict"]["state"].values()))["step"]) != SOURCE_EPOCH+1:
        raise ValueError("Unexpected optimizer counter in warm start")
    del initial
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
    sx, _, frame, old_ids = training_rows({"mean": scales["xmean"], "std": scales["xstd"]})
    saved = torch.load(SOURCE/"train_error_points_initial.pth", weights_only=True, map_location="cpu")
    native_path = DATA/"near_wall_c"/LABEL_FILE
    verify_file(native_path, LABEL_SHA256)
    with np.load(native_path) as native:
        np.testing.assert_allclose(native["times"], ANCHORS, atol=1e-6, rtol=0)
        native_xyz = native["points"]
        native_ids = native["vertex_ids"]
        native_u = native["U"]
    replace = replacement_rows(saved["points"], saved["points"][:, 3].unique(sorted=True), len(native_ids))
    if not torch.equal(torch.bincount(frame), torch.full((3,), FRAME_SIZE)):
        raise ValueError("Unexpected projected label budget")
    keep = torch.ones(len(sx), dtype=torch.bool)
    keep[replace.reshape(-1)] = False
    for i, t in enumerate(ANCHORS):
        mesh = pv.read(DATA/"data_inner"/f"field_{t:g}.vtp")
        rows = old_ids[frame.numpy() == i]
        np.testing.assert_allclose(mesh.point_data["p"][rows], saved["values"][frame == i, 3].numpy(), atol=2e-6)
    native_xyzt = np.vstack([np.column_stack((native_xyz, np.full(len(native_xyz), t))) for t in ANCHORS])
    fit_u = tensor(np.vstack([sx[keep].numpy(), native_xyzt]))
    target_u = tensor(np.vstack([saved["values"][keep, :3].numpy(), native_u.reshape(-1, 3)]))
    fit_p, target_p = sx.to(device), saved["values"][:, 3].to(device)
    _, meta, _ = load_index_splits(DATA)
    global_pool = load_pde_points(DATA, meta)
    good = np.flatnonzero(np.load(DATA/"near_wall_c/global_valid_mask.npz")["valid"])
    layer_pool = np.load(DATA/"near_wall_c/train_pool.npz")["points"]
    bulk_ids = rng.choice(good, 24576, replace=False)
    layer_ids = rng.choice(len(layer_pool), 10000, replace=False)
    wallmesh = geometry(RAW/"aortaWall/aortaWall_4.15.vtk").clean().triangulate()
    wall = Wall(wallmesh.points, wallmesh.faces)
    loc = np.vstack([global_pool[bulk_ids], layer_pool[layer_ids]])
    ds = wall.depths(loc)
    clear = ds > 0.000020
    inlet_all = geometry(DATA/"inlet/inlet_sobol.vtp").points.copy()
    outlets = [geometry(DATA/"outlet"/f"outlet{i}_sobol.vtp").points.copy() for i in (1, 2)]
    for cap in [inlet_all, *outlets]:
        centre = cap.mean(0)
        _, _, axes = np.linalg.svd(cap[::32].astype(float)-centre, full_matrices=False)
        clear &= np.abs((loc-centre) @ axes[-1]) > 0.0001
    nbulk = int(clear[:len(bulk_ids)].sum())
    layer_ids = layer_ids[clear[len(bulk_ids):]]
    bulk_ids = bulk_ids[clear[:len(bulk_ids)]]
    loc, hs = tensor(loc[clear]), tensor(np.clip(ds[clear]*0.3, 0.000006, 0.00008))
    wall_ids = rng.choice(wallmesh.n_points, 40000, replace=False)
    wall_xyz = tensor(wallmesh.points[wall_ids])
    inlet_xyz, outlet_xyz = tensor(inlet_all), tensor(np.vstack(outlets))
    law = ContinuousInletProfile(DATA/"inlet/cont_param/transportProperties")
    inlet_shape = tensor(law.factor*law.shape(inlet_all[:, 0], inlet_all[:, 1]))
    temporal = tensor(law.temporal_np[:, 1])
    def speed(t):
        ix = torch.floor(t*100).long()
        a = t*100-ix
        return temporal[ix]*(1-a)+temporal[ix+1]*a

    # Area-weighted fixed quadrature. Sample multiple replicas to avoid optimizing
    # the velocity field at a single integration grid.
    qsize = 224
    flux_xyz, flux_normal, flux_areas = [], [], []
    for folder, name in [("outlet", "outlet1"), ("outlet", "outlet2")]+[("slices", f"slice{i}") for i in range(1, 5)]:
        sampler = BoundarySampler(str(DATA/folder/f"{name}_mesh.vtp"), torch.device("cpu"))
        pts, normals = sampler.sample(8*qsize)
        flux_xyz.append(pts.reshape(8, qsize, 3))
        flux_normal.append(normals.reshape(8, qsize, 3))
        flux_areas.append(float(sampler.total_area))
    flux_x = torch.stack(flux_xyz, dim=1).to(device)
    flux_n = torch.stack(flux_normal, dim=1).to(device)
    flux_a = tensor(flux_areas)
    np.savez_compressed(out/"sampling.npz", projected_pressure_ids=old_ids, projected_frame=frame.numpy(),
                        projected_velocity_ids=old_ids[keep.numpy()], velocity_frame=frame[keep].numpy(),
                        native_velocity_ids=native_ids, anchors=np.array(ANCHORS),
                        global_reserve=bulk_ids, layer_reserve=layer_ids, wall_ids=wall_ids,
                        flux_xyz=flux_x.cpu().numpy(), flux_normals=flux_n.cpu().numpy(), flux_areas=flux_areas)
    # Persist the actual PDE centre/time sequence, independent of GPU RNG version.
    n_global, n_wall = 128, 24
    global_draw = rng.integers(nbulk, size=(steps, n_global), dtype=np.int32)
    layer_draw = rng.integers(len(layer_ids), size=(steps, n_wall), dtype=np.int32)
    times = rng.uniform(4.1002, 4.1998, size=(steps, n_global+n_wall)).astype(np.float32)
    np.savez_compressed(out/"pde_draws.npz", global_row_in_reserve=global_draw, layer_row_in_reserve=layer_draw, times=times)
    draw = torch.as_tensor(np.concatenate((global_draw, nbulk+layer_draw), axis=1), device=device)
    times = tensor(times)
    sample = lambda count, n: torch.randint(count, (n,), device=device)
    random_t = lambda n: torch.rand(n, device=device)*0.1 + 4.1
    optimizer = torch.optim.Adam(model.parameters(), lr=1.1e-5, betas=(.95, .999))
    running = [p.detach().clone() for p in model.parameters()]
    params_for_avg = [p.detach() for p in model.parameters()]
    history, window = [], []
    prepared = perf_counter()
    for i in range(steps):
        optimizer.param_groups[0]["lr"] = 1.1e-5*(.35+.65*(1-i/steps))
        ri = draw[i].long()
        h = hs[ri]
        sc = stencil(xyzt(loc[ri], times[i]), h)
        iu, ip = sample(len(fit_u), 416), sample(len(fit_p), 224)
        inlet_id = sample(len(inlet_xyz), 96)
        ib = xyzt(inlet_xyz[inlet_id], random_t(96))
        wb = xyzt(wall_xyz[sample(len(wall_xyz), 192)], random_t(192))
        ob = xyzt(outlet_xyz[sample(len(outlet_xyz), 64)], random_t(64))
        x = [sc.flatten(0, 1), fit_u[iu], fit_p[ip], ib, wb, ob]
        flux_t = random_t(1)
        quadrature_id = (i//4) % 8
        if i % 4 == 0:
            x.append(xyzt(flux_x[quadrature_id].reshape(-1, 3), flux_t))
        f = model(torch.cat(x)).split([len(v) for v in x])
        mom, div = pde(f[0].reshape(len(ri), 9, 4), h)
        # Keep the native PDE layer a supplementary term as in C. The known
        # native velocity labels carry most of the new near-wall information.
        def eq_loss(mom, div):
            return 7e-5*mom.square().mean(0).sum() + 7e-4*div.square().mean()
        lpde = eq_loss(mom[:n_global], div[:n_global]) + .012*eq_loss(mom[n_global:], div[n_global:])
        lu = ((f[1][:, :3]-target_u[iu])/model.ystd[:3]).square().mean(0).sum()
        lp = ((f[2][:, 3]-target_p[ip])/model.ystd[3]).square().mean()
        inlet_target = torch.zeros_like(f[3][:, :3])
        inlet_target[:, 2] = speed(ib[:, 3])*inlet_shape[inlet_id]
        inlet_loss = ((f[3][:, :3]-inlet_target)/model.ystd[:3]).square().mean(0).sum()
        wall_loss = (f[4][:, :3]/model.ystd[:3]).square().mean(0).sum()
        outlet_loss = (f[5][:, 3]/model.ystd[3]).square().mean()
        loss = lpde + 2.5*lu + .8*lp + 2*inlet_loss + 4*wall_loss + .3*outlet_loss
        if i % 4 == 0:
            uq = f[6][:, :3].reshape(6, qsize, 3)
            flows = (uq*flux_n[quadrature_id]).sum(-1).mean(1)*flux_a
            target = -speed(flux_t)*law.area
            rq = torch.cat((flows[:2].sum().view(1), flows[2:]))-target
            loss = loss+4.*(rq/law.area).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.)
        optimizer.step()
        if (i+1) % 10 == 0:
            with torch.no_grad():
                torch._foreach_lerp_(running, params_for_avg, .06)
        window.append(torch.stack([loss, lpde, lu, lp, wall_loss]).detach())
        if (i+1) % 250 == 0 or i+1 == steps:
            values = torch.stack(window).mean(0).cpu().tolist()
            if not np.isfinite(values).all():
                raise FloatingPointError(f"nonfinite training terms at step {i+1}")
            window.clear()
            history.append([i+1, *values])
            print(f"{i+1}/{steps} objective {values[0]:.5g}, PDE {values[1]:.5g}, U {values[2]:.5g}, elapsed {perf_counter()-prepared:.1f}s", flush=True)
    if steps < 10:
        running = params_for_avg
    with torch.no_grad():
        for param, average in zip(model.parameters(), running):
            param.copy_(average)
    payload = dict(version=1, params=params, scales=scales, net={k:v.cpu() for k,v in model.net.state_dict().items()})
    checkpoint = out/"model.pt"
    torch.save(payload, checkpoint)
    saved_model = load_model(checkpoint, device)
    with torch.no_grad():
        reference = model(fit_p[:128])
        torch.testing.assert_close(saved_model(fit_p[:128]), reference, rtol=1e-6, atol=1e-7)
    report = dict(source=str(source_file), source_epoch=SOURCE_EPOCH, source_sha256=sha256(source_file), steps=steps,
                  source_plus_steps=SOURCE_EPOCH+steps, device=device, seed=SEED, u_projected_per_frame=18984,
                  p_projected_per_frame=26664, u_native_per_frame=7680, steps_history=history,
                  history_order=["step", "objective", "weighted_pde", "U_scaled_MSE_sum", "p_scaled_MSE", "wall_scaled_MSE_sum"],
                  optimizer="fresh Adam, linear LR 1.1e-5 to 3.85e-6, EMA .06 every 10 steps", derivative="central FD",
                  physics_per_step=[n_global, n_wall], global_pool=nbulk, wall_layer_pool=len(layer_ids),
                  data_preparation_seconds=prepared-started, training_and_save_seconds=perf_counter()-prepared,
                  end_to_end_seconds=perf_counter()-started, checkpoint_sha256=sha256(checkpoint))
    (out/"fit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ("steps_history", "history_order")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3600)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    train(args.steps, args.device, args.output)
