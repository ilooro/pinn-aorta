"""Fit a single vessel-wide time correction on the network's momentum and continuity residuals."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
import torch

from ..neural10_data import REPO, sha, verify, write_json
from ..neural10_model import CubicGrid, load_model as load_anchors
from ..neural10_slabs import operator
from ..neural_mlp_jet_train import normalized_positions, physics_terms
from .field import GlobalFlow

PACK = REPO / 'artifacts/simplified_20261201/geometry'
STENCILS_SHA = 'c92d8efe3c77d7fc225c98abb66440d0614695a2bbd35b8a9bb19d39599728f5'


def tensor(a, device):
    return torch.as_tensor(a, dtype=torch.float32, device=device)


def collocation(rng, count, jet_fraction, pack):
    path = pack / "stencils.npz"
    verify(path, STENCILS_SHA)
    jet_count = round(count*jet_fraction)
    rows = []
    with np.load(path, allow_pickle=False) as bank:
        for name, quota in (("jet", jet_count), ("whole", count-jet_count)):
            h = bank[name+"_h"]
            ix = rng.choice(len(h), quota, replace=False)
            rows.append(np.column_stack((bank[name+"_xyz"][ix], h[ix])))
    rows = np.unique(np.concatenate(rows), axis=0)
    return rows[:, :3].copy(), rows[:, 3].copy()


def active_nodes(grid, xyz, h, inlet):
    points = [xyz, inlet]
    for axis in range(3):
        delta = np.zeros_like(xyz)
        delta[:, axis] = h
        points.extend((xyz+delta, xyz-delta))
    touched = np.zeros(grid.size, dtype=bool)
    for part in points:
        for chunk in np.array_split(part, 1+len(part)//2048):
            indices, _ = grid(torch.from_numpy(chunk))
            touched[indices.numpy()] = True
    return torch.from_numpy(np.flatnonzero(touched))


@torch.no_grad()
def encode(model, xyz, device):
    idx, uv, pr, anchor = [], [], [], []
    for chunk in np.array_split(xyz, 1+len(xyz)//1024):
        f = model.encode(tensor(chunk, device))
        anchors = model.anchor_modes(f)
        gate = torch.tanh(f["depth"]/.00045)
        pg = f["pressure_gate"]
        anchors[:, :, :3] *= gate[:, None, None]
        anchors[:, :, 3] *= pg[:, None]
        anchor.append(anchors.cpu().numpy())
        window = f["cw"] * f["envelope"][:, None]
        uv.append((window * gate[:, None]).cpu().numpy())
        pr.append((window * pg[:, None]).cpu().numpy())
        idx.append((model.node_lookup[f["ci"].long()] - 1).cpu().numpy())
    indices = np.concatenate(idx).ravel()
    if indices.min() < 0:
        raise ValueError("Unregistered training spline support")
    ptr = np.arange(0, len(indices)+1, 64, dtype="i4")
    def matrix(values):
        return sparse.csr_matrix((np.concatenate(values).ravel(), indices, ptr), shape=(len(xyz), len(model.active)))
    return matrix(uv), matrix(pr), np.concatenate(anchor)


def operators(model, xyz, h, device):
    u0, _, y0 = encode(model, xyz, device)
    gu, gp, grads = [], [], []
    lap = sparse.csr_matrix(u0.shape, dtype="f4")
    lap0 = np.zeros_like(y0[:, :, :3])
    inv = sparse.diags(.5/h)
    for axis in range(3):
        shift = np.zeros_like(xyz)
        shift[:, axis] = h
        up, pp, yp = encode(model, xyz+shift, device)
        um, pm, ym = encode(model, xyz-shift, device)
        gu.append(operator(inv@(up-um), device))
        gp.append(operator(inv@(pp-pm), device))
        grads.append((yp-ym)/(2*h[:, None, None]))
        lap += sparse.diags(1/h**2)@((up-u0)+(um-u0))
        lap0 += ((yp-y0)+(ym-y0))[:, :, :3]/h[:, None, None]**2
    with torch.no_grad():
        depth = torch.cat([model.depth(tensor(c, device)) for c in np.array_split(xyz, 1+len(xyz)//1024)])
    return (operator(u0, device), gu, gp, operator(lap, device), tensor(y0, device),
            tensor(np.stack(grads, axis=1), device), tensor(lap0, device), (depth/.00065).clamp(.025, 1))


def run(a):
    tic = perf_counter()
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    manifest = json.loads((a.data/"manifest.json").read_text())
    if manifest["frames"] != [410, 415, 420]:
        raise ValueError("Unexpected observation frames")
    for name in ("geometry.npz", "outlet_gate.json"):
        verify(a.data/name, manifest["sha256"][name])
    base = load_anchors(a.anchors)
    data_sha = sha(a.data/"manifest.json")
    if base.config.get("noisy_manifest_sha256") != data_sha:
        raise ValueError("Anchor fit and observation bundle differ")
    with np.load(a.data/"geometry.npz") as geom:
        inlet = geom["inlet_xyz"]
        profile = geom["inlet_shape"].reshape(-1)
    select = rng.choice(len(inlet), min(768, len(inlet)), replace=False)
    inlet, profile = inlet[select], tensor(profile[select], a.device)
    xyz, h = collocation(rng, a.sites, a.jet_fraction, a.geometry)
    origin = base.grid.origin.numpy()-2*a.spacing
    shape = np.ceil((base.grid.origin.numpy()+np.asarray(base.grid.shape)*base.grid.spacing-origin)/a.spacing).astype(int)+4
    grid = CubicGrid(origin, shape, a.spacing)
    active = active_nodes(grid, xyz, h, inlet)
    k = a.slabs
    cfg = dict(base.config, coarse_origin=origin.tolist(), coarse_shape=shape.tolist(),
               coarse_spacing=a.spacing, slabs=k, regional_floor=a.regional_floor, width=80, latent_size=20,
               factor_decoder=a.factor_decoder, coordinates_only=a.coordinates_only,
               cap=json.loads((a.data/"outlet_gate.json").read_text()))
    scale = torch.tensor([.08, .08, .12, .015]).repeat((k-1)*2, 1)
    if a.use_slopes:
        if base.config.get("harmonics") != 2:
            raise ValueError("Expected a two-mode Hermite fit")
        cfg["background_grid"] = dict(origin=base.config["coarse_origin"],
                                      shape=base.config["coarse_shape"], spacing=base.config["coarse_spacing"])
    model = GlobalFlow(cfg, base.state_dict(), active, normalized_positions(active.numpy(), shape), scale)
    model.coefficients.data.copy_(base.coefficients)
    if a.use_slopes:
        model.background_weights.copy_(base.bubbles.detach())
    del base
    model.to(a.device).train()
    opt = torch.optim.Adam(model.jet_mlp.parameters(), lr=a.lr)
    decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr*.15)
    recipe = {key:str(value) if isinstance(value, Path) else value for key,value in vars(a).items()}
    write_json(out/"config.json", dict(options=recipe, manifest_sha256=data_sha, anchors_sha256=sha(a.anchors),
               stencils_sha256=STENCILS_SHA,
               nu=3.365e-6, nodes=len(active), train_frames=manifest["frames"]))
    ops = operators(model, xyz, h, a.device)
    ib, _, ia = encode(model, inlet, a.device)
    ib = operator(ib, a.device)
    ia = tensor(ia[:, :, :3], a.device)
    from ..noisy_anchors.weak import build_averages
    weak = (build_averages(xyz, ops[-1], a.weak_radius, min(len(xyz), 4096), 64,
                           a.seed, out, a.device, False, 0.) if a.weak_radius else None)
    logs, all_times = [], []
    for step in range(a.steps):
        seg = step % 2
        lo = (410+5*seg)/100
        if (step//2) % a.exact_period == 0:
            times = (410+5*seg+np.arange(6))/100
        else:
            times = lo+(np.arange(a.samples)+rng.random(a.samples))*.05/a.samples
        all_times.append(times)
        t = torch.as_tensor(times, device=a.device, dtype=torch.float64)
        m, d, reg = physics_terms(model, ops, seg, .5, times=t, smoothing=weak,
                                  strong_fraction=.2 if weak is not None else 1.)
        wu = model.clock(t)[0].float()
        pos = ((t-lo)*k/.05).clamp(0,k)
        left = pos.floor().long().clamp(0,k-1)
        phase = (pos-left).float()[None, :, None]
        codes = model.jet_mlp()[:, seg*(k-1):(seg+1)*(k-1), :3]
        padded = torch.nn.functional.pad(codes, (0,0,1,1))
        velocity = ib(torch.lerp(padded[:, left], padded[:, left+1], phase))
        velocity = velocity + torch.einsum("nac,ta->ntc", ia, wu)
        velocity[:, :, 2] -= profile[:, None] * model.temporal.signal(t)[0].float()
        bc = (velocity/.045).square().mean()
        loss = m+.8*d+.005*reg+.12*bc
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite physics objective")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        decay.step()
        if step == 0 or (step+1)%100 == 0 or step+1 == a.steps:
            logs.append(dict(step=step+1, momentum=m.item(), continuity=d.item(), inlet=bc.item(),
                             elapsed_s=perf_counter()-tic))
            print(logs[-1], flush=True)
    torch.save(dict(kind="global_anchor_pinn", config=cfg, state=model.cpu().state_dict()), out/"model.tmp")
    (out/"model.tmp").replace(out/"model.pt")
    np.savez_compressed(out/"collocation.npz", xyz=xyz, h=h, time_s=np.concatenate(all_times), time_counts=np.array([len(t) for t in all_times]), inlet=inlet)
    write_json(out/"history.json", logs)
    write_json(out/"freeze.json", dict(model_sha256=sha(out/"model.pt"), config_sha256=sha(out/"config.json"),
               manifest_sha256=data_sha, elapsed_s=perf_counter()-tic))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("anchors", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--samples", type=int, default=6)
    p.add_argument("--exact-period", type=int, default=3)
    p.add_argument("--steps", type=int, default=1400)
    p.add_argument("--jet-fraction", type=float, default=.5)
    p.add_argument("--sites", type=int, default=48000)
    p.add_argument("--slabs", type=int, default=6)
    p.add_argument("--use-slopes", action="store_true", help="Ablation with fitted endpoint momentum slopes")
    p.add_argument("--regional-floor", type=float, help="Ablation with an axial envelope on the temporal correction")
    p.add_argument("--weak-radius", type=float, default=0.)
    p.add_argument("--spacing", type=float, default=.00135)
    p.add_argument("--lr", type=float, default=.004)
    heads = p.add_mutually_exclusive_group()
    heads.add_argument("--factor-decoder", action="store_true")
    heads.add_argument("--coordinates-only", action="store_true", help="Ablation without trained node codes")
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--geometry", type=Path, default=PACK)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    if a.sites < 2 or a.steps < 2 or a.slabs < 2 or a.spacing <= 0:
        p.error("Invalid grid or training budget")
    run(a)
