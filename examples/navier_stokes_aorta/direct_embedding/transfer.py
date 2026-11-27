"""Optional training-only distillation into a single pointwise MLP.

This program reads a hash-pinned neural teacher, its prescribed inlet signal and
the geometry of allowed observation sites. Only predictions made by the teacher
are used as targets. The resulting student's state has no teacher or snapshots.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..neural10_data import REPO, sha
from ..neural10_slabs import SlabFlow
from ..neural_pinn.field import load_model as load_teacher
from .field import build_model, load_model


TEACHER = REPO / "artifacts/neural_field_20261123/model.pt"
TEACHER_SHA = "a6038b6a62d9d6dbbd67c131d1ea63b93fa599fe7c6ff0df9d5b24722406f3c0"
SITE_FILES = (REPO / "artifacts/aorta_20261119/dense/spatial_ids.npz",
              REPO / "artifacts/neural10_20261120/extra_observations/spatial_ids.npz")
SITE_HASHES = ("9a4683526b4814d1c251f5b3514013e814547e760cc3b1ebb30443a4d59d1544",
               "7604158803fe79ae260ce8aab52090132a245697f5164fb20352a59f37c13736")


def time_weights(teacher, t):
    """Return separate temporal weights for velocity and pressure, shared by sites."""
    wu, wp = teacher.clock(t)
    n = teacher.config["slabs"]
    left, _, fraction = teacher.temporal.segment(t.double())
    phase = (fraction * n).clamp(0, n)
    # Triangular interpolation of the teacher's strictly interior jet knots.
    k = torch.arange(1, n, device=t.device)
    triangle = (1 - (phase[:, None] - k).abs()).clamp_min(0)
    jet = (left[:, :-1, None] * triangle[:, None, :]).flatten(1).to(wu)
    return torch.cat((wu, jet), 1), torch.cat((wp, jet), 1)


@torch.no_grad()
def spatial_factors(teacher, xyz, distance, batch, save_stencil=False):
    """Factor the teacher's ungated trajectory exactly once per location."""
    factors, depths, indices, weights = [], [], [], []
    for start in range(0, len(xyz), batch):
        sl = slice(start, start + batch)
        f = SlabFlow.encode(teacher, xyz[sl], None if distance is None else distance[sl])
        base = teacher.anchor_modes(f)
        ci = teacher.node_lookup[f["ci"].long()]
        jet = teacher._combine(teacher.modes_table(), ci, f["cw"]) * f["envelope"][:, None, None]
        factors.append(torch.cat((base, jet), 1))
        depths.append(f["depth"])
        if save_stencil:
            indices.append(f["idx"])
            weights.append(f["w"])
    stencil = dict(idx=torch.cat(indices), w=torch.cat(weights)) if save_stencil else {}
    return torch.cat(factors), torch.cat(depths), stencil


def trajectories(factors, wu, wp):
    u = torch.einsum("nkc,tk->ntc", factors[:, :, :3], wu)
    p = factors[:, :, 3] @ wp.T
    return torch.cat((u, p[:, :, None]), 2)


def knot_locations(net):
    shape = net.grid.shape
    active = torch.nonzero(net.lookup, as_tuple=True)[0]
    # Row order of the compact embedding is explicit, never assumed.
    active = active[torch.argsort(net.lookup[active])]
    ijk = torch.stack(torch.unravel_index(active, shape), 1)
    return ijk.to(net.grid.origin) * net.grid.spacing + net.grid.origin


def sample_sites(n, seed, device):
    rng = np.random.default_rng(seed)
    xyz, depth = [], []
    for i, file in enumerate(SITE_FILES):
        if sha(file) != SITE_HASHES[i]:
            raise ValueError(f"Observation site geometry fingerprint mismatch: {file}")
        with np.load(file, allow_pickle=False) as data:
            coords = data["xyz"]
            ids = rng.choice(len(coords), size=n//2 + (n%2 if i == 0 else 0), replace=False)
            xyz.append(coords[ids])
            depth.append(data["distance_m"][ids])
    return (torch.as_tensor(np.concatenate(xyz), device=device, dtype=torch.float32),
            torch.as_tensor(np.concatenate(depth), device=device, dtype=torch.float32).reshape(-1))


@torch.no_grad()
def initialize_codes(net, teacher, args):
    xyz = knot_locations(net)
    device = xyz.device
    knots, _, f = spatial_factors(teacher, xyz, None, args.geometry_batch, True)
    times = torch.linspace(4.10, 4.20, 49, device=device, dtype=torch.float64)
    wu, wp = (w.float() for w in time_weights(teacher, times))
    sample = torch.randperm(len(xyz), device=device)[:min(32768, len(xyz))]
    pilot = trajectories(knots[sample], wu, wp)
    scale = pilot.std(dim=(0, 1)).clamp_min(1e-4)
    pilot = (pilot / scale).flatten(1)
    mean = pilot.mean(0)
    pilot -= mean
    values, vectors = torch.linalg.eigh((pilot.T @ pilot) / len(pilot))
    rank = min(args.rank, len(values))
    # Prevent near-null components from dominating interpolation/commissioning.
    basis = vectors[:, -rank:] / values[-rank:].clamp_min(.0001).sqrt()
    codes = torch.empty(len(xyz), rank, device=device)
    for start in range(0, len(xyz), 4096):
        sl = slice(start, start + 4096)
        curve = (trajectories(knots[sl], wu, wp) / scale).flatten(1)
        codes[sl] = (curve - mean) @ basis
    net.embedding.weight[1:, :rank].copy_(codes)
    # Richardson iteration for B*c=z, with precisely the basis used at inference.
    # Clip the correction only where the compact support touches the padded box.
    for _ in range(args.deblur):
        interpolated = interpolate_chunks(net, f)[:, :rank]
        delta = (codes - interpolated).clamp(-4, 4)
        net.embedding.weight[1:, :rank].add_(delta, alpha=.9)
    del knots
    return dict(retained_standardized_variance=float(values[-rank:].sum()/values.sum()),
                samples=len(pilot), rank=rank, scale=scale.tolist())


@torch.no_grad()
def interpolate_chunks(net, features):
    n = len(features["idx"])
    return torch.cat([net.interpolate({k: v[i:i+4096] for k, v in features.items()})
                      for i in range(0, n, 4096)])


def source_prediction(spatial, wu, wp):
    u = torch.bmm(wu[:, None], spatial[:, :, :3]).squeeze(1)
    p = (wp * spatial[:, :, 3]).sum(1, keepdim=True)
    return torch.cat((u, p), 1)


def save_model(net, args, history, pca, started, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    torch.save(dict(kind="direct_embedding", config=net.config, state=net.state_dict()), tmp)
    tmp.replace(path)
    info = dict(model_sha256=sha(path), source=str(TEACHER), source_sha256=TEACHER_SHA,
                source_type="Three-frame physics-trained three-branch neural teacher",
                permitted_observation_frames=[410,415,420], opened_cfd_fields=[],
                geometry_files=[str(p) for p in SITE_FILES], geometry_sha256=SITE_HASHES,
                geometry_keys=["xyz", "distance_m"],
                run_config=vars(args), elapsed_s=perf_counter()-started, pca=pca, history=history,
                stage="Teacher transfer only; refine with allowed observations and PDE before scoring.")
    path.with_name("freeze.json").write_text(json.dumps(info, indent=2, default=str), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="New output directory")
    p.add_argument("--source", type=Path, help="Continue from an already frozen direct checkpoint")
    p.add_argument("--device", default="cuda")
    p.add_argument("--rank", type=int, default=24)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--features", choices=["plain","forcing"], default="forcing")
    p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--sites", type=int, default=180000)
    p.add_argument("--geometry-batch", type=int, default=1024)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--steps", type=int, default=3000, help="Budget with frozen embedding")
    p.add_argument("--joint", type=int, default=250, help="Additional steps training both embedding and decoder")
    p.add_argument("--lr", type=float, default=.001)
    p.add_argument("--embedding-lr", type=float, default=.0005)
    p.add_argument("--deblur", type=int, default=4)
    args = p.parse_args()
    if (args.out/"model.pt").exists():
        raise FileExistsError(f"Use an unused output directory: {args.out}")
    if min(args.steps, args.joint, args.deblur) < 0 or min(args.batch, args.geometry_batch) < 1 or args.sites < 16:
        raise ValueError("Invalid training budget")
    if sha(TEACHER) != TEACHER_SHA:
        raise ValueError("Teacher fingerprint mismatch")
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    device = torch.device(args.device)
    teacher = load_teacher(TEACHER, device)
    started = perf_counter()
    history = []
    if args.source is not None:
        parent_meta = json.loads(args.source.with_name("freeze.json").read_text(encoding="utf8"))
        digest = sha(args.source)
        if parent_meta.get("model_sha256") != digest or parent_meta.get("source_sha256") != TEACHER_SHA:
            raise ValueError("Continuation requires a frozen student of the same verified teacher.")
        net = load_model(args.source, device)
        pca = dict(continued_from_sha256=digest)
    else:
        net = build_model(args.rank, args.width, args.seed, args.features, args.depth).to(device)
        if not torch.equal(teacher.lookup, net.lookup):
            raise ValueError("Teacher and student have different compact node order")
        pca = initialize_codes(net, teacher, args)
    if not torch.equal(net.lookup, teacher.lookup):
        raise ValueError("Teacher and student require the same compact grid layout")
    print("Embedding ready", pca, flush=True)
    xyz, distance = sample_sites(args.sites, args.seed, device)
    # Use the same mesh-derived distance that autonomous inference computes.
    modes, depth, f = spatial_factors(teacher, xyz, None, args.geometry_batch, True)
    pca["geometry_vs_archived_depth_max_m"] = float((depth - distance).abs().max())
    gate = torch.tanh(depth / net.config["wall_width_m"])
    latent = interpolate_chunks(net, f)
    t = torch.linspace(4.10, 4.20, 481, dtype=torch.float64, device=device)
    wu, wp = (w.float() for w in time_weights(teacher, t))
    # Cache student forcing features as well. Their values depend only on t.
    with torch.no_grad():
        forcing = [((t - 4.15)*20).float()[:, None]]
        if net.config["features"] == "forcing":
            u_time, p_time = net.temporal(t)
            forcing.extend([u_time[:, 1:].float(), p_time[:, 1:].float()])
        time_input = torch.cat(forcing, 1)
        near = torch.exp(-depth / net.config["wall_width_m"])
    # Held-out synthetic sites: diagnostics of model transfer, never CFD evaluation.
    nval = min(len(modes)//8, 8192)
    shuffle = torch.randperm(len(modes), device=device)
    valid, train = shuffle[:nval], shuffle[nval:]
    del teacher

    def predict(rows, time_ids, joint):
        z = net.interpolate({k:v[rows] for k,v in f.items()}) if joint else latent[rows]
        ti = time_input[time_ids]
        inputs = torch.cat((z, ti[:, :1], near[rows, None], ti[:, 1:]), 1)
        return net.decoder(inputs) * net.output_scale

    def predicted_and_target(rows, time_ids, joint):
        target = source_prediction(modes[rows], wu[time_ids], wp[time_ids])
        return predict(rows, time_ids, joint), target

    with torch.no_grad():
        rows = valid[:min(len(valid), 32)]
        time_ids = torch.arange(len(rows), device=device) % len(t)
        torch.testing.assert_close(predict(rows, time_ids, False),
                                   net.decode_latent(latent[rows], depth[rows], t[time_ids]))

    for joint, steps in ((False, args.steps), (True, args.joint)):
        groups = [dict(params=net.decoder.parameters(), lr=args.lr*(.35 if joint else 1))]
        if joint:
            groups.append(dict(params=net.embedding.parameters(), lr=args.embedding_lr))
        optimizer = torch.optim.Adam(groups)
        for step in range(1, steps + 1):
            rows = train[torch.randint(len(train), (args.batch,), device=device)]
            ti = torch.randint(len(t), (args.batch,), device=device)
            pred, target = predicted_and_target(rows, ti, joint)
            error = (pred - target) / net.output_scale
            loss = (error[:, :3].square() * gate[rows, None].clamp_min(.15).square()).mean()
            loss = loss + error[:, 3].square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if step in {1, steps} or step % 500 == 0:
                with torch.no_grad():
                    time_ids = torch.arange(len(valid), device=device) % len(t)
                    pred, target = predicted_and_target(valid, time_ids, joint)
                    g = gate[valid,None]
                    uerr = ((pred[:,:3]-target[:,:3])*g).norm() / (target[:,:3]*g).norm()
                    perr = (pred[:,3]-target[:,3]).norm() / target[:,3].norm()
                    row = dict(stage="joint" if joint else "decoder", step=step,
                               teacher_u_percent=100*float(uerr), teacher_p_percent=100*float(perr))
                    history.append(row)
                    print(row, flush=True)
    save_model(net,args,history,pca,started,args.out/"model.pt")


if __name__ == "__main__":
    main()
