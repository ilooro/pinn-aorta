"""Train the complete coordinate network against physical Navier–Stokes, BCs and permitted anchors."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .inlet_profile import read_transport_properties
from .neural10_data import DEFAULT, FRAMES, ROOT, SOURCE, load, read_json, sha, write_json
from .paths import resolve_source


NU = 3.365e-6
DT = .00015
HERE = Path(__file__).resolve().parent
INLET = ROOT / "data/Aorta_ryzhov_01_refined/inlet/cont_param/transportProperties"


def closed_times(rng, count):
    """Uniform physical times plus one full output-time lattice in each sufficiently large batch."""
    times = rng.uniform(4.10, 4.20, count)
    n = min(count, max(11, count // 8))
    ticks = np.arange(410, 421)
    times[:n] = np.resize(rng.permutation(ticks), n) / 100.
    return rng.permutation(times).astype("f4")


def pools(geometry, ids, depth, args):
    rng = np.random.default_rng(args.seed)
    out = {}
    for kind, size in (("bulk", args.bulk_sites), ("layer", args.layer_sites)):
        population = np.flatnonzero(geometry[kind + "_valid"])
        n_val = min(256, len(population) // 10)
        selected = rng.choice(population, size=size + n_val, replace=False)
        out[kind] = selected[:size]
        out["check_" + kind] = selected[size:]
    for kind in ["inlet", "outlet", "wall"]:
        pop = len(geometry[kind + "_xyz"])
        selected = rng.choice(pop, size=min(2304, pop), replace=False)
        out[kind], out["check_" + kind] = selected[:-256], selected[-256:]
    n_obs = min(args.obs_sites, len(ids))
    idx = rng.choice(len(ids), size=n_obs, replace=False)
    out["obs_row"], out["obs_id"] = idx, ids[idx]
    out["obs_depth_m"] = depth[idx]
    return out


def tensor(a, device):
    return torch.as_tensor(np.ascontiguousarray(a), device=device, dtype=torch.float32)


def encode(model, xyz, device):
    pieces = []
    for start in range(0, len(xyz), 2048):
        with torch.no_grad():
            pieces.append(model.encode(tensor(xyz[start:start+2048], device)))
    return {k: torch.cat([b[k] for b in pieces]) for k in pieces[0]}


def select(cache, indices):
    return {k: v[indices] for k, v in cache.items()}


def build_cache(model, geom, xyz, values, draw, device):
    cache = {}
    for prefix in ("", "check_"):
        pts, hs = [], []
        for kind in ("bulk", "layer"):
            idx = draw[prefix + kind]
            pts.append(geom[kind + "_xyz"][idx])
            hs.append(geom[kind + "_h_m"][idx])
        center = np.concatenate(pts)
        h = np.concatenate(hs)
        shifts = h[:, None, None] * np.eye(3, dtype="f4")[None]
        stencil = np.concatenate([center[:, None], center[:, None] + shifts,
                                  center[:, None] - shifts], axis=1)
        flat = encode(model, stencil.reshape(-1, 3), device)
        cache[prefix + "physics"] = {k: v.reshape(len(h), 7, *v.shape[1:]) for k, v in flat.items()}
        cache[prefix + "h"] = tensor(h, device)
        for kind in ("inlet", "outlet", "wall"):
            idx = draw[prefix + kind]
            cache[prefix + kind] = encode(model, geom[kind + "_xyz"][idx], device)
        cache[prefix + "inlet_shape"] = tensor(geom["inlet_shape"][draw[prefix + "inlet"]], device)
    idx = draw["obs_row"]
    cache["obs"] = encode(model, xyz[idx], device)
    cache["target"] = tensor(values[idx], device)
    return cache


def physics(model, encoded, h, t):
    """Differentiable spatial differences on geometry-verified physical stencils."""
    n = len(h)
    flat = {k: v.flatten(0, 1) for k, v in encoded.items()}
    pred = model.decode(flat, t.repeat_interleave(7)).reshape(n, 7, 4)
    center = {k: v[:, 0] for k, v in encoded.items()}
    lower = torch.clamp(t - DT, min=4.10)
    upper = torch.clamp(t + DT, max=4.20)
    vel_t = (model.decode(center, upper)[:, :3] - model.decode(center, lower)[:, :3]) / (upper-lower)[:, None]
    # Double precision avoids additional roundoff in cancellation after the field evaluation.
    pred = pred.to(torch.float64)
    u = pred[..., :3]
    jac = (pred[:, 1:4] - pred[:, 4:]) / (2*h[:, None, None])
    lap = ((u[:, 1:4]-u[:, :1]) + (u[:, 4:]-u[:, :1])).sum(1) / h[:, None].square()
    momentum = vel_t + (u[:, 0, :, None] * jac[:, :, :3]).sum(1) + jac[:, :, 3] - NU * lap
    divergence = jac[:, :, :3].diagonal(dim1=1, dim2=2).sum(1)
    return momentum.float(), divergence.float()


def run_batch(model, cache, args, frames, table, draw, step, validation=False):
    rng = np.random.default_rng(np.random.SeedSequence((args.seed, step, int(validation)+1)))
    device = cache["h"].device
    prefix = "check_" if validation else ""
    n_bulk = len(draw[prefix + "bulk"])
    n_layer = len(draw[prefix + "layer"])
    def indices(high, count, offset=0):
        return torch.as_tensor(rng.integers(high, size=count) + offset, device=device)
    def timestamps(n):
        return tensor(closed_times(rng, n), device)
    def robust(x):
        return (2 * (torch.sqrt(1 + x.square()) - 1)).mean()
    b = args.batch
    nl = max(1, min(b-1, round(b * args.layer_fraction)))
    phys_id = torch.cat([indices(n_bulk, b-nl), indices(n_layer, nl, n_bulk)])
    t = timestamps(b)
    m, d = physics(model, select(cache[prefix+"physics"], phys_id), cache[prefix+"h"][phys_id], t)
    n = b - nl
    mom = robust(m[:n]/12) + args.layer_physics * robust(m[n:]/60)
    div = robust(d[:n]/32) + args.layer_physics * robust(d[n:]/85)
    obs_id = indices(len(cache["target"]), args.observations)
    f = indices(len(frames), len(obs_id))
    ts = tensor(np.asarray(frames)/100., device)[f]
    uvp = model.decode(select(cache["obs"], obs_id), ts)
    delta = uvp - cache["target"][obs_id, f]
    obs = (delta[:, :3]/.22).square().mean() + (delta[:, 3]/.65).square().mean()
    bc = {}
    for kind in ("inlet", "outlet", "wall"):
        src = cache[prefix + kind]
        ix = indices(len(draw[prefix + kind]), args.boundary)
        times = closed_times(rng, len(ix))
        out = model.decode(select(src, ix), tensor(times, device))
        if kind == "inlet":
            inflow = cache[prefix + "inlet_shape"][ix] * tensor(np.interp(times, table[:, 0], table[:, 1]), device)
            velocity = out[:, :3] - torch.stack((inflow*0, inflow*0, inflow), dim=1)
            bc[kind] = velocity.square().mean()
        elif kind == "outlet":
            bc[kind] = out[:, 3].square().mean()
        else:
            bc[kind] = out[:, :3].square().mean()
    bcloss = (bc["inlet"] + bc["wall"])/.22**2 + bc["outlet"]/.65**2
    loss = args.observation_weight*obs + args.bc_weight*bcloss + args.physics*(mom + args.div_weight*div)
    return loss, dict(loss=loss, observation=obs, bc=bcloss, mom=mom, div=div,
                      mom_bulk_rms=m[:n].square().mean().sqrt(), mom_layer_rms=m[n:].square().mean().sqrt(),
                      div_bulk_rms=d[:n].square().mean().sqrt(), div_layer_rms=d[n:].square().mean().sqrt(),
                      inlet_u_rms=bc["inlet"].sqrt(), wall_u_rms=bc["wall"].sqrt(),
                      outlet_p_rms=bc["outlet"].sqrt())


def config(args, frames):
    params = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
              if k not in ("device", "resume", "until", "output", "log_every")}
    return dict(arguments=params, frame_ids=list(frames), data_sha256=sha(args.data),
                sources={name: sha(resolve_source(HERE / name)) for name in
                         ("neural10_model.py", "neural10_time.py", "neural10_train.py", "neural10_data.py")},
                initialization="Spatial basis regression on permitted observations only; temporal modes from independent inlet law",
                nu_m2_s=NU, max_temporal_difference_offset_s=DT,
                momentum_scales_m_s2=[12, 60], divergence_scales_per_s=[32, 85],
                sampling="PCG64 SeedSequence(seed, absolute_step, 1); geometry indices in split.npz; independent uniform time plus knots",
                validation="Separate spatial collocation/BC pool and seed sequence; observation diagnostic sampled from training pool",
                pressure="supplied kinematic p, both exits zero, no recentering",
                source_geometry_seed=read_json(SOURCE/"data/split.json")["seed"])


def train(args):
    from .neural10_model import build_model, load_model
    start = time.perf_counter()
    device = torch.device(args.device)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.batch < 11 or min(args.boundary, args.observations, args.bulk_sites, args.layer_sites, args.obs_sites,
                             args.log_every, args.until) < 1 or not 0 < args.layer_fraction < 1:
        raise ValueError("Invalid batch, pool dimensions or budget")
    xyz, values, depth, ids, geom, frames = load(args.data)
    table = read_transport_properties(INLET)[0]
    cfg = config(args, frames)
    root = args.output
    root.mkdir(parents=True, exist_ok=args.resume)
    state = None
    if args.resume:
        if read_json(root/"config.json") != cfg:
            raise ValueError("Resume configuration does not match saved configuration")
        state = torch.load(root/"resume.pt", map_location="cpu", weights_only=True)
        if state["step"] > args.until:
            raise ValueError("Target step precedes checkpoint")
        model = load_model(root/state["checkpoint"], device=str(device))
    else:
        write_json(root/"config.json", cfg)
        model = build_model(xyz, values, depth, geom["wall_vertices"], geom["wall_faces"],
                            frames, table, spacing=args.spacing, coarse_spacing=args.coarse_spacing,
                            fit_steps=args.fit_steps, velocity=args.velocity, pressure=args.pressure)
        model.to(device)
    draw = pools(geom, ids, depth, args)
    if not args.resume:
        np.savez_compressed(root/"split.npz", **draw)
    else:
        with np.load(root/"split.npz") as existing:
            if not all(np.array_equal(existing[k], v) for k, v in draw.items()):
                raise ValueError("Different spatial split on resume")
    model.train()
    cache = build_cache(model, geom, xyz, values, draw, device)
    optimizer = torch.optim.Adam([dict(params=[model.coefficients], lr=args.lr),
                                  dict(params=[model.bubbles], lr=args.bubble_lr)])
    first, prior = 0, 0.
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
        first, prior = state["step"], state["training_s"]
    ready = time.perf_counter()
    def metrics(stats):
        return {k: float(v.detach().cpu()) for k, v in stats.items()}
    def audit():
        with torch.no_grad():
            return metrics(run_batch(model, cache, args, frames, table, draw, 0, validation=True)[1])
    if first == 0:
        write_json(root/"initial_audit.json", dict(metrics=audit(), setup_s=ready-start,
                                                   trainable_parameters=sum(p.numel() for p in model.parameters()
                                                                            if p.requires_grad)))
    print(f"Ready at step {first}, setup {ready-start:.1f} s", flush=True)
    for step in range(first+1, args.until+1):
        optimizer.zero_grad(set_to_none=True)
        loss, stats = run_batch(model, cache, args, frames, table, draw, step)
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite loss at step {step}")
        loss.backward()
        optimizer.step()
        if step % args.log_every == 0 or step == args.until:
            record = {"step":step, "training_s":prior+time.perf_counter()-ready,
                      "metrics":metrics(stats), "validation":audit()}
            checkpoint = f"model_{step:06d}.pt"
            temporary = root/(checkpoint + ".tmp")
            model.save(temporary)
            temporary.replace(root/checkpoint)
            torch.save(dict(checkpoint=checkpoint, optimizer=optimizer.state_dict(), step=step,
                            training_s=record["training_s"]), root/"resume.pt.tmp")
            (root/"resume.pt.tmp").replace(root/"resume.pt")
            with (root/"history.jsonl").open("a", encoding="utf-8") as history:
                history.write(json.dumps(record, allow_nan=False) + "\n")
            print(f"Step {step}: loss={float(loss):.5g}, seconds={record['training_s']:.1f}", flush=True)
    write_json(root/"stage.json", dict(step=args.until, setup_s=ready-start,
                                      training_s=prior+time.perf_counter()-ready, device=str(device)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT/"three.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hypothesis", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=201126)
    parser.add_argument("--until", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--spacing", type=float, default=.0012)
    parser.add_argument("--coarse-spacing", type=float, default=.0028)
    parser.add_argument("--fit-steps", type=int, default=18)
    parser.add_argument("--velocity", default="flow")
    parser.add_argument("--pressure", default="lagged")
    parser.add_argument("--lr", type=float, default=.0002)
    parser.add_argument("--bubble-lr", type=float, default=.003)
    parser.add_argument("--physics", type=float, default=.04)
    parser.add_argument("--div-weight", type=float, default=.3)
    parser.add_argument("--bc-weight", type=float, default=1.)
    parser.add_argument("--observation-weight", type=float, default=1.)
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--layer-fraction", type=float, default=.25)
    parser.add_argument("--layer-physics", type=float, default=.25)
    parser.add_argument("--observations", type=int, default=512)
    parser.add_argument("--boundary", type=int, default=64)
    parser.add_argument("--obs-sites", type=int, default=16384)
    parser.add_argument("--bulk-sites", type=int, default=4096)
    parser.add_argument("--layer-sites", type=int, default=1536)
    with threadpool_limits(2):
        train(parser.parse_args())
