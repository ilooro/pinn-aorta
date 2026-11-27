"""Train the temporal MLPs on independent inlet forcing and full-field NS residuals."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .neural10_data import sha, write_json
from .neural_mlp_clock import mix_fields
from .neural_mlp_clock_flow import NeuralClockFlow


OLD = Path("artifacts/neural10_20261120")
NEW = Path("artifacts/neural_mlp_20261123/clock1")


def fixed_sites(net, files, count, seed):
    rng = np.random.default_rng(seed)
    selected = []
    for path in files:
        with np.load(path) as batch:
            ids = rng.choice(len(batch["xyz"]), count, replace=False)
            selected.append(np.column_stack((batch["xyz"][ids], batch["h"][ids])))
    sites = np.unique(np.concatenate(selected, axis=0), axis=0)
    sites = sites[rng.permutation(len(sites))]
    x, h = torch.from_numpy(sites[:, :3].copy()).float(), torch.from_numpy(sites[:, 3].copy()).float()

    @torch.no_grad()
    def modes(coords):
        return torch.cat([net.modes(net.encode(part)) for part in coords.split(160)])

    center = modes(x)
    grads, lap = [], torch.zeros_like(center[..., :3])
    for axis in range(3):
        delta = torch.zeros_like(x)
        delta[:, axis] = h
        plus, minus = modes(x + delta), modes(x - delta)
        den = h.double()[:, None, None]
        grads.append(((plus.double() - minus.double()) / (2 * den)).float())
        lap += (((plus[..., :3].double() - center[..., :3].double()) +
                 (minus[..., :3].double() - center[..., :3].double())) / den.square()).float()
    with torch.no_grad():
        wall = torch.cat([net.depth(part) for part in x.split(256)])
    wall = (wall / .00065).clamp(.025, 1.)
    return (center, torch.stack(grads, 1), lap, wall), sites


def residual(net, data, t):
    center, grad, lap, wall = data
    u_weights, p_weights = net.weights(t)
    # Backward difference at interior knots respects the left inlet derivative.
    # At the left boundary use a forward difference entirely inside the interval.
    dt = torch.where(t < 4.10001, 1e-5, -1e-5)
    du_dt = (net.weights(t + dt)[0] - u_weights) / dt.float()[:, None]
    mix = lambda field, weights: torch.einsum("nmc,tm->ntc", field, weights)
    velocity = mix(center[..., :3], u_weights)
    momentum = mix(center[..., :3], du_dt) - 3.365e-6 * mix(lap, u_weights)
    grad_p = torch.einsum("njm,tm->ntj", grad[..., 3], p_weights)
    du_dx = torch.einsum("njmc,tm->ntjc", grad[..., :3], u_weights)
    momentum = momentum + torch.einsum("ntj,ntjc->ntc", velocity, du_dx) + grad_p
    div = du_dx.diagonal(dim1=-2, dim2=-1).sum(-1)
    robust = lambda r: 2 * (torch.sqrt(1 + r.square()) - 1)
    m = (wall[:, None, None] * robust(momentum / 10)).mean()
    d = (wall[:, None] * robust(div / 15)).mean()
    return m + .8*d, m, d


def relative_change(net, spatial, t):
    ref = mix_fields(spatial, *net.teacher_weights(t))
    delta = mix_fields(spatial, *net.weights(t)) - ref
    def relative(a, b):
        return a.square().sum((0, 2)) / b.square().sum((0, 2)).clamp_min(1e-12)
    return relative(delta[..., :3], ref[..., :3]), relative(delta[..., 3:], ref[..., 3:])


def teacher_loss(pred, target):
    loss = 0.
    for p, ref in zip(pred, target):
        sq = (p-ref).square()
        loss = loss + 2*sq[:, :3].mean() + .5*sq[:, 3:7].mean() + .5*sq[:, 7:].mean()
    return loss


def save_state(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def train(a):
    tic = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=a.resume)
    base = torch.load(a.start, map_location="cpu", weights_only=True)
    cfg = dict(base["config"], clock_width=a.width, clock_frequencies=a.frequencies)
    net = NeuralClockFlow(cfg, base["state"])
    missing, unexpected = net.load_state_dict(base["state"], strict=False)
    if unexpected or any(not k.startswith("decoder.") for k in missing):
        raise ValueError((missing, unexpected))
    del base
    net.decoder.calibrate(net.temporal.signal)
    files = (a.global_sites, a.local_sites)
    recipe = dict(model=cfg, start=dict(path=str(a.start), sha256=sha(a.start)),
                  geometry_inputs=[dict(path=str(p), sha256=sha(p)) for p in files],
                  training_files={p.name: sha(p) for p in Path(__file__).parent.glob("neural_mlp_clock*.py")},
                  options={k: str(v) if isinstance(v, Path) else v
                           for k, v in vars(a).items() if k not in ("resume", "stop_after")},
                  supervised_cfd_frames=[410,415,420], physics_time_interval_s=[4.10,4.20],
                  nu_m2_s=3.365e-6, momentum_scale=10., divergence_scale=15.,
                  divergence_weight=.8, wall_gate_m=.00045, momentum="kinematic pressure")
    record = a.out / "config.json"
    if a.resume:
        if json.loads(record.read_text()) != recipe:
            raise ValueError("Resume recipe differs from the stored configuration")
    else:
        write_json(record, recipe)
    # Time-only teacher queries independent inlet data and fixed basis functions.
    uniform = torch.linspace(4.10, 4.20, 2001, dtype=torch.float64)
    slab = torch.linspace(4.10, 4.20, 49, dtype=torch.float64)
    knots = net.temporal.knots[(net.temporal.knots >= 4.0999999) & (net.temporal.knots <= 4.2000001)]
    times = torch.cat([uniform, slab.repeat(4), knots.repeat(16)])
    target = net.teacher_weights(times)
    log, done = [], 0
    resume_path = a.out / "resume.pt"
    if a.resume:
        stored = torch.load(resume_path, map_location="cpu", weights_only=True)
        net.decoder.load_state_dict(stored["decoder"])
        log, done = stored["history"], stored["step"]
    else:
        opt = torch.optim.Adam(net.decoder.parameters(), lr=.002)
        for step in range(a.warm_steps):
            ix = torch.randint(len(times), (256,))
            fit = teacher_loss(net.weights(times[ix]), [part[ix] for part in target])
            opt.zero_grad(set_to_none=True)
            fit.backward()
            opt.step()
            if step+1 in (a.warm_steps//2, 4*a.warm_steps//5):
                opt.param_groups[0]["lr"] *= .32
        with torch.no_grad():
            warm_error = float(teacher_loss(net.weights(times), target))
        log.append(dict(stage="independent time-law initialization", step=a.warm_steps,
                        coefficient_fit=warm_error, seconds=time.monotonic()-tic))
        print("warm fit", log[-1], flush=True)
    data, sites = fixed_sites(net, files, a.sites, a.seed)
    validation_count = max(32, len(sites)//5)
    if a.resume:
        with np.load(a.out/"collocation.npz") as old:
            if not np.array_equal(old["xyzh"], sites):
                raise ValueError("Changed collocation")
    else:
        np.savez_compressed(a.out/"collocation.npz", xyzh=sites, validation_count=validation_count)
    val = tuple(v[:validation_count] for v in data)
    train_data = tuple(v[validation_count:] for v in data)
    fixed_t = torch.linspace(4.10, 4.20, 51, dtype=torch.float64)
    def measure(step):
        with torch.no_grad():
            _, m, d = residual(net, val, fixed_t)
            eu, ep = relative_change(net, val[0], fixed_t)
        return dict(stage="physics", step=step, validation_momentum=float(m),
                    validation_divergence=float(d), teacher_change_velocity_pct=100*float(eu.max().sqrt()),
                    teacher_change_pressure_pct=100*float(ep.max().sqrt()), seconds=time.monotonic()-tic)
    opt = torch.optim.Adam(net.decoder.parameters(), lr=a.lr)
    if a.resume:
        opt.load_state_dict(stored["optimizer"])
    else:
        log.append(measure(0))
        save_state(resume_path, dict(decoder=net.decoder.state_dict(), step=0, optimizer=opt.state_dict(), history=log))
    for step in range(done, a.steps):
        generator = torch.Generator().manual_seed(a.seed + 1 + step)
        idx = torch.randint(len(train_data[0]), (a.batch,), generator=generator)
        batch = tuple(field[idx] for field in train_data)
        t = torch.cat([4.10+.10*torch.rand(9, generator=generator, dtype=torch.float64),
                       net.decoder.anchors, knots[step%len(knots):step%len(knots)+1]])
        physics, m, d = residual(net, batch, t)
        eu, ep = relative_change(net, batch[0], t)
        loss = physics if step == 0 else physics + a.trust*(eu.mean() + ep.mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if step == 0:
            hidden = {name: p for name,p in net.decoder.named_parameters() if name.endswith(("0.weight","2.weight"))}
            first = {key: p.detach().clone() for key,p in hidden.items()}
            gradients = {key: float(p.grad.norm()) for key,p in hidden.items()}
        opt.step()
        if step == 0:
            with torch.no_grad():
                after = float(residual(net, batch, t)[0])
            log.append(dict(stage="pure NS and divergence update", before=float(physics.detach()), after=after,
                            hidden_layer_gradient_norm=gradients,
                            hidden_layer_change_norm={key:float((p.detach()-first[key]).norm()) for key,p in hidden.items()}))
        when = step+1
        if when%50 == 0 or when in (a.steps, a.stop_after):
            log.append(measure(when))
            save_state(resume_path, dict(decoder=net.decoder.state_dict(), step=when, optimizer=opt.state_dict(), history=log))
            write_json(a.out/"history.json", log)
            print("physics", log[-1], flush=True)
        if when == a.stop_after and when < a.steps:
            return
    save_state(a.out/"model.pt", dict(config=cfg, state=net.state_dict()))
    write_json(a.out/"history.json", log)
    print("frozen", sha(a.out/"model.pt"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--start", type=Path, default=OLD/"jet_verified/model.pt")
    p.add_argument("--global-sites", type=Path, default=OLD/"slopes_verified/collocation.npz")
    p.add_argument("--local-sites", type=Path, default=OLD/"jet_verified/collocation.npz")
    p.add_argument("--out", type=Path, default=NEW)
    p.add_argument("--seed", type=int, default=231123)
    p.add_argument("--width", type=int, default=96)
    p.add_argument("--frequencies", type=int, default=12)
    p.add_argument("--warm-steps", type=int, default=2200)
    p.add_argument("--steps", type=int, default=350)
    p.add_argument("--sites", type=int, default=900, help="Sample per geometry archive")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=.000004)
    p.add_argument("--trust", type=float, default=7000.)
    p.add_argument("--stop-after", type=int)
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())
