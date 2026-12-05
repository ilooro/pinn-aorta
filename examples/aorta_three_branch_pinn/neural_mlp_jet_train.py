"""Train the shared jet decoder without accessing intermediate CFD fields."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
import torch
from torch.nn import functional as F

from . import neural10_slabs
from .neural10_data import sha, write_json
from .neural_mlp_jet import NeuralJet


NU = 3.365e-6


def normalized_positions(active, shape):
    index = np.stack(np.unravel_index(active, shape), axis=1).astype("f4")
    return torch.from_numpy(2 * (index - index.min(0)) / np.maximum(np.ptp(index, axis=0), 1) - 1)


def initialize_decoder(decoder, target):
    """Initialize the nonlinear map to the truncated PCA predictor, then fit it."""
    y = (target / decoder.output_scale).flatten(1)
    mean = y.mean(dim=0)
    centered = y - mean
    rank = decoder.latent.embedding_dim
    _, _, vh = torch.linalg.svd(centered, full_matrices=False)
    axes = vh[:rank].T.contiguous()
    code = centered @ axes
    scale = code.std(dim=0).clamp_min(1e-6)
    first, second = decoder.hidden[0], decoder.hidden[2]
    eye = torch.eye(rank, device=y.device)
    # SiLU(a)-SiLU(-a)=a. The paired initial weights are all trainable.
    with torch.no_grad():
        decoder.latent.weight.copy_(code / scale)
        first.weight[:2 * rank].zero_()
        first.bias[:2 * rank].zero_()
        first.weight[:rank, 3:3 + rank].copy_(eye)
        first.weight[rank:2 * rank, 3:3 + rank].copy_(-eye)
        second.weight[:2 * rank].zero_()
        second.bias[:2 * rank].zero_()
        for start, sign in ((0, 1.), (rank, -1.)):
            second.weight[start:start + rank, :rank].copy_(eye * sign)
            second.weight[start:start + rank, rank:2 * rank].copy_(-eye * sign)
        decoded = axes * scale
        decoder.readout.weight.zero_()
        decoder.readout.weight[:, :rank].copy_(decoded)
        decoder.readout.weight[:, rank:2 * rank].copy_(-decoded)
        decoder.readout.bias.copy_(mean)


def build_operators(net, x, h, active, device):
    def tensor(a):
        return torch.as_tensor(a, dtype=torch.float32, device=device)
    def op(m):
        return neural10_slabs.operator(m[:, active], device)
    _, bu, obs = neural10_slabs.encode(net, x, device)
    du, dp, deriv = [], [], []
    lap_data = np.zeros_like(obs[:, :, :3])
    lap_matrix = sparse.csr_matrix(bu.shape, dtype="f4")
    inv2h = sparse.diags(.5 / h)
    invh2 = sparse.diags(1 / h**2)
    for j in range(3):
        offset = np.zeros_like(x)
        offset[:, j] = h
        bp, up, yp = neural10_slabs.encode(net, x + offset, device)
        bm, um, ym = neural10_slabs.encode(net, x - offset, device)
        du.append(op(inv2h @ (up - um)))
        dp.append(op(inv2h @ (bp - bm)))
        deriv.append((yp - ym) / (2 * h[:, None, None]))
        lap_matrix = lap_matrix + invh2 @ ((up - bu) + (um - bu))
        lap_data += ((yp[:, :, :3] - obs[:, :, :3]) + (ym[:, :, :3] - obs[:, :, :3])) / h[:, None, None]**2
    with torch.no_grad():
        depth = torch.cat([net.depth(tensor(chunk)) for chunk in np.array_split(x, max(1, len(x) // 1024))])
    return op(bu), du, dp, op(lap_matrix), tensor(obs), tensor(np.stack(deriv, axis=1)), tensor(lap_data), (depth / .00065).clamp(.025, 1)


def physics_terms(net, operators, segment, fraction, time_samples=None, times=None,
                  smoothing=None, strong_fraction=1.):
    B, Gu, Gp, L, obs, deriv, lap, w = operators
    k = net.config["slabs"]
    lo, hi = net.temporal.anchors[segment:segment + 2]
    dt = (hi - lo) / k
    samples = k if time_samples is None else time_samples
    if times is None:
        query = torch.arange(samples, device=obs.device, dtype=torch.float64) + fraction
        t = lo + query * ((hi - lo) / samples)
    else:
        t = times
    wu, wp = net.clock(t)
    sign = torch.where(t <= net.temporal.anchors[0] + 1e-12, 1., -1.)
    dwu = (net.clock(t + sign * 1e-5)[0] - wu) / (sign[:, None] * 1e-5)
    wu, wp, dwu = wu.float(), wp.float(), dwu.float()
    modes = net.jet_mlp()[:, segment * (k - 1):(segment + 1) * (k - 1)]
    padded = F.pad(modes, (0, 0, 1, 1))
    if times is None and samples == k:
        coeff = torch.lerp(padded[:, :-1], padded[:, 1:], fraction)
        ct = (padded[:, 1:, :3] - padded[:, :-1, :3]) / dt
    else:
        phase = query * k / samples if times is None else (t-lo)/dt
        # At a physical cell's right endpoint take its left derivative. At
        # its left endpoint take the right derivative, as in the native grid.
        cell = (phase.ceil() - 1 if fraction == 1 else phase.floor()).long().clamp(0, k-1)
        right_weight = (phase - cell).to(padded.dtype)[None, :, None]
        lower, upper = padded[:, cell], padded[:, cell+1]
        coeff = torch.lerp(lower, upper, right_weight)
        ct = (upper[:, :, :3] - lower[:, :, :3]) / dt
    def mix(base, temporal):
        return torch.einsum("nac,ta->ntc", base, temporal)
    u = mix(obs[:, :, :3], wu) + B(coeff[:, :, :3])
    ut = mix(obs[:, :, :3], dwu) + B(ct)
    momentum = ut - NU * (mix(lap, wu) + L(coeff[:, :, :3]))
    grad_p, div = [], 0.
    for j in range(3):
        du = mix(deriv[:, j, :, :3], wu) + Gu[j](coeff[:, :, :3])
        grad_p.append(deriv[:, j, :, 3] @ wp.T + Gp[j](coeff[:, :, 3:])[:, :, 0])
        momentum = momentum + u[:, :, j, None] * du
        div = div + du[:, :, j]
    inertial = momentum
    momentum = inertial + torch.stack(grad_p, dim=2)
    def penalty(v):
        return 2 * (torch.sqrt(1 + v.square()) - 1)
    mom_loss = (w[:, None, None] * penalty(momentum / 10.)).mean()
    div_loss = (w[:, None] * penalty(div / 15.)).mean()
    if smoothing is not None:
        from .noisy_anchors.weak import blend_losses
        mom_loss, div_loss = blend_losses(momentum, div, mom_loss, div_loss, smoothing, strong_fraction, inertial)
    reg = (coeff[:, :, :3] / .15).square().mean() + (coeff[:, :, 3] / .04).square().mean()
    return mom_loss, div_loss, reg


def matrix_hash(weight):
    return hashlib.sha256(weight.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def training_fraction(pair, rng):
    if pair % 24 in (22, 23):
        return float(pair % 24 - 22)
    return .5 if pair % 3 == 0 else float(rng.uniform(.1, .9))


def frame_quadrature(segment):
    """One query in each of 12 time cells, with the six frame times included."""
    start = 410 + 5 * segment
    times = start / 100 + (np.arange(12) + .5) * (.05 / 12)
    times[[0, 2, 4, 7, 9, 11]] = (start + np.arange(6)) / 100
    return times


def midpoint_time_plan(frames, steps, samples):
    """Cycle through allowed anchors and CFD midpoint times with uniform counts."""
    if list(frames) != [410, 415, 420] or samples is None:
        raise ValueError("Midpoint quadrature expects the three standard anchors and --time-samples")
    pair, segment = np.divmod(np.arange(steps), 2)
    choices = np.array([0, 1, 3, 5, 7, 9, 10])  # integer multiples of 5 ms
    cols = (pair[:, None]*samples + np.arange(samples)) % len(choices)
    return (2*np.asarray(frames)[segment, None]+choices[cols])/200


def run(a, *, registered_noisy_manifest=None, checkpoint_factory=None):
    start = perf_counter()
    out = a.out
    out.mkdir(parents=True, exist_ok=a.resume)
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    saved_slopes = torch.load(a.slopes, map_location="cpu", weights_only=True)
    slopes = saved_slopes["state"]
    layout = json.loads(a.layout.read_text())["model"]
    if registered_noisy_manifest is not None:
        src = saved_slopes["config"]
        if not a.cold or src.get("noisy_manifest_sha256") != registered_noisy_manifest:
            raise ValueError("Noisy jet training requires the matching noisy-only slope scaffold and a cold decoder")
        # The jet region and its sparse spatial support are fixed experimental geometry.
        # Main/slope layouts and their weights derive from this realization's reconstruction.
        bg = {k: src["coarse_"+k] for k in ("origin", "shape", "spacing")}
        layout = dict(src, background_grid=bg,
                      **{k:layout[k] for k in ("coarse_origin","coarse_shape","coarse_spacing","zlo","zhi","slabs")})
    del saved_slopes
    cfg = dict(layout, width=a.width, latent_size=a.rank)
    subdivisions = getattr(a, "subdivisions", None)
    time_samples = getattr(a, "time_samples", None)
    midpoint_times = getattr(a, "midpoint_times", False)
    frame_period = getattr(a, "frame_period", 0)
    if frame_period and (time_samples != 12 or midpoint_times or frame_period < 1):
        raise ValueError("Periodic frame quadrature requires twelve continuous-time queries")
    if subdivisions is not None:
        if not a.cold or subdivisions < 2:
            raise ValueError("Temporal reparameterization requires a cold jet and at least two subdivisions")
        cfg["slabs"] = subdivisions
    if time_samples is not None and time_samples < 1:
        raise ValueError("Expected at least one physical query time per spatial site and step")
    teacher = None
    if not a.cold:
        prior = torch.load(a.teacher, map_location="cpu", weights_only=True)
        if prior["config"] != layout:
            raise ValueError("Teacher and spatial layout differ")
        teacher = prior["state"]
        if not torch.equal(teacher["coefficients"], slopes["coefficients"]) or not torch.equal(teacher["background_weights"], slopes["bubbles"]):
            raise ValueError("Frozen anchor/background differs from the registered slopes checkpoint")
        del prior
    with np.load(a.collocation) as geom:
        active = np.array(geom["active"], dtype="int64")
        x, h = geom["xyz"], geom["h"]
    extra_geometry = getattr(a, "extra_geometry", None)
    jet_spacing = getattr(a, "jet_spacing_mm", None)
    if jet_spacing is not None:
        if not a.cold:
            raise ValueError("Refined jet support requires cold initialization")
        from .noisy_anchors.whole_jet import resized_layout, active_stencils
        cfg = resized_layout(cfg, jet_spacing)
    if extra_geometry is not None:
        from .noisy_anchors.whole_jet import extend_support
        if not a.cold:
            raise ValueError("Extended geometry requires a newly initialized jet")
        cfg, x, h, active, spatial_audit = extend_support(cfg, x, h, extra_geometry, a.points, a.seed)
        if not a.resume:
            np.savez_compressed(out/"whole_support.npz", local_rows=spatial_audit.pop("local_rows"),
                                global_rows=spatial_audit.pop("global_rows"), active=active)
            write_json(out/"whole_support.json", dict(**spatial_audit, geometry_sha256=sha(extra_geometry),
                selection_sha256=sha(out/"whole_support.npz"), code_sha256=sha(Path(__file__).parent/"noisy_anchors/whole_jet.py")))
    elif a.points and a.points < len(x):
        sample = rng.choice(len(x), a.points, replace=False)
        x, h = x[sample], h[sample]
    if jet_spacing is not None and extra_geometry is None:
        active = active_stencils(cfg,x,h)
    pos = normalized_positions(active, cfg["coarse_shape"])
    target = None
    if a.cold:
        n_modes = (cfg["slabs"] - 1) * (len(cfg["frames"]) - 1)
        scale = torch.tensor([.08, .08, .12, .015]).repeat(n_modes, 1)
    else:
        target = teacher["bubbles"][torch.from_numpy(active)].to(a.device)
        scale = target.square().mean(dim=0).sqrt().clamp_min(1e-5).cpu()
    net = NeuralJet(cfg, slopes, torch.from_numpy(active), pos, scale)
    with torch.no_grad():
        net.coefficients.copy_(slopes["coefficients"])
        net.background_weights.copy_(slopes["bubbles"])
    del teacher, slopes
    net.to(a.device).train()
    mlp = net.jet_mlp
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k not in {"resume", "stop_after", "save_every"}}
    for key in ("subdivisions", "time_samples"):
        if options.get(key) is None:
            options.pop(key, None)
    if not midpoint_times:
        options.pop("midpoint_times", None)
    midpoint_plan = midpoint_time_plan(cfg["frames"], a.steps, time_samples) if midpoint_times else None
    recipe = dict(options=options,
        model=cfg, nu_m2_s=NU, slopes_sha256=sha(a.slopes), teacher_sha256=None if a.cold else sha(a.teacher), layout_sha256=sha(a.layout),
        collocation_sha256=sha(a.collocation), n_pde=len(x), n_nodes=len(active), source_sha256=sha(Path(__file__)),
        training_fields="three-anchor background; randomly initialized hidden layers and local latent codes" if a.cold else "three-anchor background; warm start from its physics-fitted jet teacher",
        physics="momentum incl. convection, kinematic pressure gradient and viscosity; continuity; geometry-validated central stencils")
    resume = None
    if a.resume:
        if json.loads((out / "config.json").read_text()) != recipe:
            raise ValueError("Resume configuration or training source changed")
        resume = torch.load(out / "resume.pt", weights_only=True, map_location="cpu")
        mlp.load_state_dict(resume["decoder"])
        rng.bit_generator.state = json.loads(resume["rng"])
        start -= resume["elapsed_s"]
    else:
        write_json(out / "config.json", recipe)
        if time_samples is not None:
            audit_rng = np.random.default_rng()
            audit_rng.bit_generator.state = rng.bit_generator.state
            segment_ids = np.arange(a.steps) % (len(cfg["frames"]) - 1)
            anchors = net.temporal.anchors.detach().cpu().numpy()
            if midpoint_plan is None:
                fractions = np.array([training_fraction(i // (len(cfg["frames"]) - 1), audit_rng)
                                      for i in range(a.steps)])
                query = np.arange(time_samples)[None, :] + fractions[:, None]
                times = anchors[segment_ids, None] + query * (np.diff(anchors)[segment_ids, None] / time_samples)
                if frame_period:
                    for step in np.flatnonzero((np.arange(a.steps) // 2) % frame_period == 0):
                        times[step] = frame_quadrature(segment_ids[step])
                extra = {"fraction": fractions}
            else:
                times, extra = midpoint_plan, {}
            clock_times = times + np.where(times <= anchors[0] + 1e-12, 1e-5, -1e-5)
            np.savez_compressed(out / "physics_times.npz", time_s=times, clock_derivative_time_s=clock_times,
                                segment=segment_ids, **extra)
    log = [] if resume is None else resume["history"]
    if not a.cold and resume is None:
        initialize_decoder(mlp, target)
        warm_opt = torch.optim.Adam(mlp.parameters(), lr=.001)
        for step in range(a.warm_steps):
            ids = torch.randint(len(active), (min(2048, len(active)),), device=a.device)
            err = ((mlp(ids) - target[ids]) / mlp.output_scale).square().mean()
            warm_opt.zero_grad(set_to_none=True)
            err.backward()
            warm_opt.step()
        with torch.no_grad():
            delta = (mlp() - target).square().sum(0)
            rel = (delta.sum(0) / target.square().sum((0, 1)).clamp_min(1e-18)).sqrt()
            log.append(dict(stage="distilled", correction_relative_rmse=rel.cpu().tolist(), elapsed_s=perf_counter()-start))
        print(log[-1], flush=True)
    del target
    if resume is None:
        torch.save({name: v.detach().cpu() for name, v in mlp.state_dict().items()}, out / "before_physics.pt")
    matrices = {name: p for name, p in mlp.named_parameters() if name.startswith("hidden.") and name.endswith(".weight")}
    before = {name: matrix_hash(p) for name, p in matrices.items()} if resume is None else resume["before"]
    operators = build_operators(net, x, h, active, a.device)
    smoothing = None
    if getattr(a, "weak_radius_mm", 0):
        from .noisy_anchors.weak import build_averages
        smoothing = build_averages(x, operators[-1], a.weak_radius_mm, a.weak_centres,
                                    a.weak_neighbours, a.seed, out, a.device, a.resume, getattr(a,"curl_weight",0.))
    opt = torch.optim.Adam(mlp.parameters(), lr=a.lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps, eta_min=.15*a.lr)
    nseg = len(cfg["frames"]) - 1
    if midpoint_plan is not None:
        midpoint_plan = torch.as_tensor(midpoint_plan, dtype=torch.float64, device=a.device)
    first = 0
    if resume is not None:
        opt.load_state_dict(resume["optimizer"])
        schedule.load_state_dict(resume["schedule"])
        first, audit = resume["step"], resume["audit"]
    for step in range(first, a.steps):
        seg = step % nseg
        pair = step // nseg
        fraction = training_fraction(pair, rng) if midpoint_plan is None else None
        times = None if midpoint_plan is None else midpoint_plan[step]
        if frame_period and pair % frame_period == 0:
            times = torch.as_tensor(frame_quadrature(seg), dtype=torch.float64, device=a.device)
        mom, div, reg = physics_terms(net, operators, seg, fraction, time_samples, times,
                                      smoothing=smoothing, strong_fraction=getattr(a, "strong_fraction", 1.))
        if step == 0:
            audit = {}
            for key, term in (("momentum", mom), ("continuity", div)):
                grads = torch.autograd.grad(term, list(matrices.values()), retain_graph=True)
                audit[key] = {name: float(g.norm()) for name, g in zip(matrices, grads)}
            if not all(np.isfinite(v) and v > 0 for term in audit.values() for v in term.values()):
                raise ValueError(f"Physics gradient did not reach every hidden matrix: {audit}")
        loss = mom + .8 * div + .005 * reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        schedule.step()
        if step == 0 or (step + 1) % 25 == 0 or step + 1 == a.steps:
            log.append(dict(stage="physics", step=step+1, segment=seg, fraction=fraction, loss=float(loss.detach()),
                mom=float(mom.detach()), div=float(div.detach()), reg=float(reg.detach()), elapsed_s=perf_counter()-start))
            print(log[-1], flush=True)
            write_json(out / "history.json", log)
        if (step + 1) % a.save_every == 0 or step + 1 == a.stop_after or step + 1 == a.steps:
            snapshot = dict(step=step+1, decoder=mlp.state_dict(), optimizer=opt.state_dict(),
                schedule=schedule.state_dict(), history=log, rng=json.dumps(rng.bit_generator.state),
                elapsed_s=perf_counter()-start, before=before, audit=audit)
            torch.save(snapshot, out / "resume.tmp")
            (out / "resume.tmp").replace(out / "resume.pt")
        if step + 1 == a.stop_after:
            return
    after = {name: matrix_hash(p) for name, p in matrices.items()}
    if any(before[n] == after[n] for n in before):
        raise ValueError("A hidden weight matrix did not change in physics training")
    write_json(out / "physics_gradient_audit.json", dict(before_sha256=before, after_sha256=after, gradients_at_first_step=audit))
    net.cpu()
    checkpoint = checkpoint_factory(net) if checkpoint_factory else dict(config=cfg, state=net.state_dict())
    torch.save(checkpoint, out / "model.tmp")
    (out / "model.tmp").replace(out / "model.pt")
    print("frozen", sha(out / "model.pt"), "elapsed", perf_counter()-start, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    prior = Path("artifacts/neural10_20261120")
    p.add_argument("out", type=Path)
    p.add_argument("--slopes", type=Path, default=prior / "slopes_verified/model.pt")
    p.add_argument("--teacher", type=Path, default=prior / "jet_verified/model.pt")
    p.add_argument("--layout", type=Path, default=prior / "jet_verified/config.json")
    p.add_argument("--collocation", type=Path, default=prior / "jet_verified/collocation.npz")
    p.add_argument("--rank", type=int, default=20)
    p.add_argument("--width", type=int, default=80)
    p.add_argument("--warm-steps", type=int, default=300)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--lr", type=float, default=.0003)
    p.add_argument("--points", type=int, default=0)
    p.add_argument("--subdivisions", type=int, help="Cold jet intervals per observed time segment")
    p.add_argument("--time-samples", type=int, help="Physical query times per site and step, independent of jet resolution")
    p.add_argument("--midpoint-times", action="store_true", help="Balanced anchors and half-frame times for the physical queries")
    p.add_argument("--cold", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--stop-after", type=int, default=-1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=20261123)
    args = p.parse_args()
    if not 0 < args.rank * 2 <= args.width or args.steps < 1:
        p.error("expected 0 < 2*rank <= width and at least one physics step")
    run(args)
