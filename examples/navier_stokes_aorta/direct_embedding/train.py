"""Train the continuous direct embedding field on the three permitted native frames."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from ..neural10_data import REPO, read_json, sha, write_json
from ..neural_pinn.data import SOURCE_SHA, load_training
from ..neural_pinn.train import NU, physics, prepare_sites, replace_file
from ..paths import resolve_source
from .field import build_model, load_model


FRAMES = (410, 415, 420)
WALL_EDGES = np.array([25, 50, 100, 200, 500], dtype=np.float64) * 1e-6
MODULE = Path(__file__).resolve().parent


@torch.no_grad()
def cache_geometry(net, xyz, device):
    """Keep plain geometry on CPU. At a query use the same distance as at inference."""
    cache = {}
    for start in range(0, len(xyz), 4096):
        stop = min(start + 4096, len(xyz))
        x = torch.as_tensor(xyz[start:stop], device=device, dtype=torch.float32)
        for key, values in net.encode(x).items():
            if values.dtype == torch.int64:
                values = values.int()
            if key not in cache:
                cache[key] = torch.empty((len(xyz), *values.shape[1:]), dtype=values.dtype)
            cache[key][start:stop].copy_(values.detach())
    return cache


def gather(cache, rows, device):
    rows = torch.as_tensor(rows, dtype=torch.int64)
    return {key: column.index_select(0, rows).to(device) for key, column in cache.items()}


def draw_supervision(rng, pools, size, batch):
    uniform = rng.integers(size, size=(batch + 1) // 2)
    nonempty = [p for p in pools if len(p)]
    if not nonempty:
        return np.concatenate((uniform, rng.integers(size, size=batch // 2)))
    q, r = divmod(batch // 2, len(nonempty))
    draws = [rng.choice(p, size=q + int(i < r)) for i, p in enumerate(nonempty)]
    return np.concatenate((uniform, *draws))


def data_scales(obs, groups, pools, device):
    global_rms = np.sqrt(np.mean(np.square(obs, dtype='f8'), axis=0)).clip(1e-5)
    rms = np.repeat(global_rms[None], len(pools) + 1, axis=0)
    for i, rows in enumerate(pools):
        if len(rows):
            local = np.sqrt(np.mean(np.square(obs[rows, :, :3], dtype='f8'), axis=0))
            rms[i, :, :3] = np.maximum(local, 0.2 * global_rms[:, :3])
    metadata = dict(edges_m=WALL_EDGES.tolist(), counts=np.bincount(groups, minlength=len(rms)).tolist(),
                    global_rms=global_rms.tolist(), per_group_rms=rms.tolist(),
                    units=['m/s', 'm/s', 'm/s', 'm2/s2'],
                    supervision="Half uniform, half spread equally among nonempty near-wall strata.")
    return torch.as_tensor(rms, device=device, dtype=torch.float32), metadata


def prepare_boundaries(net, geometry, rng, device):
    chunks, counts = [], []
    for name in ('inlet', 'outlet', 'wall'):
        points = geometry[name + '_xyz']
        ids = rng.choice(len(points), min(8192, len(points)), replace=False)
        chunks.append(points[ids])
        counts.append(len(ids))
        if name == 'inlet':
            profile = np.asarray(geometry['inlet_shape'])[ids].reshape(-1)
    cache = cache_geometry(net, np.concatenate(chunks), device)
    return cache, counts, torch.as_tensor(profile, device=device, dtype=torch.float32)


def boundary_loss(net, bc, rng, count, device):
    cache, counts, profile = bc
    offsets = np.cumsum([0] + counts[:-1])
    ii, oo, ww = [rng.integers(n, size=count) + offset for n, offset in zip(counts, offsets)]
    samples = np.concatenate((ii, oo, ww))
    t = torch.as_tensor(rng.uniform(4.10, 4.20, len(samples)), device=device)
    u_in, p_out, u_wall = net.decode(gather(cache, samples, device), t).split(count)
    target = torch.zeros_like(u_in[:, :3])
    target[:, 2] = profile[torch.as_tensor(ii, device=device)] * net.temporal.signal(t[:count])[0].float()
    inlet = ((u_in[:, :3] - target) / 0.15).square().mean()
    outlet = (p_out[:, 3] / 0.08).square().mean()
    wall = (u_wall[:, :3] / 0.15).square().mean()
    return inlet + outlet + wall


def load_or_build(a):
    if a.source is None:
        params = dict(rank=20 if a.rank is None else a.rank, width=96 if a.width is None else a.width,
                      depth=2 if a.depth is None else a.depth, features=a.features or 'plain', seed=a.seed)
        return build_model(**params).to(a.device), dict(method="seeded random embeddings and decoder", **params)
    source = a.source.resolve()
    freeze_path = source.parent / 'freeze.json'
    digest = sha(source)
    if a.source_sha and digest != a.source_sha:
        raise ValueError('Direct initializer hash does not match --source-sha')
    if freeze_path.is_file():
        freeze = read_json(freeze_path)
        if freeze['model_sha256'] != digest:
            raise ValueError('Direct initializer hash differs from its freeze record')
    elif not a.source_sha:
        raise ValueError('Provide a frozen direct initializer or its registered --source-sha')
    net = load_model(source, a.device)
    for key in ('rank', 'width', 'depth', 'features'):
        requested = getattr(a, key)
        if requested is not None and net.config.get(key) != requested:
            raise ValueError(f'{key} differs from the source configuration')
    origin = dict(method='continuation of direct field', path=str(source), sha256=digest)
    if freeze_path.is_file():
        origin['freeze_sha256'] = sha(freeze_path)
    return net, origin


def run(a):
    start = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    out = a.run_dir.resolve()
    out.mkdir(parents=True, exist_ok=a.resume)
    net, origin = load_or_build(a)
    net.train()
    protocol = MODULE.parent / 'neural10_protocol.json'
    code_files = [MODULE / 'train.py', MODULE / 'field.py', MODULE.parent / 'neural_pinn/train.py',
                  MODULE.parent / 'neural_pinn/data.py', MODULE.parent / 'neural10_data.py']
    raw = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(a).items()
           if k not in ('run_dir', 'stop_after', 'resume')}
    cfg = dict(options=raw, origin=origin, training_frames=list(FRAMES),
               native_manifest_sha256=list(SOURCE_SHA['three']), protocol_sha256=sha(protocol),
               pressure="Kinematic pressure in m2/s2, zero on both outlet caps.",
               physical_residual="u_t + (u.grad)u + grad(p/rho) - nu lap(u); div(u)",
               nu_m2_s=NU, geometry="geometry-only cubic stencil, wall distance and cap gate",
               resampling="NumPy default_rng(seed + 10000 + zero-based step), uniform space/time pairs",
               hypothesis=a.hypothesis,
               training_code={p.relative_to(REPO).as_posix(): sha(resolve_source(p)) for p in code_files})
    if a.resume:
        if read_json(out / 'config.json') != cfg:
            raise ValueError('Resume configuration, source or code has changed')
        if (out / 'freeze.json').exists():
            raise ValueError('This run already has a frozen final checkpoint')
    else:
        write_json(out / 'config.json', cfg)
    xyz, obs, dep, native_ids, geometry, frames = load_training('three')
    if tuple(frames) != FRAMES:
        raise ValueError(f'Expected {FRAMES}, got {frames}')
    if 0 < a.max_observed < len(xyz):
        rng = np.random.default_rng(a.seed + 1)
        selected = np.sort(rng.choice(len(xyz), a.max_observed, replace=False))
        xyz, obs, dep, native_ids = xyz[selected], obs[selected], dep[selected], native_ids[selected]
    groups = np.searchsorted(WALL_EDGES, dep)
    pools = [np.flatnonzero(groups == i) for i in range(len(WALL_EDGES))]
    scales, summary = data_scales(obs, groups, pools, a.device)
    if not a.resume:
        np.savez_compressed(out / 'split.npz', point_id=native_ids, frame_id=np.asarray(frames),
                            pairing='Cartesian product of the listed frame_id and point_id')
        write_json(out / 'wall_scaling.json', summary)
    print(f'Caching {len(xyz):,} permitted observation locations...', flush=True)
    cache = cache_geometry(net, xyz, a.device)
    rng = np.random.default_rng(a.seed)
    feat, h, sites, deltas, audit = prepare_sites(net, a, rng, geometry, frames)
    bc = prepare_boundaries(net, geometry, rng, a.device)
    if not a.resume:
        np.savez_compressed(out / 'collocation.npz', xyz=sites, h=deltas)
        audit['observation_geometry_cache_bytes'] = sum(v.nelement() * v.element_size() for v in cache.values())
        audit['boundary_pool_counts_inlet_outlet_wall'] = bc[1]
        audit['preparation_s'] = perf_counter() - start
        write_json(out / 'collocation.json', audit)
    optimizer = torch.optim.Adam([{'params':net.embedding.parameters(), 'lr':a.embed_lr},
                                  {'params':net.decoder.parameters(), 'lr':a.lr}])
    first, elapsed, log, gradient_audit = 0, 0., [], {}
    if a.resume:
        state = torch.load(out / 'resume.pt', map_location='cpu', weights_only=True)
        net.load_state_dict(state['weights'])
        optimizer.load_state_dict(state['optimizer'])
        first, elapsed = state['step'], state['elapsed']
        log, gradient_audit = state['history'], state['audit']
        del state
    frame_times = np.asarray(frames, dtype='f8') / 100
    training_start = perf_counter()
    for step in range(first, a.steps):
        rng = np.random.default_rng(a.seed + 10000 + step)
        jj = draw_supervision(rng, pools, len(xyz), a.data_batch)
        fi = rng.integers(len(frames), size=len(jj))
        t = torch.as_tensor(frame_times[fi], device=a.device)
        prediction = net.decode(gather(cache, jj, a.device), t)
        truth = torch.as_tensor(obs[jj, fi], device=a.device, dtype=prediction.dtype)
        ij = torch.as_tensor(groups[jj], device=a.device)
        it = torch.as_tensor(fi, device=a.device)
        normalized = (prediction - truth) / scales[ij, it]
        data = F.smooth_l1_loss(normalized, torch.zeros_like(normalized), beta=.15)

        ids = torch.as_tensor(rng.integers(len(h), size=a.physics_batch), device=a.device)
        times = rng.uniform(4.10, 4.20, a.physics_batch)
        times[:11] = np.arange(410, 421, dtype='f8') / 100
        m, d = physics(net, feat, h, ids, torch.as_tensor(times, device=a.device))
        b = boundary_loss(net, bc, rng, a.bc_batch, a.device)
        tracked = {'embedding':net.embedding.weight, 'decoder_first_linear':next(net.decoder.parameters())}
        if step == 0:
            for name, term in (('momentum', m), ('continuity', d)):
                grads = torch.autograd.grad(term, tuple(tracked.values()), retain_graph=True)
                gradient_audit[name] = {k:float(g.norm()) for k, g in zip(tracked, grads)}
                if not all(np.isfinite(v) and v > 0 for v in gradient_audit[name].values()):
                    raise RuntimeError(f'Invalid independent PDE gradients: {gradient_audit}')
            before = {k:v.detach().clone() for k, v in tracked.items()}
        optimizer.zero_grad(set_to_none=True)
        loss = data + a.physics_weight * (m + .8 * d) + a.bc_weight * b
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        if step == 0:
            gradient_audit['delta_after_first_step'] = {k:float((v.detach()-before[k]).norm()) for k,v in tracked.items()}
            write_json(out / 'physics_gradient.json', gradient_audit)
            del before, grads
        n = step + 1
        stopping = n in (a.stop_after, a.steps)
        if step == first or stopping or n % 25 == 0:
            row = dict(step=n, loss=loss.item(), data=data.item(), momentum=m.item(), continuity=d.item(),
                       boundary=b.item(), elapsed_train_s=elapsed + perf_counter() - training_start)
            log.append(row)
            write_json(out / 'history.json', log)
            print(row, flush=True)
        if stopping or n % 200 == 0:
            replace_file(dict(step=n, weights=net.state_dict(), optimizer=optimizer.state_dict(), history=log,
                              audit=gradient_audit, elapsed=elapsed + perf_counter() - training_start), out/'resume.pt')
        if n == a.stop_after and n < a.steps:
            return
    replace_file(dict(kind='direct_embedding', config=net.config, state=net.cpu().state_dict()), out/'model.pt')
    write_json(out/'freeze.json', dict(model_sha256=sha(out/'model.pt'), config_sha256=sha(out/'config.json'),
                                       split_sha256=sha(out/'split.npz'), protocol_sha256=sha(protocol),
                                       steps=a.steps, elapsed_train_s=elapsed + perf_counter() - training_start,
                                       elapsed_final_invocation_s=perf_counter() - start,
                                       collocation_sha256=sha(out/'collocation.npz'), device=a.device))
    print('Frozen', out/'model.pt', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--source', type=Path)
    p.add_argument('--source-sha')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--features', choices=('plain', 'forcing'))
    p.add_argument('--device', default='cuda')
    p.add_argument('--hypothesis', default='Direct MLP on smoothly interpolated node embeddings and time.')
    for key, default in dict(steps=200, stop_after=-1, width=None, rank=None, depth=None, data_batch=2048,
                             physics_batch=64, sites=512, bc_batch=128, max_observed=0, seed=20261127).items():
        p.add_argument('--'+key.replace('_', '-'), type=int, default=default)
    for key, default in dict(lr=.001, embed_lr=.01, physics_weight=.05, bc_weight=.1).items():
        p.add_argument('--'+key.replace('_', '-'), type=float, default=default)
    a = p.parse_args()
    a.mode = 'three'
    if a.physics_batch < 12 or a.sites < 4 or min(a.steps, a.data_batch, a.bc_batch) < 1:
        p.error('Need physics-batch >= 12, sites >= 4, positive step and batch counts')
    if a.physics_weight <= 0 or a.bc_weight <= 0 or min(a.lr, a.embed_lr) <= 0 or a.max_observed < 0:
        p.error('Positive loss weights, positive learning rates, and max-observed >= 0 required')
    if a.stop_after != -1 and not 1 <= a.stop_after <= a.steps:
        p.error('stop-after must lie within the training schedule')
    run(a)


if __name__ == '__main__':
    main()
