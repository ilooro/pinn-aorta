"""Fit smooth anchor pressure to noisy samples on a twice-dyadic coarse grid."""
import argparse
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
import torch
from threadpoolctl import threadpool_limits

from ..neural10_data import read_json, sha, write_json
from ..neural10_model import CubicGrid, load_model
from ..neural10_regular_fit import spline_nodes
from .data import FRAMES, load_noisy


def subdivision_masks(nodes, factor=4):
    # Coarse origin is two coarse cells below the fine origin.
    # Dyadic subdivision of the cardinal cubic B-spline. This is an
    # identity between coefficients, so no interpolation of *sampled* p occurs.
    mask = np.array([1., 4., 6., 4., 1.])/8
    dilated = np.zeros(9)
    dilated[::2] = mask
    kernel = np.r_[0., np.convolve(mask, dilated) if factor==4 else mask, 0.]
    fine = nodes + 2*factor
    parent = fine[:, :, None]//factor + np.arange(-1, 3)
    weights = kernel[np.clip(fine[:, :, None]-factor*parent+len(kernel)//2, 0, len(kernel)-1)]
    return parent, weights


def coarse_layout(model, nodes, factor=4):
    h = factor*model.grid.spacing
    grid = CubicGrid(model.grid.origin.numpy()-2*h, (np.array(model.grid.shape)+factor-1)//factor+6, h)
    # Include every parent with a nonzero subdivision weight. The compact mask
    # follows the occupied fine grid; no curvature stencils span empty rows.
    parent, weights = subdivision_masks(nodes,factor)
    active = np.zeros(grid.shape, bool)
    for i, j, k in np.ndindex(4, 4, 4):
        use = (weights[:, 0, i]*weights[:, 1, j]*weights[:, 2, k]) != 0
        active[parent[use, 0, i], parent[use, 1, j], parent[use, 2, k]] = True
    ix = np.column_stack(active.nonzero())
    lookup = np.full(grid.shape, -1, np.int32)
    lookup[active] = np.arange(len(ix), dtype=np.int32)
    return grid, lookup, ix


def curvature(lookup):
    """Sum of Hessian components at supported cardinal-grid knots."""
    size = int(lookup.max())+1
    gram = sparse.csr_matrix((size, size), dtype=np.float64)
    axes = np.eye(3, dtype=int)
    for a in range(3):
        for b in range(a, 3):
            step = axes[a]+axes[b]
            shape = np.array(lookup.shape)-step
            collect = lambda offset: lookup[tuple(slice(start, start+n) for start, n in zip(offset, shape))]
            ids = np.stack((collect(np.zeros(3, int)), collect(axes[a]), collect(axes[b]), collect(step)), -1)
            ids = ids[np.all(ids >= 0, axis=-1)]
            if not len(ids):
                continue
            diffs = sparse.csr_matrix((np.tile([1., -1., -1., 1.], len(ids)), ids.ravel(),
                                      np.arange(0, len(ids)*4+1, 4)), shape=(len(ids), size))
            gram += (1 if a == b else 2) * (diffs.T @ diffs)
    return gram


def prior(xyz, pressure, sites, spacing):
    """Weak affine continuation at exterior knots from their nearest samples."""
    tree = cKDTree(xyz)
    values = []
    for row in range(0, len(sites), 384):
        q = sites[row:row+384]
        dist, ix = tree.query(q, k=144, workers=2)
        radius = np.maximum(.35*spacing, dist[:, -1:])
        delta = (xyz[ix]-q[:, None, :])/radius[:, :, None]
        design = np.concatenate((np.ones((*delta.shape[:2], 1)), delta), axis=2)
        w = np.exp(-2*(dist/radius)**2)
        adj = (design*w[:, :, None]).transpose(0, 2, 1)
        gram = adj @ design
        gram[:, range(4), range(4)] += gram[:, :1, 0]*np.array([1.e-7, .035, .035, .035])
        values.append(np.linalg.solve(gram, adj @ pressure[ix])[:, 0])
    return np.vstack(values)


def normal_system(grid, lookup, xyz, pressure):
    size = int(lookup.max())+1
    gram = sparse.csr_matrix((size, size), dtype=np.float64)
    rhs = np.zeros((size, pressure.shape[1]), dtype=np.float64)
    # Assemble once in bounded-memory blocks, then reuse the small sparse
    # system for all iterations rather than keeping the full data matrix.
    for start in range(0, len(xyz), 32768):
        x = xyz[start:start+32768]
        idx, w = grid(torch.from_numpy(x))
        idx = lookup.ravel()[idx.numpy()]
        if (idx < 0).any():
            raise ValueError("A noisy measurement has outside-support coarse knots")
        design = sparse.csr_matrix((w.numpy().astype(np.float64).ravel(), idx.ravel(),
                                    64*np.arange(len(x)+1, dtype=np.int32)), shape=(len(x), size))
        gram += design.T @ design
        rhs += design.T @ pressure[start:start+len(x)]
    return gram, rhs


def solve(gram, rhs, reg, prior_values, args, fraction):
    ridge = args.ridge*fraction
    lhs = (gram + (args.penalty*fraction)*reg + sparse.eye(gram.shape[0], format="csr")*ridge).tocsr()
    rhs = rhs + ridge*prior_values
    c = prior_values.copy()
    residual = rhs-lhs@c
    inv = 1/lhs.diagonal()[:, None]
    z = residual*inv
    direction = z.copy()
    old = (z*residual).sum(0)
    for step in range(1, args.iterations+1):
        image = lhs @ direction
        alpha = old/np.maximum((direction*image).sum(0), 1.e-60)
        c += direction*alpha
        residual -= image*alpha
        if np.max(np.linalg.norm(residual, axis=0)/np.linalg.norm(rhs, axis=0)) < 3.e-7:
            break
        z = residual*inv
        new = (residual*z).sum(0)
        direction = z + direction*(new/np.maximum(old, 1.e-60))
        old = new
    return c, dict(steps=step, relative_residual=(np.linalg.norm(residual,axis=0)/np.linalg.norm(rhs,axis=0)).tolist())


def dense_table(lookup, c):
    full = np.zeros((*lookup.shape, c.shape[1]), dtype=np.float32)
    full[lookup >= 0] = c[lookup[lookup >= 0]]
    return full


def refine(dense, nodes, factor=4):
    parent, weights = subdivision_masks(nodes,factor)
    fine = np.zeros((len(nodes), dense.shape[-1]))
    for i, j, k in np.ndindex(4, 4, 4):
        w = weights[:, 0, i]*weights[:, 1, j]*weights[:, 2, k]
        fine += w[:, None]*dense[parent[:, 0, i], parent[:, 1, j], parent[:, 2, k]]
    return fine.astype(np.float32)


def pointwise(grid, xyz, table, lookup=None):
    """Raw p and exact spatial derivatives in the anchor model, before outlet gating."""
    vals, derivs = [], []
    weights = torch.from_numpy(np.ascontiguousarray(table))
    for start in range(0, len(xyz), 1024):
        x = torch.tensor(xyz[start:start+1024], requires_grad=True)
        idx, w = grid(x)
        if lookup is not None:
            idx = lookup[idx].long()
        val = (weights[idx]*w[:, :, None]).sum(1)
        grad = [torch.autograd.grad(val[:, j].sum(), x, retain_graph=True)[0] for j in range(val.shape[1])]
        vals.append(val.detach().numpy())
        derivs.append(torch.stack(grad, 1).detach().numpy())
    return np.concatenate(vals), np.concatenate(derivs)


def diagnostics(xyz, obs, depth, ids, grid, dense, split_dense, model, original, args):
    rng = np.random.default_rng(args.seed+1)
    rows = []
    for lo, hi in ((0, .00005), (.00005, .0005), (.0005, np.inf)):
        available = np.flatnonzero((depth >= lo) & (depth < hi))
        rows.extend(rng.choice(available, min(4096, len(available)), replace=False))
    rows = np.array(rows)
    x = xyz[rows]
    vals, grad = pointwise(grid, x, dense.reshape(-1, 3))
    new, new_grad = pointwise(model.grid, x, model.coefficients[:, 0, :, 3].detach().numpy(), model.lookup)
    old, old_grad = pointwise(model.grid, x, original, model.lookup)
    halves = [pointwise(grid, x, d.reshape(-1,3)) for d in split_dense]
    np.testing.assert_allclose(new, vals, rtol=2.e-5, atol=4.e-6)
    np.testing.assert_allclose(new_grad, grad, rtol=2.e-4, atol=.012)
    lim = []
    for lo, hi in ((0, .00005), (.00005, .0005), (.0005, np.inf)):
        subset = (depth[rows]>=lo) & (depth[rows]<hi)
        def rms(field):
            return np.sqrt(np.mean(field[subset].astype(np.float64)**2, axis=0)).tolist()
        item = dict(points=int(subset.sum()), depth_lo_m=lo, depth_hi_m=hi if np.isfinite(hi) else None,
                    measured_p_residual_rms_B=rms(old-obs[rows]), measured_p_residual_rms_C=rms(new-obs[rows]))
        for key, g in (("B",old_grad),("C",new_grad)):
            norm = np.linalg.norm(g, axis=2)
            item[key+"_grad_norm_rms"] = rms(norm)
            item[key+"_grad_norm_percentiles_50_95_99_100"] = np.percentile(norm[subset],[50,95,99,100],axis=0).tolist()
        difference = halves[0][1]-halves[1][1]
        item["half_sample_gradient_difference_norm_rms"] = rms(np.linalg.norm(difference, axis=2))
        item["half_sample_p_difference_rms"] = rms(halves[0][0]-halves[1][0])
        lim.append(item)
    np.savez_compressed(args.out/"diagnostic_sites.npz", native_ids=ids[rows])
    return dict(frames=list(FRAMES), probes=len(rows), strata=lim, gradient_units="m/s^2",
                interpretation="No clean pressure or derivative is used. Split differences measure repeatability under spatial subsampling of noisy observations.",
                max_abs_coarse_to_fine=float(np.abs(new-vals).max()),
                max_abs_gradient_coarse_to_fine=float(np.abs(new_grad-grad).max()))


def fit(args):
    start = perf_counter()
    args.out.mkdir(exist_ok=False, parents=True)
    params = {k:str(v.resolve()) if isinstance(v, Path) else v for k,v in vars(args).items()}
    freeze = read_json(args.start.parent/"freeze.json")
    frozen_sha, manifest_sha = sha(args.start), sha(args.data/"manifest.json")
    if freeze["model_sha256"] != frozen_sha or freeze["noisy_manifest_sha256"] != manifest_sha:
        raise ValueError("Frozen noisy origin mismatch")
    cfgfile = dict(options=params, source_sha256=sha(Path(__file__)), source_model_sha256=frozen_sha,
        noisy_manifest_sha256=manifest_sha, frames=list(FRAMES),
        hypothesis="Coarser pressure anchor coefficients suppress noise in spatial gradients entering momentum residuals.",
        algorithm="Uniform cubic B-spline on geometry-supported knots, Hessian curvature and weak local-affine prior; exact dyadic refinement into the existing anchor banks.")
    write_json(args.out/"config.json",cfgfile)
    copyfile(__file__,args.out/"smooth_pressure_at_run.py")
    torch.set_num_threads(2)
    model = load_model(args.start, "cpu")
    if model.config.get("noisy_manifest_sha256") != manifest_sha or tuple(model.config["frames"]) != FRAMES:
        raise ValueError("Only registered noisy three-frame models are supported")
    xyz, values, depth, ids, _, frames = load_noisy(args.data)
    p = np.ascontiguousarray(values[:,:,3])
    del values
    with torch.no_grad():
        original = model.coefficients[:,0,:,3].numpy().copy()
        if not np.array_equal(original, model.coefficients[:,1,:,3].numpy()):
            raise ValueError("Expected identical anchor pressure in both banks")
        before = model.coefficients[:,:,:,:3].numpy().copy()
    nodes, _ = spline_nodes(model)
    factor=getattr(args, "factor", 4)
    grid, lookup, ix = coarse_layout(model, nodes, factor)
    sites = grid.origin.numpy()+grid.spacing*ix
    reg = curvature(lookup)
    print(f"Coarse active knots {len(ix)}, observations per frame {len(xyz)}", flush=True)
    perm = np.random.default_rng(args.seed).permutation(len(xyz))
    subsets = np.array_split(perm, 2)
    matrices, targets, split_dense, histories = [], [], [], []
    for part, selected in enumerate(subsets):
        split_x, split_p = xyz[selected], p[selected]
        gram, rhs = normal_system(grid, lookup, split_x, split_p)
        local = prior(split_x, split_p, sites, grid.spacing)
        coeff, history = solve(gram, rhs, reg, local, args, len(selected)/len(xyz))
        matrices.append(gram)
        targets.append(rhs)
        split_dense.append(dense_table(lookup, coeff))
        histories.append(history)
        print(f"Half {part+1} fitted, {perf_counter()-start:.1f}s", flush=True)
    local = prior(xyz, p, sites, grid.spacing)
    coeff, total_history = solve(matrices[0]+matrices[1], targets[0]+targets[1], reg, local, args, 1.)
    dense = dense_table(lookup, coeff)
    with torch.no_grad():
        model.coefficients[1:,:,:,3] = torch.from_numpy(refine(dense, nodes, factor))[:,None,:]
    if not np.array_equal(before, model.coefficients[:,:,:,:3].detach().numpy()):
        raise ValueError("A velocity coefficient changed")
    diag = diagnostics(xyz, p, depth, ids, grid, dense, split_dense, model, original, args)
    diag.update(half_fits=histories, all_observations_fit=total_history, velocity_coefficients_unchanged=True,
                coarse_spacing_m=grid.spacing, coarse_active=len(ix))
    write_json(args.out/"diagnostics.json", diag)
    model.config.update(pressure_anchor_spacing=grid.spacing, pressure_anchor_fit="noisy_dyadic_cubic_hessian")
    model.save(args.out/"anchors.pt")
    write_json(args.out/"freeze.json",dict(model_sha256=sha(args.out/"anchors.pt"),
        config_sha256=sha(args.out/"config.json"),noisy_manifest_sha256=manifest_sha,source_sha256=frozen_sha,
        observations_per_frame=len(xyz),coarse_pressure_nodes=len(ix),elapsed_s=perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--penalty", type=float, default=8.)
    parser.add_argument("--factor", type=int, choices=(2,4), default=argparse.SUPPRESS)
    parser.add_argument("--ridge", type=float, default=.25)
    parser.add_argument("--iterations", type=int, default=260)
    parser.add_argument("--seed", type=int, default=20261127)
    args = parser.parse_args()
    if min(args.penalty, args.ridge, args.iterations) <= 0:
        parser.error("Positive regularization and iteration count required")
    with threadpool_limits(1):
        fit(args)
