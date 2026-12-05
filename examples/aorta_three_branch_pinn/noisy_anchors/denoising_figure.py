"""Post-freeze denoising diagnostics on observed native sites and anchor times."""
import argparse
import csv
from pathlib import Path

import numpy as np

from ..neural10_data import EDGES, read_json, sha, verify, write_json
from .data import FRAMES, load_noisy


SLICE_CENTER_M = -.075
SLICE_HALF_WIDTH_M = .0003
SAMPLE_SEED = 270215
SAMPLE_SIZE = 65536


def plot_slice(path, xyz, fields, time_s):
    """Use the same locations, marker footprint and physical scale for each column."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    fig, axes = plt.subplots(2, 3, figsize=(11.3, 7.0), sharex=True, sharey=True, layout="constrained")
    xy = xyz[:, :2].astype("f8") * 1000
    for col, title in enumerate(("Шумные наблюдения", "Восстановление PINN", "Исходное CFD")):
        axes[0, col].set_title(title, fontsize=13)
    for row, (cmap, label) in enumerate((("viridis", "|U|, м/с"), ("magma", "p/ρ, м²/с²"))):
        v = [np.linalg.norm(field[:, :3], axis=1) if row == 0 else field[:, 3] for field in fields]
        vmin = 0. if row == 0 else min(x.min() for x in v)
        vmax = max(x.max() for x in v)
        scale = Normalize(vmin=vmin, vmax=vmax)
        for col, values in enumerate(v):
            ax = axes[row, col]
            points = ax.scatter(xy[:, 0], xy[:, 1], c=values, norm=scale, cmap=cmap,
                                s=3.7, edgecolors="none", rasterized=True)
            ax.set_aspect("equal", adjustable="box")
            ax.margins(.025)
            if row == 1:
                ax.set_xlabel("x, мм")
            if col == 0:
                ax.set_ylabel("y, мм")
        fig.colorbar(points, ax=axes[row, :], label=label, shrink=.80, pad=.02)
    fig.suptitle(f"Опорный кадр {time_s:.2f} с, слой z = −75 ± 0,3 мм".replace(".", ","), fontsize=15)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def compare(y, ref):
    err = np.square(y.astype("f8") - ref)
    power = np.square(ref, dtype="f8")
    return dict(U_pct=100*np.sqrt(err[:, :3].sum()/power[:, :3].sum()),
                p_pct=100*np.sqrt(err[:, 3].sum()/power[:, 3].sum()),
                U_vector_rmse_m_s=np.sqrt(err[:, :3].sum()/len(err)),
                p_rmse_m2_s2=np.sqrt(err[:, 3].mean()))


def evaluate(run, data, out, device, batch):
    from examples.navier_stokes_aorta.efficient_evaluate import predict
    from ..neural_pinn.data import load_training
    from ..neural_pinn.eval_geometry import load_model
    import torch

    checkpoint = run / "model.pt"
    freeze = read_json(run / "freeze.json")
    verify(checkpoint, freeze["model_sha256"])
    verify(run / "config.json", freeze["config_sha256"])
    verify(data / "manifest.json", freeze["noisy_manifest_sha256"])
    out.mkdir(parents=True, exist_ok=False)
    geometry, noisy, depth, ids, _, frames = load_noisy(data)
    clean_xyz, clean, clean_depth, clean_ids, _, clean_frames = load_training("three")
    # Keep the observed-site comparison and the plotted plane identical for
    # both the original and the augmented measurement bundle.
    source_count=len(ids)
    common=slice(0,len(clean_ids))
    geometry,noisy,depth,ids=geometry[common],noisy[common],depth[common],ids[common]
    if not (tuple(frames) == tuple(clean_frames) == FRAMES
            and np.array_equal(ids, clean_ids) and np.array_equal(geometry, clean_xyz)
            and np.array_equal(depth, clean_depth)):
        raise ValueError("The reference and noisy observations have different point/frame identities")
    rows = np.sort(np.random.default_rng(SAMPLE_SEED).choice(len(ids), SAMPLE_SIZE, replace=False))
    slice_rows = np.flatnonzero(abs(geometry[:, 2] - SLICE_CENTER_M) <= SLICE_HALF_WIDTH_M)
    queries = np.union1d(rows, slice_rows)
    selected, section = np.searchsorted(queries, rows), np.searchsorted(queries, slice_rows)
    np.savez_compressed(out / "native_ids.npz", diagnostic_point_id=ids[rows], slice_point_id=ids[slice_rows])
    torch.set_num_threads(2)
    model = load_model(checkpoint, device)
    masks = [("all", np.ones(len(rows), dtype=bool))]
    edges = np.r_[0., EDGES, np.inf]
    for lo, hi in zip(edges, edges[1:]):
        mask = (depth[rows] >= lo) & (depth[rows] < hi)
        if mask.any():
            masks.append((f"{lo*1e6:.0f}-{hi*1e6:.0f}um", mask))
    stats = []
    with torch.inference_mode():
        for j, fid in enumerate(frames):
            result = predict(model, geometry[queries], fid/100, device, batch)
            for estimator, prediction in (("noisy_measurement", noisy[rows, j]), ("PINN", result[selected])):
                for name, mask in masks:
                    ix = rows[mask]
                    stats.append(dict(frame_id=fid, time_s=fid/100, estimator=estimator,
                                      band=name, n=len(ix), **compare(prediction[mask], clean[ix, j])))
            if fid == 415:
                plot_slice(out/"slice_415.png", geometry[slice_rows],
                           (noisy[slice_rows,j], result[section], clean[slice_rows,j]), fid/100)
    with (out / "on_observed_sites.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(stats[0]))
        writer.writeheader()
        writer.writerows(stats)
    verify(checkpoint, freeze["model_sha256"])
    write_json(out/"diagnostic.json", dict(checkpoint_sha256=freeze["model_sha256"],
        config_sha256=freeze["config_sha256"], noisy_manifest_sha256=sha(data/"manifest.json"),
        clean_frame_allowlist=list(FRAMES), native_population="Previously observed training sites common to the two densities.",
        total_measurement_sites_per_frame=source_count, common_original_sites=len(clean_ids),
        sample_seed=SAMPLE_SEED, sample_count=len(rows), slice_center_m=SLICE_CENTER_M,
        slice_half_width_m=SLICE_HALF_WIDTH_M, slice_count=len(slice_rows),
        slice_method="All native point observations in the slab, projected to x/y without interpolation. "
                     "All three columns use identical colour limits within each quantity.",
        metric="Relative L2 norm against clean CFD; all three velocities jointly; pressure unshifted.",
        device=device, native_ids_sha256=sha(out/"native_ids.npz"), script_sha256=sha(Path(__file__))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Frozen candidate directory")
    parser.add_argument("--data", type=Path, required=True, help="Noisy training bundle")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=2048)
    args = parser.parse_args()
    evaluate(args.run, args.data, args.out, args.device, args.batch)
