"""Paired aorta evaluation in physical units with a separate anchor-only mode.

--known-frames takes hundredths of seconds. --freeze verifies a selected
checkpoint before the final evaluation on all eleven frames. Paths in the
freeze file are absolute or relative to the multipinn repository root.
"""
import argparse
from collections import defaultdict
import importlib
import json
from pathlib import Path

import numpy as np
import torch

from .efficient_evaluate import (
    ANCHORS, C_RUN, FRAMES, REPO, SUM_COLUMNS, WALL_EDGES_UM, PhysicalC,
    checkpoint_record, digest, errors, interpolate_native, metrics, native_frame,
    predict, prepare_geometry, prepare_wall_regions, projected_frame, write_rows,
)


def summary(rows):
    """Keep pooled, arithmetic mean and worst-frame definitions distinct."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["model"], row["dataset"], row["band"], row["subset"]].append(row)
    pooled, reduction = [], []
    for key, items in sorted(groups.items()):
        label = dict(zip(("model", "dataset", "band", "subset"), key))
        sums = {c: sum(r[c] for r in items) for c in SUM_COLUMNS}
        row = metrics(dict(**label, **sums))
        row["p_mean_bias"] = sum(r["p_mean_bias"] * r["n"] for r in items) / row["n"]
        pooled.append(row)
        for field in ("U", "p"):
            metric = field + "_relative_l2"
            worst = max(items, key=lambda r: r[metric])
            reduction.append(dict(**label, field=field, frames=len(items),
                                  pooled_pct=100 * row[metric],
                                  mean_frame_pct=100 * np.mean([r[metric] for r in items]),
                                  worst_frame_pct=100 * worst[metric],
                                  worst_frame_time_s=worst["time_s"]))
    return pooled, reduction


def field_sets(root, data, frame, ids, geometry, regions, wall):
    xyz, reference = projected_frame(data, frame, ids)
    if not np.array_equal(xyz, regions["projected_xyz"]):
        raise ValueError(f"Projected site order changed in frame {frame}")
    mesh = native_frame(root, frame, with_fields=True)
    vertex = wall["vertex_ids"]
    if not np.array_equal(mesh.points[vertex], wall["points"]):
        raise ValueError(f"Native wall vertex order changed in frame {frame}")
    wall_ref = np.column_stack((mesh.point_data["U"][vertex], mesh.point_data["p"][vertex]))
    volume_ref = interpolate_native(mesh, geometry)
    return (
        ("projected_test", xyz, reference),
        ("native_lumen", geometry["sites"], volume_ref),
        ("native_wall", wall["points"], wall_ref),
    )


def masks(dataset, wall, regions):
    yield "all", slice(None)
    if dataset == "native_wall":
        for k, (lo, hi) in enumerate(zip(WALL_EDGES_UM, WALL_EDGES_UM[1:])):
            yield f"{lo}-{hi}um", wall["band"] == k
    else:
        yield "wall_lt_500um", regions[dataset]
        yield "wall_ge_500um", ~regions[dataset]


def model_specs(args, c_path):
    if not args.freeze:
        return args.model
    if args.model:
        raise ValueError("Final evaluation takes exactly the candidate in the freeze file")
    frozen = json.loads(args.freeze.read_text(encoding="utf-8-sig"))
    path = REPO / frozen["checkpoint"]
    if digest(path) != frozen["sha256"]:
        raise ValueError("Selected checkpoint changed after freeze")
    if digest(c_path) != frozen["reference_sha256"]:
        raise ValueError("Reference C checkpoint changed after freeze")
    if digest(args.freeze.parent / "config.json") != frozen["config_sha256"]:
        raise ValueError("Selected training configuration changed after freeze")
    source = Path(__file__).resolve().parent
    for filename, key in (("interval_protocol.json", "protocol_sha256"),
                          ("interval_protocol_amendment.md", "amendment_sha256")):
        if digest(source / filename) != frozen[key]:
            raise ValueError(f"Registered protocol changed after freeze: {filename}")
    for filename in ("anchor_evaluate.py", "interval_training.py", "interval_dense_spatial.py"):
        if digest(source / filename) != frozen["code_sha256"][filename]:
            raise ValueError(f"Evaluation or inference code changed after freeze: {filename}")
    return [(frozen["name"], frozen["loader"], path)]


def evaluate(args):
    root = args.root.resolve()
    data = root / "data/Aorta_ryzhov_01_refined"
    frames = FRAMES if args.freeze else sorted(set(args.known_frames))
    out = args.output
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a fresh evaluation directory: {out}")
    c_path = root / "results/grey" / C_RUN / "checkpoints/30000.pth"
    specs = model_specs(args, c_path)
    models = {"C": PhysicalC(c_path, data, args.device).eval()}
    records = {"C": checkpoint_record(c_path, root)}
    for name, loader, file in specs:
        if name in models:
            raise ValueError(f"Duplicate model name {name}")
        module, func = loader.split(":")
        path = Path(file).resolve(strict=True)
        models[name] = getattr(importlib.import_module(module), func)(path, args.device)
        if isinstance(models[name], torch.nn.Module):
            models[name].eval()
        records[name] = dict(loader=loader, **checkpoint_record(path, root))

    prepare_geometry(root, args.geometry)
    region_path = prepare_wall_regions(root, args.geometry)
    split_path = data / "index/test_indices_n100k_101t.pth"
    wall_path = data / "near_wall_c/validation_geometry.npz"
    split = torch.load(split_path, weights_only=True, map_location="cpu")
    with np.load(wall_path) as z:
        wall = dict(z)
    with np.load(args.geometry) as z:
        geometry = dict(z)
    with np.load(region_path) as z:
        regions = dict(z)
    if (len(np.unique(wall["vertex_ids"])) != 2560
            or not np.array_equal(np.bincount(wall["band"]), [512] * 5)):
        raise ValueError("Unexpected native near-wall reserve")

    out.mkdir(exist_ok=True, parents=True)
    manifest = dict(frames=list(frames), frame_unit="0.01 s", models=records,
                    split=checkpoint_record(split_path, root), geometry=checkpoint_record(args.geometry, root),
                    wall_regions=checkpoint_record(region_path, root), wall=checkpoint_record(wall_path, root),
                    units={"U": "m/s", "p": "m2/s2", "xyz": "m", "t": "s"},
                    gauge="OpenFOAM fixedValue p=0 on outlet1 and outlet2; no fitted offsets",
                    reference="Original PointData U,p from round-trip verified native VTU and projected VTP",
                    split_key="(frame in hundredths of seconds, projected point ID) from serialized test split",
                    device=args.device, batch_size=args.batch_size, torch_version=torch.__version__)
    if args.freeze:
        manifest["freeze"] = checkpoint_record(args.freeze, root)
    support_masks = {}
    if args.support_masks:
        manifest["support_masks"] = checkpoint_record(args.support_masks, root)
        with np.load(args.support_masks) as z:
            for name, length in (("projected_test", len(regions["projected_xyz"])),
                                 ("native_lumen", len(geometry["sites"]))):
                mask = z[name]
                if mask.shape != (length,) or mask.dtype != np.bool_ or not np.any(mask):
                    raise ValueError(f"Invalid train-support disjoint mask for {name}")
                support_masks[name] = mask
    (out / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows = []
    for frame in frames:
        field_data = field_sets(root, data, frame, split, geometry, regions, wall)
        for dataset, xyz, reference in field_data:
            truth = reference.astype(np.float64)
            if not np.isfinite(truth).all():
                raise ValueError(f"Nonfinite reference in {dataset} at {frame}")
            dataset_masks = list(masks(dataset, wall, regions))
            if frame in ANCHORS and dataset in support_masks:
                dataset_masks.append(("support_disjoint", support_masks[dataset]))
            for name, model in models.items():
                y = predict(model, xyz, frame / 100, args.device, args.batch_size)
                for band, mask in dataset_masks:
                    ref, est = truth[mask], y[mask]
                    row = metrics(errors(ref, est))
                    rows.append(dict(model=name, dataset=dataset, band=band,
                                     subset="known" if frame in ANCHORS else "hidden",
                                     time_s=frame / 100, **row,
                                     p_mean_bias=float(np.mean(est[:, 3] - ref[:, 3]))))
        print(f"Scored {frame / 100:.2f} s", flush=True)
    pooled, reduction = summary(rows)
    write_rows(out / "field_metrics_by_frame.csv", rows)
    write_rows(out / "field_metrics_pooled.csv", pooled)
    write_rows(out / "frame_summary.csv", reduction)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--known-frames", nargs="+", type=int, choices=ANCHORS)
    mode.add_argument("--freeze", type=Path)
    parser.add_argument("--model", nargs=3, action="append", default=[],
                        metavar=("NAME", "MODULE:LOADER", "CHECKPOINT"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=REPO.parent)
    parser.add_argument("--geometry", type=Path, default=REPO / "artifacts/efficient_geometry/sobol.npz")
    parser.add_argument("--support-masks", type=Path, help="Additional known-only disjoint-support check")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cuda.matmul.allow_tf32 = False
    evaluate(args)


if __name__ == "__main__":
    main()
