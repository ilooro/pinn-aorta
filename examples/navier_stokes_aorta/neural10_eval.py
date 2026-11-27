"""Evaluate one frozen autonomous xyzt -> uvwp checkpoint against the fixed CFD controls."""
import argparse
import importlib
import inspect
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import torch

from . import anchor_evaluate as paired
from . import efficient_evaluate as ev
from .target_evaluate import C_PATH, DATA, GEOMETRY, REGIONS, ROOT, SPLIT, WALL


PROTOCOL = Path(__file__).with_name("neural10_protocol.json")
EVAL_CACHE = ev.REPO / "artifacts/autonomous_pinn_20261120/evaluation_only"
HISTORICAL_METRICS = ev.REPO / "artifacts/target10/final/field_metrics_by_frame.csv"
HISTORICAL_DIGEST = "e38163ed926c9f2ad668f6858b3fe6c75646e4377cfa38d0cd0e0b9d841b5bbf"
POPULATIONS = ("native_lumen", "projected_test", "native_wall")


def checked_protocol(*, require_c=True):
    """Check field controls and gauge, plus C-specific files when predicting C."""
    spec = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    c_run = C_PATH.parents[1]
    c_scale_dir = DATA / "scalers"
    for name, expected in spec["sha256_relative_to_multipinn"].items():
        path = (ev.REPO / name).resolve()
        if not require_c and (path.is_relative_to(c_run) or path.is_relative_to(c_scale_dir)):
            continue
        if ev.digest(path) != expected:
            raise ValueError(f"Registered evaluation input changed: {name}")
    mapping = {int(round(float(node.attrib["timestep"]) * 100)): node.attrib["file"]
               for node in ET.parse(ROOT / "plots/source_dense_4.10_4.20/inner.pvd").iter("DataSet")}
    if mapping != {f: f"inner/source_{f/100:.2f}.vtu" for f in ev.FRAMES}:
        raise ValueError("CFD frame IDs and physical times disagree")
    if sorted(spec["hidden_frame_ids"] + spec["train_frame_ids"]) != list(ev.FRAMES):
        raise ValueError("Registered frames disagree with the CFD series")
    return spec


def write_json(path, data, mode="x"):
    with path.open(mode, encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False, ensure_ascii=False)


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def reference(frame, xyz, split, geometry, regions, wall, directory):
    # Only this evaluation process can materialize/read the compact truth cache.
    # Check both source identities and the cache payload before a repeated score.
    paths = [ROOT / f"plots/source_dense_4.10_4.20/inner/source_{frame/100:.2f}.vtu",
             DATA / f"data_inner/field_{frame/100:g}.vtp"]
    sources = {str(p.relative_to(ROOT)): [p.stat().st_size, p.stat().st_mtime_ns] for p in paths}
    manifest = directory / f"{frame}.json"
    store = directory / f"{frame}.npz"
    if manifest.is_file() and store.is_file():
        item = json.loads(manifest.read_text(encoding="utf-8"))
        if item["sources"] == sources and ev.digest(store) == item["sha256"]:
            return load_npz(store)
    truth = {}
    for name, coords, field in paired.field_sets(ROOT, DATA, frame, split, geometry, regions, wall):
        if not np.array_equal(coords, xyz[name]) or not np.isfinite(field).all():
            raise ValueError(f"Reference failed verification at {frame}: {name}")
        truth[name] = field
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        data = Path(tmp) / store.name
        info = Path(tmp) / manifest.name
        np.savez(data, **truth)
        write_json(info, {"sources": sources, "sha256": ev.digest(data)})
        os.replace(data, store)
        os.replace(info, manifest)
    return truth


def result_rows(name, frame, dataset, pred, truth, regions, wall):
    for band, mask in paired.masks(dataset, wall, regions):
        obs = truth[mask].astype(np.float64, copy=False)
        est = pred[mask]
        if not len(obs) or not np.isfinite(est).all():
            raise ValueError(f"Invalid evaluation data for {dataset}/{band} at {frame}")
        row = ev.metrics(ev.errors(obs, est))
        yield dict(model=name, dataset=dataset, band=band, frame_id=frame, time_s=frame/100,
                   subset="known" if frame in ev.ANCHORS else "hidden",
                   U_pct=float(row["U_relative_l2"]*100), p_pct=float(row["p_relative_l2"]*100),
                   p_mean_bias=float(np.mean(est[:, 3]-obs[:, 3])), **row)


def registered_c(frames, datasets):
    # These are metric sums from the identical registered controls, checkpoint
    # and gauge. A fresh C run can always be requested with --rerun-c.
    import csv

    # The original CSV used CRLF. Git stores the same registered rows with LF.
    git_lf_sha256 = "cee9bff7d4f2e36f0bab05a74a13b0733765494210b3b56b2c5b33a81b37f1dd"
    if ev.digest(HISTORICAL_METRICS) not in {HISTORICAL_DIGEST, git_lf_sha256}:
        raise ValueError("Previously paired C score changed; use --rerun-c")
    with HISTORICAL_METRICS.open(encoding="utf-8") as stream:
        for old in csv.DictReader(stream):
            frame = round(100*float(old["time_s"]))
            if (old["model"] != "C" or frame not in frames or old["dataset"] not in datasets
                    or old["band"] == "support_disjoint"):
                continue
            numeric = {k: float(v) for k, v in old.items() if k in ev.SUM_COLUMNS or k.endswith(("_rmse", "_relative_l2"))}
            numeric["n"] = int(numeric["n"])
            yield dict(model="C", dataset=old["dataset"], band=old["band"], frame_id=frame,
                       time_s=frame/100, subset=old["subset"],
                       U_pct=100*numeric["U_relative_l2"], p_pct=100*numeric["p_relative_l2"],
                       p_mean_bias=float(old["p_mean_bias"]), **numeric)


def decisions(rows, hidden, datasets):
    checks = {}
    for dataset in datasets:
        scores = [r for r in rows if r["band"] == "all" and r["dataset"] == dataset and r["subset"] == "hidden"]
        complete = sorted(r["frame_id"] for r in scores) == sorted(hidden)
        checks[dataset] = {
            "complete_hidden_series": complete,
            "all_hidden_frames_both_below_10": (all(r["U_pct"] < 10 and r["p_pct"] < 10 for r in scores)
                                                 if complete else None),
            "failed": [{"frame_id": r["frame_id"], "U_pct": r["U_pct"], "p_pct": r["p_pct"]}
                       for r in scores if r["U_pct"] >= 10 or r["p_pct"] >= 10],
        }
    return checks


def run(args):
    with_c_weights = args.reference_only or args.rerun_c
    series_dir = ROOT / "plots/source_dense_4.10_4.20"
    raw = ROOT / "data/Aorta_ryzhov_01_refined_raw"
    if args.from_raw:
        from reproduction.prepare_raw_vtk import ensure_mesh, ensure_series
        args.dependency = [*args.dependency, Path(inspect.getfile(ensure_mesh))]
        ensure_series(series_dir)
        ensure_mesh(raw, series_dir, "inner", 410)
        ensure_mesh(raw, series_dir, "aortaWall", 415)
    ev.prepare_geometry(ROOT, GEOMETRY)
    if not REGIONS.is_file():
        ev.prepare_wall_regions(ROOT, GEOMETRY)
    spec = checked_protocol(require_c=with_c_weights)
    frames = tuple(sorted(set(args.frames)))
    datasets = ("native_lumen",) if args.primary_only else POPULATIONS
    if args.reference_only:
        cfg = C_PATH.parents[1] / "used_config.yaml"
        name, checkpoint = "C", C_PATH
        loader = ev.PhysicalC
    else:
        name, checkpoint, cfg = args.name, args.checkpoint, args.config
        module, function = args.loader.split(":")
        loader = getattr(importlib.import_module(module), function)
    args.out.mkdir(parents=True, exist_ok=False)
    record = lambda f: ev.checkpoint_record(Path(f), ev.REPO)
    c_rows = not with_c_weights and not args.candidate_only
    baseline = "recomputed" if with_c_weights else "candidate only"
    if c_rows:
        baseline = "sha256-pinned historical C rows"
    freeze = dict(model=name, checkpoint=record(checkpoint), config=record(cfg),
                  protocol=record(PROTOCOL), loader=args.loader if name != "C" else "PhysicalC",
                  dependencies=[record(p) for p in sorted({Path(inspect.getfile(loader)), Path(__file__),
                                                           Path(paired.__file__), Path(ev.__file__), *args.dependency})],
                  frames=frames, populations=datasets, device=args.device, batch_size=args.batch_size,
                  baseline=baseline)
    write_json(args.out / "freeze.json", freeze)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    models = {}
    if name != "C":
        models[name] = loader(checkpoint, args.device)
    if name == "C" or args.rerun_c:
        models["C"] = ev.PhysicalC(C_PATH, DATA, args.device)
    for model in models.values():
        if hasattr(model, "eval"):
            model.eval()
    rows = list(registered_c(frames, datasets)) if c_rows else []
    geometry, regions, wall = (load_npz(p) for p in (GEOMETRY, REGIONS, WALL))
    xyz = {"native_lumen": geometry["sites"], "projected_test": regions["projected_xyz"], "native_wall": wall["points"]}
    if [len(xyz[k]) for k in POPULATIONS] != [23410, 100000, 2560]:
        raise ValueError("Unexpected registered control counts")
    split = torch.load(SPLIT, map_location="cpu", weights_only=True)
    cache = args.cache / ev.digest(PROTOCOL)
    for frame in frames:
        if args.from_raw:
            ensure_mesh(raw, series_dir, "inner", frame)
        truth = reference(frame, xyz, split, geometry, regions, wall, cache)
        for dataset in datasets:
            for label, model in models.items():
                pred = ev.predict(model, xyz[dataset], frame/100, args.device, args.batch_size)
                rows.extend(result_rows(label, frame, dataset, pred, truth[dataset], regions, wall))
        primary = next(r for r in reversed(rows) if r["model"] == name and r["dataset"] == spec["primary"] and r["band"] == "all" and r["frame_id"] == frame)
        print(f"{frame/100:.2f} s: U={primary['U_pct']:.4f}% p={primary['p_pct']:.4f}%", flush=True)
    if record(checkpoint) != freeze["checkpoint"] or record(cfg) != freeze["config"]:
        raise ValueError("Frozen checkpoint/config changed while scoring")
    rows.sort(key=lambda r: (r["frame_id"], r["dataset"], r["band"], r["model"]))
    ev.write_rows(args.out / "per_frame.csv", rows)
    _, aggregates = paired.summary(rows)
    ev.write_rows(args.out / "summary.csv", aggregates)
    outcome = {label: decisions([r for r in rows if r["model"] == label], spec["hidden_frame_ids"], datasets)
               for label in sorted({r["model"] for r in rows})}
    write_json(args.out / "decision.json", outcome)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="New score directory")
    p.add_argument("--reference-only", action="store_true", help="Freeze and evaluate C alone")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--config", type=Path)
    p.add_argument("--loader", help="MODULE:load_model, with signature (path, device)")
    p.add_argument("--name", default="PINN")
    p.add_argument("--frames", type=int, nargs="+", choices=ev.FRAMES, default=ev.FRAMES)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache", type=Path, default=EVAL_CACHE, help="Private reference cache for evaluation only")
    p.add_argument("--dependency", type=Path, action="append", default=[], help="Additional inference source to hash")
    p.add_argument("--from-raw", action="store_true", help="Convert missing native frames from legacy CFD during evaluation")
    p.add_argument("--candidate-only", action="store_true", help="Score only the PINN without historical C scores or C weights")
    p.add_argument("--rerun-c", action="store_true", help="Recompute model C on the exact same fields in this invocation")
    p.add_argument("--primary-only", action="store_true", help="Development score on the registered native volume")
    args = p.parse_args()
    if not args.reference_only and (not all((args.checkpoint, args.config, args.loader)) or args.name == "C"):
        p.error("Supply a named candidate, its checkpoint, configuration and loader, or --reference-only")
    if args.candidate_only and (args.rerun_c or args.reference_only):
        p.error("--candidate-only is incompatible with requesting C predictions")
    if args.batch_size < 1:
        p.error("--batch-size must be positive")
    run(args)
