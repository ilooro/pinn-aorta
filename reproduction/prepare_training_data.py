"""Rebuild this case's registered three-anchor data and geometry, without network weights."""
import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from scipy.spatial import cKDTree

from examples.navier_stokes_aorta import dense_native_prepare, efficient_evaluate
from examples.navier_stokes_aorta import interval_stencil_prepare, neural10_data, neural10_extra
from examples.navier_stokes_aorta import three_frame_prepare as prep
from examples.navier_stokes_aorta.neural_pinn.data import SOURCE_SHA, load_training


ART = prep.REPO / "artifacts"
BASE = ART / "aorta_20261119"
EXTRA = ART / "neural10_20261120/extra_observations"
HIST = json.loads(Path(__file__).with_name("registered_training_inputs.json").read_text(encoding="utf8"))
ANCHORS = (410, 415, 420)


def check(path, digest):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"SHA-256 mismatch at {path}: {actual} != {digest}")


def ensure_xml():
    from reproduction.prepare_raw_vtk import prepare_anchors
    prepare_anchors(prep.ROOT / "data/Aorta_ryzhov_01_refined_raw", prep.NATIVE)
    check(prep.NATIVE / "inner.pvd", HIST["pvd"])


def initial_rows(out):
    """Identify the original projected observation IDs from the original sample coordinates."""
    observed_path = prep.ROOT / "results/grey/FFNN_Constant_[4.1,4.2]_continuous_inlet_raw/train_error_points_initial.pth"
    scaler_path = prep.DATA / "scalers/pts_scaler_train_[4.1, 4.2].pth"
    observed = torch.load(observed_path, map_location="cpu", weights_only=True)
    scale = torch.load(scaler_path, map_location="cpu", weights_only=True)
    xyzt = (observed["points"] * scale["std"] + scale["mean"]).numpy()
    times = np.array(ANCHORS) / 100.
    frame = np.abs(xyzt[:, 3, None] - times).argmin(1)
    np.testing.assert_allclose(xyzt[:, 3], times[frame], atol=1e-6, rtol=0)
    train, _, _ = prep.load_index_splits(prep.DATA)
    ids = np.empty(len(xyzt), dtype=np.int64)
    for i, t in enumerate(times):
        allowed = train[f"t{t:.2f}"].numpy()
        xyz = prep.read_mesh(prep.DATA / f"data_inner/field_{t:g}.vtp", fields=()).points
        select = frame == i
        distance, nearest = cKDTree(xyz[allowed]).query(xyzt[select, :3])
        if distance.max() > 1e-7:
            raise ValueError(f"Historical observation coordinate outside split at {t:g}")
        ids[select] = allowed[nearest]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".partial.npz")
    np.savez_compressed(tmp, time_index=frame, point_id=ids, correction_fit=(ids*2654435761 % 1009) >= 101)
    check(tmp, HIST["files"]["efficient_warm/known_train_rows.npz"])
    tmp.replace(out)


def build_local():
    from argparse import Namespace
    ensure_xml()
    old_ids = ART / "efficient_warm/known_train_rows.npz"
    if not old_ids.exists():
        initial_rows(old_ids)
    check(old_ids, HIST["files"]["efficient_warm/known_train_rows.npz"])
    sobol = ART / "efficient_geometry/sobol.npz"
    efficient_evaluate.prepare_geometry(prep.ROOT, sobol)
    check(sobol, HIST["files"]["efficient_geometry/sobol.npz"])
    efficient_evaluate.prepare_wall_regions(prep.ROOT, sobol)
    # The old programs create full directories. Publish only complete new stages.
    BASE.mkdir(parents=True, exist_ok=True)
    if not (BASE / "data").exists():
        with TemporaryDirectory(dir=BASE) as tmp:
            stage = Path(tmp) / "data"
            prep.prepare_geometry(stage)
            interval_stencil_prepare.prepare(stage)
            stage.rename(BASE / "data")
    if not (BASE / "dense").exists():
        with TemporaryDirectory(dir=BASE) as tmp:
            stage = Path(tmp) / "dense"
            dense_native_prepare.prepare(stage, BASE / "data", sobol)
            stage.rename(BASE / "dense")
    if not EXTRA.exists():
        EXTRA.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=EXTRA.parent) as tmp:
            stage = Path(tmp) / "extra"
            neural10_extra.prepare(Namespace(out=stage, seed=201127, candidates=1100000,
                                             per_layer=32000, bulk=280000))
            generated = neural10_data.read_json(stage / "manifest.json")
            registered = HIST["extra_manifest"]
            for key, value in registered.items():
                if key != "code_sha256" and generated.get(key) != value:
                    raise ValueError(f"Regenerated extra observations differ in {key}")
            # Retain today's provenance next to the historical manifest required by the
            # original loader. Accept it only after comparing every binary file digest.
            for name, digest in registered["files"].items():
                check(stage / name, digest)
            (stage / "manifest.json").rename(stage / "manifest_generated.json")
            neural10_data.write_json(stage / "manifest.json", registered)
            check(stage / "manifest.json", SOURCE_SHA["three"][1])
            stage.rename(EXTRA)
    neural10_data.prepare(neural10_data.DEFAULT, "three")


def import_prepared(source):
    """Allow-list copy of already prepared local measurements, geometry and metadata."""
    source = source.resolve(strict=True)
    for name in (*HIST["files"], *HIST["metadata"]):
        dest, src = ART / name, source / name
        if name in HIST["files"]:
            check(src, HIST["files"][name])
        if dest.exists():
            if not os.path.samefile(src, dest):
                check(dest, neural10_data.sha(src))
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            interim = Path(tmp) / dest.name
            shutil.copyfile(src, interim)
            check(interim, neural10_data.sha(src))
            interim.rename(dest)


def verify():
    for name, digest in HIST["files"].items():
        check(ART / name, digest)
    check(prep.NATIVE / "inner.pvd", HIST["pvd"])
    check(prep.DATA / "near_wall_c/validation_geometry.npz", HIST["wall_geometry"])
    xyz, values, depth, ids, _, frames = load_training("three")
    if tuple(frames) != ANCHORS or values.shape != (835715, 3, 4):
        raise ValueError("Unexpected native training pair layout")
    with np.load(ART / "efficient_geometry/sobol.npz", allow_pickle=False) as sobol:
        if np.intersect1d(ids, sobol["ids"]).size:
            raise ValueError("Native Sobol control support overlaps training")
    with np.load(prep.DATA / "near_wall_c/validation_geometry.npz", allow_pickle=False) as wall:
        if np.intersect1d(ids, wall["vertex_ids"]).size:
            raise ValueError("Native wall reserve overlaps training")
    print(f"Verified {len(xyz):,} native sites x {len(frames)} frames; min wall distance {depth.min():.4g} m.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepared-artifacts", type=Path, help="Local allow-listed data/metadata from the project's artifacts folder")
    mode.add_argument("--check-only", action="store_true", help="Verify the current generated caches without writing")
    args = p.parse_args()
    if sys.platform != "win32" or prep.REPO.name != "multipinn":
        p.error("The registered historical file/manifest hashes use Windows and a checkout directory named multipinn")
    if args.prepared_artifacts:
        import_prepared(args.prepared_artifacts)
        ensure_xml()
    elif not args.check_only:
        build_local()
    verify()


if __name__ == "__main__":
    main()
