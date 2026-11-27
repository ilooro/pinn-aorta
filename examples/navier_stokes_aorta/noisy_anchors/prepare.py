"""One-time corruption of the three permitted snapshots; never used for fitting."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ..neural10_data import DEFAULT, EDGES, REPO, ROOT, read_json, sha, verify, write_json
from ..neural_pinn.data import EXTRA, FOLDERS, SOURCE_SHA, load_training
from ..neural_pinn.cap_gate import prepare_outlet_gate
from .data import FRAMES, GEOMETRY_KEYS, load_noisy


def squared_norm(x):
    return np.square(x, dtype="f8").sum()


def corrupt(clean, rng, level):
    out = np.empty(clean.shape, dtype="f4")
    for channels in (slice(0, 3), slice(3, 4)):
        target = clean[:, channels]
        draws = rng.standard_normal(target.shape)
        scale = level * np.sqrt(squared_norm(target) / squared_norm(draws))
        out[:, channels] = target + scale * draws
    return out


def error_summary(truth, noisy):
    diff = noisy.astype("f8") - truth
    return dict(n=len(truth),
                U_pct=float(100 * np.sqrt(squared_norm(diff[:, :3]) / squared_norm(truth[:, :3]))),
                p_pct=float(100 * np.sqrt(squared_norm(diff[:, 3]) / squared_norm(truth[:, 3]))),
                U_component_rms_m_s=np.sqrt(np.mean(diff[:, :3]**2, axis=0)).tolist(),
                p_rms_m2_s2=float(np.sqrt(np.mean(diff[:, 3]**2))))


def prepare(out, seed, relative):
    out = out.resolve()
    audit_path = out.parent / (out.name + "_noise_audit.json")
    if out.exists() or audit_path.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    if not np.isfinite(relative) or relative <= 0:
        raise ValueError("Expected a positive finite relative noise level")
    xyz, truth, depth, ids, geometry, frames = load_training("three")
    if tuple(frames) != FRAMES or set(geometry) != GEOMETRY_KEYS:
        raise ValueError("Unexpected frame list or geometry fields")
    proto = read_json(REPO / "examples/navier_stokes_aorta/neural10_protocol.json")
    protected = [("artifacts/efficient_geometry/sobol.npz", "ids"),
                 ("../data/Aorta_ryzhov_01_refined/near_wall_c/validation_geometry.npz", "vertex_ids")]
    for name, key in protected:
        verify(REPO / name, proto["sha256_relative_to_multipinn"][name])
        with np.load(REPO / name, allow_pickle=False) as a:
            if np.intersect1d(a[key], ids).size:
                raise ValueError("A native control vertex appears in the supervised samples")
    out.parent.mkdir(exist_ok=True, parents=True)
    rng = np.random.Generator(np.random.PCG64(seed))
    counts = {}
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "data"
        stage.mkdir()
        np.savez(stage / "spatial.npz", point_id=ids, xyz=xyz, distance_m=depth)
        np.savez(stage / "geometry.npz", **geometry)
        write_json(stage / "outlet_gate.json", prepare_outlet_gate(width_m=.0005))
        for j, frame in enumerate(FRAMES):
            noisy = corrupt(truth[:, j], rng, relative)
            np.savez(stage / f"frame_{frame}.npz", frame_id=np.full(len(ids), frame, "i2"),
                     point_id=ids, uvwp=noisy)
        digests = {p.name:sha(p) for p in sorted(stage.iterdir())}
        write_json(stage / "manifest.json",
                   dict(format="aorta_noisy_native_v1", frames=FRAMES,
                        native_points_per_frame=len(ids), channels=["u", "v", "w", "p/rho"],
                        units=["m/s", "m/s", "m/s", "m2/s2"], sha256=digests))
        _, restored, restored_depth, restored_ids, _, _ = load_noisy(stage)
        if not np.array_equal(restored_ids, ids) or not np.array_equal(restored_depth, depth):
            raise ValueError("Native IDs or wall distances changed during serialization")
        edges = np.r_[0., EDGES, np.inf]
        for j, frame in enumerate(FRAMES):
            score = error_summary(truth[:, j], restored[:, j])
            if not np.allclose([score["U_pct"], score["p_pct"]], 100*relative, rtol=1e-7, atol=0):
                raise ValueError(f"Stored noise differs from target at {frame}: {score}")
            bands = {}
            for left, right in zip(edges, edges[1:]):
                mask = (depth >= left) & (depth < right)
                label = f"{left*1e6:.0f}-{right*1e6:.0f}um"
                bands[label] = error_summary(truth[mask, j], restored[mask, j]) if mask.any() else {"n":0}
            counts[str(frame)] = dict(all_points=score, by_wall_distance=bands)
        stage.rename(out)
    source = read_json(DEFAULT / "three.json")
    extra = EXTRA / FOLDERS["three"]
    extra_files = read_json(extra / "manifest.json")["files"]
    field_inputs = {source["field_files"][str(f)]["path"]:source["field_files"][str(f)]["sha256"] for f in FRAMES}
    field_inputs.update({str((extra / f"frame_{f}.npz").relative_to(ROOT)):extra_files[f"frame_{f}.npz"]
                         for f in FRAMES})
    write_json(audit_path, dict(relative_noise=relative, seed=seed, generator="NumPy PCG64",
               method="Independent standard-normal draws per native point, component and frame. "
                      "Each realised vector velocity perturbation has a single scalar multiplier; "
                      "the pressure perturbation has another. No shift, clipping or filtering.",
               calculation="After float32 write/read, in float64; each ratio uses its original clean frame norm.",
               units="Physical m/s and kinematic pressure m2/s2; supplied zero at outlets",
               real_noise_percent=counts, actual_supervised_pairs=len(ids)*len(frames),
               native_reserved_overlap=0, native_exclusions=source["native_exclusions"],
               clean_field_allowlist=field_inputs, verified_base_manifest_sha256=SOURCE_SHA["three"][0],
               verified_extra_manifest_sha256=SOURCE_SHA["three"][1], noisy_manifest_sha256=sha(out/"manifest.json"),
               preparation_source_sha256=sha(Path(__file__)), numpy_version=np.__version__))
    print(f"Prepared {len(ids)} nodes x {len(frames)} noisy frames; audit {audit_path}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--relative", type=float, default=.25)
    a = p.parse_args()
    prepare(a.out, a.seed, a.relative)
