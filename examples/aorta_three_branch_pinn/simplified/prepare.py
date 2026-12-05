"""Make matched observation-only bundles on the baseline's reserved-point-disjoint geometry."""
import argparse
import shutil
from pathlib import Path

import numpy as np

from examples.navier_stokes_aorta.three_frame_prepare import NATIVE, read_mesh
from ..neural10_data import REPO, ROOT, sha, verify, write_json
from ..noisy_anchors.data import FRAMES
from ..noisy_anchors.prepare import corrupt, error_summary

GEOMETRY = ROOT / "results/noisy_anchors_20261127/data25plus"
DEFAULT_GEOMETRY = REPO / "artifacts/simplified_20261201/geometry"
BASE_COUNT = 835715
GEOMETRY_HASH = {
    "spatial.npz": "ec56d9641ed996f2751691ecd61b078dd4e26d23b6c7c356018f9a9628360b6b",
    "geometry.npz": "18ca682d521cbf2ab3707940ee45ad7bfd142ca1707fdf9bb39478743a5b06d9",
    "outlet_gate.json": "57d88ccc017dc92568284f61bc2c1fb58dd2fc404cceb9bac224f1ad79020c97",
}


def prepare(out, level, seed, extended_clean=False, geometry=DEFAULT_GEOMETRY):
    if not np.isfinite(level) or level < 0:
        raise ValueError("Expected finite nonnegative noise fraction")
    out.mkdir(parents=True, exist_ok=False)
    for name, digest in GEOMETRY_HASH.items():
        verify(geometry / name, digest)
    with np.load(geometry / "spatial.npz") as space:
        count = len(space["point_id"]) if level or extended_clean else BASE_COUNT
        xyz, depth, ids = (space[k][:count] for k in ("xyz", "distance_m", "point_id"))
    np.savez(out / "spatial.npz", xyz=xyz, distance_m=depth, point_id=ids)
    for name in ("geometry.npz", "outlet_gate.json"):
        shutil.copyfile(geometry / name, out / name)
    source_hashes = {410: "6f31917a5036df89a7260ab60ea1193ce5256702f3db5f47a356f6bc3ea1c971",
                     415: "3e463729fc120f86be7ba92ac11bc8cb2b966a2bae1b7ad528b7cf6d94a5dc79",
                     420: "40819f3cd5c0ebb66efd2e2f9f68674d8d737b42900225cd2e8a2cdcd6e71867"}
    sources = {}
    rng_base = np.random.default_rng(seed)
    rng_extra = np.random.default_rng(np.random.SeedSequence([seed, 2]))
    for frame in FRAMES:
        source = NATIVE / f"inner/source_{frame/100:.2f}.vtu"
        verify(source, source_hashes[frame])
        mesh = read_mesh(source, ("U", "p"))
        if not np.array_equal(mesh.points[ids], xyz):
            raise ValueError("Native reference coordinates changed")
        clean = np.column_stack((mesh.point_data["U"][ids], mesh.point_data["p"][ids])).astype("f4")
        del mesh
        obs = clean if not level else np.vstack((
            corrupt(clean[:BASE_COUNT], rng_base, level),
            corrupt(clean[BASE_COUNT:], rng_extra, level)))
        audit = error_summary(clean, obs)
        if not np.allclose([audit[k] for k in ("U_pct", "p_pct")], level*100, rtol=1e-6):
            raise ValueError(audit)
        sources[frame] = dict(source=str(source), sha256=source_hashes[frame], **audit)
        np.savez(out / f"frame_{frame}.npz", frame_id=np.full(count, frame, "i2"), point_id=ids, uvwp=obs)
    digests = {p.name: sha(p) for p in sorted(out.iterdir())}
    write_json(out / "manifest.json", dict(format="aorta_noisy_native_v1", frames=FRAMES,
               native_points_per_frame=count, channels=["u", "v", "w", "p/rho"],
               units=["m/s", "m/s", "m/s", "m2/s2"], sha256=digests))
    write_json(out.with_name(out.name + "_audit.json"), dict(level=level, seed=seed, sources=sources,
               geometry=GEOMETRY_HASH, base_count=BASE_COUNT))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--level", type=float, required=True)
    p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--extended-clean", action="store_true", help="Zero-noise control on the full noisy-study geometry")
    p.add_argument("--geometry", type=Path, default=DEFAULT_GEOMETRY)
    args = p.parse_args()
    prepare(args.out, args.level, args.seed, args.extended_clean, args.geometry)
