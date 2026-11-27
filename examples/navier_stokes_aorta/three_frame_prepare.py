"""Prepare frame-scoped observations and fixed geometry from the first allowed mesh.

Use --mode geometry, then --mode two, three or midpoint. The midpoint pack
contains development labels only. All field readers reject other frame IDs.
"""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree

from .dataset_indices import load_index_splits, load_pde_points, points_hash
from .inlet_profile import ContinuousInletProfile


REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
DATA = ROOT / "data/Aorta_ryzhov_01_refined"
NATIVE = ROOT / "plots/source_dense_4.10_4.20"
OUTPUT = REPO / "artifacts/aorta_20261119/data"
SEED = 20261119
MODES = {"two": (410, 420), "three": (410, 415, 420), "midpoint": (415,)}
EDGES = np.array([10, 25, 50, 100, 200, 500]) * 1e-6


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_mesh(path, fields=()):
    reader = pv.get_reader(path)
    reader.disable_all_point_arrays()
    reader.disable_all_cell_arrays()
    for field in fields:
        reader.enable_point_array(field)
    return reader.read()


def wall_dist(xyz, wall):
    return np.abs(pv.PolyData(xyz).compute_implicit_distance(wall)["implicit_distance"])


def native_ids(mesh, wall, projected, rng):
    # All criteria depend on positions. Reserve existing validation IDs before
    # sampling. Never open their field archive.
    with np.load(DATA / "near_wall_c/validation_geometry.npz") as reserve:
        excluded = reserve["vertex_ids"]
    candidates = rng.choice(mesh.n_points, 1_300_000, replace=False)
    candidates = np.setdiff1d(candidates, excluded)
    xyz = mesh.points[candidates]
    close = cKDTree(wall.points).query(xyz, distance_upper_bound=.001, workers=4)[0] < .001
    candidates, xyz = candidates[close], xyz[close]
    depth = wall_dist(xyz, wall)
    inside = (depth >= EDGES[0]) & (depth < EDGES[-1])
    candidates, xyz, depth = candidates[inside], xyz[inside], depth[inside]
    # Exclude cap vertices and coincident projected observation sites.
    forbidden_xyz = [projected]
    for part in ("inlet", "outlet1", "outlet2"):
        forbidden_xyz.append(read_mesh(NATIVE / part / "source_4.10.vtp").points)
    separate = cKDTree(np.vstack(forbidden_xyz)).query(xyz, workers=4)[0] > 1e-7
    candidates, depth = candidates[separate], depth[separate]
    groups = [np.flatnonzero((depth >= lo) & (depth < hi)) for lo, hi in zip(EDGES, EDGES[1:])]
    layer_count = min(2048, min(len(group) for group in groups) - 1536 - 128)
    if layer_count < 512:
        raise ValueError(f"Insufficient native reserve per wall layer: {list(map(len, groups))}")
    rows = np.stack([rng.choice(group, 1536 + 128 + layer_count, replace=False) for group in groups])
    arrays = {}
    for prefix, section in (("native", slice(0, 1536)), ("dev_native", slice(1536, 1664)),
                            ("layer", slice(1664, None))):
        sel = rows[:, section].ravel()
        arrays[prefix + "_ids"] = candidates[sel]
        arrays[prefix + "_depth"] = depth[sel]
    return arrays


def prepare_geometry(output):
    output.mkdir(parents=True, exist_ok=True)
    dest = output / "geometry.npz"
    if dest.exists() or (output / "spatial_ids.npz").exists():
        raise FileExistsError("Choose a fresh output or use the existing geometry.")
    rng = np.random.default_rng(SEED)
    mapping = {int(round(100*float(el.attrib["timestep"]))): el.attrib["file"]
               for el in ET.parse(NATIVE / "inner.pvd").iter("DataSet")}
    if mapping != {f: f"inner/source_{f/100:.2f}.vtu" for f in range(410, 421)}:
        raise ValueError("Unexpected CFD time/filename mapping")
    train, pde, test = load_index_splits(DATA)
    xyz = read_mesh(DATA / "data_inner/field_4.1.vtp").points.copy()
    if points_hash(xyz) != pde["cfd_points_sha256"]:
        raise ValueError("Projected coordinate order changed")
    pool = train["t4.10"].numpy()
    for t in ("t4.15", "t4.20"):
        if not np.array_equal(pool, train[t].numpy()):
            raise ValueError("Observations need a shared spatial reserve")
    # Historical IDs are metadata independent of field values. Exclude their
    # union from development so C has never fitted these observed locations.
    old_path = REPO / "artifacts/efficient_warm/known_train_rows.npz"
    with np.load(old_path) as old:
        old_ids = old["point_id"]
        old_frames = old["time_index"]
        if not np.isin(old_ids, pool).all():
            raise ValueError("Saved C pairs outside the pooled training split")
    dev = rng.choice(np.setdiff1d(pool, old_ids), 2048, replace=False)
    fit = rng.choice(np.setdiff1d(pool, dev), 26664, replace=False)
    if np.intersect1d(np.r_[fit, dev], test["t4.10"].numpy()).size:
        raise ValueError("Projected test overlap")
    native = read_mesh(NATIVE / mapping[410])
    wall = read_mesh(NATIVE / "aortaWall/source_4.10.vtp").clean().triangulate()
    ids = native_ids(native, wall, xyz, rng)
    ids.update(projected_ids=fit, dev_projected_ids=dev)
    bulk = load_pde_points(DATA, pde)
    bulk_ids = rng.choice(len(bulk), 40000, replace=False)
    bulk_ids = bulk_ids[native.find_containing_cell(bulk[bulk_ids]) >= 0]
    if len(bulk_ids) < 32768:
        raise ValueError("Insufficient interior collocation after checking 4.10 geometry")
    ids["bulk_ids"] = bulk_ids[:32768]
    faces = wall.faces.reshape(-1, 4)[:, 1:]
    tri = wall.points[faces]
    area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1).astype(float)
    wall_tri = tri[rng.choice(len(tri), 32768, p=area/area.sum())]
    rad = np.sqrt(rng.random((len(wall_tri), 1)))
    ang = rng.random((len(wall_tri), 1))
    wall_xyz = ((1-rad)*wall_tri[:, 0] + rad*(1-ang)*wall_tri[:, 1] + rad*ang*wall_tri[:, 2])
    def boundary(part, count):
        pts = read_mesh(DATA / ("inlet" if part == "inlet" else "outlet") / (part + "_sobol.vtp")).points
        return pts[rng.choice(len(pts), count, replace=False)]
    inlet = boundary("inlet", 8192)
    outlet = np.vstack([boundary(part, 4096) for part in ("outlet1", "outlet2")])
    profile = ContinuousInletProfile(DATA / "inlet/cont_param/transportProperties")
    table = profile.temporal_np
    use = (table[:, 0] >= 4.08) & (table[:, 0] <= 4.22)
    inlet_shape = profile.factor * profile.shape(inlet[:, 0], inlet[:, 1])
    np.testing.assert_allclose(inlet_shape*np.interp(4.123, table[:, 0], table[:, 1]),
                               profile.velocity_np(inlet[:, 0], inlet[:, 1], 4.123)[:, 2], atol=1e-12)
    np.savez_compressed(dest, bulk_xyz=bulk[ids["bulk_ids"]], layer_xyz=native.points[ids["layer_ids"]],
                        wall_xyz=wall_xyz.astype("f4"), wall_vertices=wall.points, wall_faces=faces,
                        inlet_xyz=inlet, outlet_xyz=outlet, inlet_shape=inlet_shape.astype("f4"),
                        inlet_times_s=table[use, 0], inlet_speed=table[use, 1])
    for key in ("native", "dev_native"):
        ids[key + "_xyz"] = native.points[ids[key + "_ids"]].copy()
    np.savez_compressed(output / "spatial_ids.npz", **ids)
    info = dict(seed=SEED, frame_id_unit="time_s * 100", frame_map=mapping,
                spatial_source="4.10 geometry only", native_reference="original U,p point arrays in verified binary copy",
                pressure="kinematic pressure m2/s2; supplied outlet p=0, no per-frame recentering",
                projected_xyz_source_sha256=pde["cfd_points_sha256"], old_ids_sha256=sha(old_path),
                assignment_files={name: sha(DATA / "index" / name) for name in (
                "train_indices_n100k_101t.pth", "test_indices_n100k_101t.pth", "pde_indices_n600k.pth")},
                projected_fit=len(fit), projected_dev=len(dev), native_fit=len(ids["native_ids"]),
                native_dev=len(ids["dev_native_ids"]), bulk=len(ids["bulk_ids"]), layer=len(ids["layer_ids"]),
                historical_train_distinct=[len(np.unique(old_ids[old_frames == i])) for i in np.unique(old_frames)],
                wall_layer_edges_um=(EDGES*1e6).round().astype(int).tolist(),
                inlet={"source": "inlet_refine/constant_last/transportProperties",
                       "sha256": sha(DATA / "inlet/cont_param/transportProperties"),
                       "law_sha256": sha(DATA / "inlet/cont_param/inlet_U"),
                       "formula": "U_z = inlet_shape * linear_interpolation(inlet_times_s,inlet_speed)"},
                digests={x.name: sha(x) for x in (dest, output/"spatial_ids.npz")})
    (output/"split.json").write_text(json.dumps(info, indent=2), encoding="utf8")
    print("Frozen geometry and spatial split", info["digests"], flush=True)


def write_frames(output, mode, dest):
    allowed = MODES[mode]
    info = json.loads((output / "split.json").read_text(encoding="utf8"))
    with np.load(output/"spatial_ids.npz") as src:
        ids = dict(src)
    if sha(output/"spatial_ids.npz") != info["digests"]["spatial_ids.npz"]:
        raise ValueError("Spatial split checksum mismatch")
    sources, written = [], {}
    for frame in allowed:
        t = frame / 100
        for kind in ("projected", "native"):
            path = (DATA / "data_inner" / f"field_{t:g}.vtp" if kind == "projected" else
                    NATIVE / "inner" / f"source_{t:.2f}.vtu")
            mesh = read_mesh(path, ("U", "p"))
            sources.append({"frame_id": frame, "path": str(path.relative_to(ROOT)), "arrays": ["U", "p"]})
            if kind == "projected" and points_hash(mesh.points) != info["projected_xyz_source_sha256"]:
                raise ValueError("Projected geometry changed")
            for prefix in (("dev_",) if mode == "midpoint" else ("", "dev_")):
                group = prefix + kind
                selected = ids[group + "_ids"]
                xyz = mesh.points[selected].copy()
                data = dict(frame_id=np.full(len(xyz), frame, dtype=np.int16), point_id=selected,
                            xyz=xyz, U=mesh.point_data["U"][selected], p=mesh.point_data["p"][selected])
                if kind == "native":
                    np.testing.assert_array_equal(xyz, ids[group + "_xyz"])
                    data["distance_m"] = ids[group + "_depth"]
                if not all(np.isfinite(arr).all() for arr in data.values()):
                    raise ValueError(f"Non-finite {kind} values at {t}")
                filename = dest / f"{group}_{frame}.npz"
                np.savez_compressed(filename, **data)
                written[filename.name] = sha(filename)
            del mesh
    (dest/"manifest.json").write_text(json.dumps(dict(mode=mode, allowed_frames=allowed,
        sources=sources, split_sha256=sha(output/"split.json"), files=written), indent=2), encoding="utf8")


def prepare_frames(output, mode):
    target = output / mode
    if target.exists():
        raise FileExistsError(target)
    with TemporaryDirectory(dir=output, prefix=".prepare-") as scratch:
        stage = Path(scratch)/mode
        stage.mkdir()
        write_frames(output, mode, stage)
        stage.rename(target)
    print("Prepared", target, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--mode", choices=("geometry", *MODES), required=True)
    args = parser.parse_args()
    if args.mode == "geometry":
        prepare_geometry(args.output)
    else:
        prepare_frames(args.output, args.mode)


if __name__ == "__main__":
    main()
