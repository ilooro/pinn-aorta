"""Prepare spatially stratified native PointData labels at three allowed times."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
import vtk

from .three_frame_prepare import DATA, EDGES, NATIVE, OUTPUT, REPO, ROOT, read_mesh, sha, wall_dist

FRAMES = (410, 415, 420)
SEED = 719212
VOXEL_M = .0004
N_BULK = 300_000
N_PER_BAND = 20_000


def balanced_ids(xyz, indices, count, rng):
    """Draw one random vertex per occupied voxel per round until count is reached."""
    if len(indices) < count:
        raise ValueError(f"Insufficient eligible sites: {len(indices)} for a quota of {count}")
    candidates = rng.permutation(indices)
    ijk = np.floor(xyz[candidates] / VOXEL_M).astype(np.int64)
    ijk -= ijk.min(axis=0)
    key = np.ravel_multi_index(ijk.T, ijk.max(axis=0) + 1)
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    start = np.flatnonzero(np.r_[True, np.diff(sorted_key) != 0])
    rank = np.arange(len(key)) - np.repeat(start, np.diff(np.r_[start, len(key)]))
    # Shuffle across cells before stable ranking to avoid a spatially biased last round.
    shuffle = rng.permutation(len(order))
    select = shuffle[np.argsort(rank[shuffle], kind="stable")[:count]]
    return candidates[order[select]]


def sample(output, prepared, sobol):
    src = prepared / "spatial_ids.npz"
    split = json.loads((prepared / "split.json").read_text(encoding="utf-8"))
    if sha(src) != split["digests"]["spatial_ids.npz"]:
        raise ValueError("Frozen train/development split changed")
    wall_reserve = DATA / "near_wall_c/validation_geometry.npz"
    old_train = DATA / "near_wall_c/native_wall_interior_three_frames.npz"
    with np.load(src) as ids, np.load(wall_reserve) as hold, np.load(sobol) as quad, np.load(old_train) as old:
        old_train_ids = old["vertex_ids"]
        dev_projected = ids["dev_projected_ids"]
        excluded = np.unique(np.concatenate([
            ids["native_ids"], ids["dev_native_ids"], ids["layer_ids"],
            hold["vertex_ids"], quad["ids"].ravel(), old_train_ids,
        ]))
    mesh = read_mesh(NATIVE / "inner/source_4.10.vtu")
    wall = read_mesh(NATIVE / "aortaWall/source_4.10.vtp").clean().triangulate()
    forbidden = [read_mesh(DATA / "data_inner/field_4.1.vtp").points.copy()]
    test_path = DATA / "index/test_indices_n100k_101t.pth"
    test_ids = torch.load(test_path, weights_only=True, map_location="cpu")["t4.10"].numpy()
    projection = forbidden[0][np.union1d(test_ids, dev_projected)]
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(mesh)
    locator.BuildLocator()
    support = np.zeros(mesh.n_points, dtype=bool)
    local_ids = vtk.vtkIdList()
    outside = 0
    for point in projection:
        cell_id = locator.FindCell(point)
        if cell_id < 0:
            # The projected dataset may contain points just outside. For these
            # use the nearest cell's complete support, conservatively reserving it.
            closest_cell = vtk.reference(0)
            locator.FindClosestPoint(point, [0.] * 3, closest_cell, vtk.reference(0), vtk.reference(0.))
            cell_id = int(closest_cell)
            outside += 1
        mesh.GetCellPoints(cell_id, local_ids)
        for j in range(local_ids.GetNumberOfIds()):
            support[local_ids.GetId(j)] = True
    excluded = np.union1d(excluded, np.flatnonzero(support))
    forbidden += [read_mesh(NATIVE / name / "source_4.10.vtp").points.copy()
                  for name in ("inlet", "outlet1", "outlet2")]
    rng = np.random.default_rng(SEED)
    available = np.ones(mesh.n_points, dtype=bool)
    available[excluded] = False
    cand_ids = rng.choice(np.flatnonzero(available), size=1_500_000, replace=False)
    xyz = mesh.points[cand_ids].copy()
    dist, _ = cKDTree(np.vstack(forbidden)).query(xyz, distance_upper_bound=1e-7, workers=4)
    separated = np.isinf(dist)
    xyz, cand_ids = xyz[separated], cand_ids[separated]
    print(f"Computing wall distance at {len(xyz):,} eligible candidates", flush=True)
    depth = wall_dist(xyz, wall)
    rows = [balanced_ids(xyz, np.flatnonzero(depth >= EDGES[-1]), N_BULK, rng)]
    for lo, hi in zip(EDGES, EDGES[1:]):
        rows.append(balanced_ids(xyz, np.flatnonzero((depth >= lo) & (depth < hi)), N_PER_BAND, rng))
    sel = rng.permutation(np.concatenate(rows))
    point_id = cand_ids[sel]
    if len(np.unique(point_id)) != len(point_id) or np.intersect1d(point_id, excluded).size:
        raise ValueError("Dense reserve intersects excluded vertex IDs")
    result = dict(point_id=point_id, xyz=xyz[sel], distance_m=depth[sel].astype("f4"),
                  is_wall_layer=depth[sel] < EDGES[-1])
    np.savez_compressed(output / "spatial_ids.npz", **result)
    provenance = dict(seed=SEED, voxel_edge_m=VOXEL_M,
                      quota={"bulk_ge_500um": N_BULK, "per_layer": N_PER_BAND,
                             "layer_edges_um": (EDGES*1e6).round().astype(int).tolist()},
                      method="Random rounds of one vertex per occupied Cartesian voxel within each stratum",
                      geometry="Coordinates, wall/cap geometry and split metadata only at sampling",
                      projection_separation_m=1e-7, eligible_after_geometric_exclusions=len(cand_ids),
                      unique_forbidden_native_ids=len(excluded),
                      projected_test_dev_sites=len(projection), projected_support_vertices=int(support.sum()),
                      projected_outside_nearest_cell_fallback=outside,
                      exact_exclusions=["official native wall vertex IDs", "all native Sobol cell supports",
                          "current native train, dev and PDE layer IDs", "previous native train IDs",
                          "containing cell supports of all projected official test and development sites",
                          "all projected points and cap vertices to 1e-7 m"],
                      excluded_id_sources={str(p.relative_to(ROOT)):sha(p)
                                           for p in (src, wall_reserve, sobol, test_path)},
                      old_native_train_id_sha256=hashlib.sha256(old_train_ids.tobytes()).hexdigest(),
                      excluded_ids_sha256=hashlib.sha256(excluded.tobytes()).hexdigest())
    return result, provenance


def prepare(output, prepared, sobol):
    tic = time.perf_counter()
    output.mkdir(exist_ok=False, parents=True)
    rows, provenance = sample(output, prepared, sobol)
    files = {"spatial_ids.npz": sha(output / "spatial_ids.npz")}
    sources = []
    for frame in FRAMES:
        path = NATIVE / "inner" / f"source_{frame/100:.2f}.vtu"
        mesh = read_mesh(path, ("U", "p"))
        idx = rows["point_id"]
        if not np.array_equal(mesh.points[idx], rows["xyz"]):
            raise ValueError(f"Native coordinates differ in frame {frame}")
        u, p = mesh.point_data["U"][idx], mesh.point_data["p"][idx]
        if not np.isfinite(u).all() or not np.isfinite(p).all():
            raise ValueError(f"Nonfinite labels in frame {frame}")
        out = output / f"native_{frame}.npz"
        np.savez_compressed(out, frame_id=np.full(len(idx), frame, dtype="i2"), U=u, p=p, **rows)
        files[out.name] = sha(out)
        sources.append(dict(frame_id=frame, time_s=frame/100, path=str(path.relative_to(ROOT)),
                            arrays=["PointData/U", "PointData/p"]))
        print(f"Prepared {out}, {len(idx):,} pairs", flush=True)
        del mesh
    meta = dict(allowed_frames=list(FRAMES), units={"xyz": "m", "U": "m/s", "p": "m2/s2"},
                sources=sources, spatial=provenance, files=files, elapsed_s=time.perf_counter()-tic)
    (output / "manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT.parent / "dense")
    parser.add_argument("--prepared", type=Path, default=OUTPUT)
    parser.add_argument("--sobol", type=Path, default=REPO / "artifacts/efficient_geometry/sobol.npz")
    args = parser.parse_args()
    prepare(args.output, args.prepared, args.sobol)
