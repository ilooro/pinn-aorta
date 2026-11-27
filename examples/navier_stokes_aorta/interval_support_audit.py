"""Freeze geometry-only controls with interpolants independent of all fitted native vertex IDs."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import vtk

from .three_frame_prepare import DATA, NATIVE, OUTPUT, REPO, read_mesh, sha


def record(kinds, indices, weights):
    """Count controls touched by a nonzero weight and their total weight."""
    rows = {}
    touched = np.zeros(len(indices), dtype=bool)
    nonzero = weights != 0
    for name, selected in kinds.items():
        shares = np.isin(indices, selected) & nonzero
        mass = (np.abs(weights)*shares).sum(axis=1)
        touched |= shares.any(axis=1)
        rows[name] = dict(unique_shared_vertices=len(np.unique(indices[shares])),
                          sites=int(shares.any(axis=1).sum()), max_abs_weight_sum=float(mass.max()),
                          mean_abs_weight_sum=float(mass.mean()))
    return ~touched, rows


def projected_support(mesh, xyz):
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(mesh)
    locator.BuildLocator()
    ids = np.full((len(xyz),mesh.GetMaxCellSize()), -1,dtype=np.int32)
    weights = np.zeros_like(ids,dtype=np.float64)
    located = np.zeros(len(xyz),dtype=bool)
    for i,point in enumerate(xyz):
        cell_id = locator.FindCell(point)
        if cell_id < 0:
            continue
        cell = mesh.GetCell(cell_id)
        count = cell.GetNumberOfPoints()
        w = [0.]*count
        inside = cell.EvaluatePosition(point,[0.]*3,vtk.reference(0),[0.]*3,vtk.reference(0.),w)
        if inside != 1 or not np.isclose(sum(w),1,atol=1e-7,rtol=0):
            continue
        ids[i,:count] = [cell.GetPointId(j) for j in range(count)]
        weights[i,:count] = w
        located[i] = True
    return ids,weights,located


def prepare(data, dense, out):
    if out.exists():
        raise FileExistsError(out)
    with np.load(data/"spatial_ids.npz") as a, np.load(dense/"spatial_ids.npz") as b:
        groups = dict(sparse=a["native_ids"],dense=b["point_id"])
    quad = REPO/"artifacts/efficient_geometry/sobol.npz"
    with np.load(quad) as z:
        volume, volume_record = record(groups,z["ids"],z["weights"])
    test_path = DATA/"index/test_indices_n100k_101t.pth"
    test_ids = torch.load(test_path,weights_only=True,map_location="cpu")["t4.10"].numpy()
    projected = read_mesh(DATA/"data_inner/field_4.1.vtp").points[test_ids]
    mesh = read_mesh(NATIVE/"inner/source_4.10.vtu")
    ids,weights,located = projected_support(mesh,projected)
    projection,projection_record = record(groups,ids,weights)
    projection &= located
    np.savez_compressed(out, projected_test=projection, native_lumen=volume)
    info = dict(note="True = every nonzero native interpolation coefficient disjoint from all native fit IDs",
                independent_variables="4.10 geometry and positional split metadata only",
                scope="Direct projection training IDs remain spatially distinct. The mask analyzes native-label support.",
                files={p.name:sha(p) for p in (out,quad,test_path)},
                fit_id_sources={str(p):sha(p) for p in (data/"spatial_ids.npz", dense/"spatial_ids.npz")},
                masks=dict(projected_test=dict(total=len(projection), retained=int(projection.sum()),
                           unresolved_support_excluded=int((~located).sum()), groups=projection_record),
                           native_lumen=dict(total=len(volume), retained=int(volume.sum()), groups=volume_record)))
    out.with_suffix(".json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print(json.dumps(info["masks"],indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=OUTPUT)
    p.add_argument("--dense", type=Path, default=OUTPUT.parent/"dense")
    p.add_argument("--output", type=Path, default=OUTPUT.parent/"support_masks.npz")
    a=p.parse_args()
    prepare(a.data,a.dense,a.output)
