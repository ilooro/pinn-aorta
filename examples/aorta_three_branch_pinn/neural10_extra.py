"""Prepare additional disjoint native observations at the three registered times."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import vtk

from examples.navier_stokes_aorta.dense_native_prepare import balanced_ids
from .neural10_data import ROOT, SOURCE, sha, write_json
from examples.navier_stokes_aorta.three_frame_prepare import DATA, NATIVE, REPO, EDGES, read_mesh, wall_dist


def prepare(a):
    a.out.mkdir(parents=True,exist_ok=False)
    history = json.loads((SOURCE/"dense/manifest.json").read_text())
    native_mesh = lambda: read_mesh(NATIVE/"inner/source_4.10.vtu")
    mesh = native_mesh()
    with np.load(SOURCE/"data/spatial_ids.npz") as base, np.load(REPO/"artifacts/efficient_geometry/sobol.npz") as quad:
        with np.load(DATA/"near_wall_c/validation_geometry.npz") as wall, np.load(DATA/"near_wall_c/native_wall_interior_three_frames.npz") as old:
            forbidden = np.unique(np.concatenate([base["native_ids"],base["dev_native_ids"],base["layer_ids"],
                wall["vertex_ids"],quad["ids"].ravel(),old["vertex_ids"]]))
        test = torch.load(DATA/"index/test_indices_n100k_101t.pth",weights_only=True,map_location="cpu")["t4.10"].numpy()
        proj_ids = np.union1d(base["dev_projected_ids"],test)
    projected = read_mesh(DATA/"data_inner/field_4.1.vtp").points.copy()
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(mesh)
    locator.BuildLocator()
    reserve = np.zeros(mesh.n_points,dtype=bool)
    verts = vtk.vtkIdList()
    for pt in projected[proj_ids]:
        cid = locator.FindCell(pt)
        if cid < 0:
            closest = vtk.reference(0)
            locator.FindClosestPoint(pt,[0.]*3,closest,vtk.reference(0),vtk.reference(0.))
            cid = int(closest)
        mesh.GetCellPoints(cid,verts)
        for j in range(verts.GetNumberOfIds()):
            reserve[verts.GetId(j)] = True
    reserve[forbidden] = True
    digest = hashlib.sha256(np.flatnonzero(reserve).astype("int64").tobytes()).hexdigest()
    if digest != history["spatial"]["excluded_ids_sha256"]:
        raise ValueError("Reconstructed evaluation/development support differs from the registered reserve")
    with np.load(SOURCE/"dense/spatial_ids.npz") as z:
        reserve[z["point_id"]] = True
    rng = np.random.default_rng(a.seed)
    candidates = rng.choice(np.flatnonzero(~reserve),size=a.candidates,replace=False)
    xyz = mesh.points[candidates].copy()
    del locator,mesh
    blocked = [projected]+[read_mesh(NATIVE/f"{patch}/source_4.10.vtp").points.copy() for patch in ("outlet1","outlet2","inlet")]
    keep = np.isinf(cKDTree(np.vstack(blocked)).query(xyz,distance_upper_bound=1e-7,workers=1)[0])
    xyz,candidates = xyz[keep],candidates[keep]
    surface = read_mesh(NATIVE/"aortaWall/source_4.10.vtp").clean().triangulate()
    depth = wall_dist(xyz,surface)
    select = []
    for i,(lo,hi) in enumerate(zip(EDGES,[*EDGES[1:],np.inf])):
        pool = np.flatnonzero((depth>=lo)&(depth<hi))
        quota = a.bulk if np.isinf(hi) else a.per_layer
        select.append(balanced_ids(xyz,pool,min(len(pool),quota),rng))
    rows = rng.permutation(np.concatenate(select))
    ids = candidates[rows]
    xyz, depth = xyz[rows],depth[rows].astype("f4")
    np.savez_compressed(a.out/"spatial_ids.npz",point_id=ids,xyz=xyz,distance_m=depth)
    files = {"spatial_ids.npz":sha(a.out/"spatial_ids.npz")}
    for f in (410,415,420):
        mesh = read_mesh(NATIVE/f"inner/source_{f/100:.2f}.vtu",("U","p"))
        if not np.array_equal(mesh.points[ids],xyz):
            raise ValueError("Moving native evaluation mesh")
        vals = np.column_stack((mesh.point_data["U"][ids],mesh.point_data["p"][ids]))
        dest = a.out/f"frame_{f}.npz"
        np.savez_compressed(dest,frame_id=np.full(len(ids),f,"i2"),point_id=ids,uvwp=vals)
        files[dest.name] = sha(dest)
        del mesh
    write_json(a.out/"manifest.json",{"frames":[410,415,420],"point_count":len(ids),"seed":a.seed,
        "candidate_count":a.candidates,"per_layer":a.per_layer,"bulk":a.bulk,"registered_exclusions_sha256":digest,
        "base_spatial_sha256":sha(SOURCE/"dense/spatial_ids.npz"),"excluded_original_training":True,
        "points_per_geometric_band":[len(s) for s in select],"code_sha256":sha(Path(__file__)),"files":files})
    print(f"Prepared {len(ids)} additional training points per allowed frame",flush=True)


def extra_rows(path,frames,base_ids):
    info=json.loads((path/"manifest.json").read_text())
    if list(frames)!=info["frames"]:
        raise ValueError("Additional bundle must match the allowed frame set exactly")
    if list(frames)==[410,420]:
        from .neural10_extra_endpoints import SPATIAL_SHA
        if (info.get("mode")!="two" or info["point_count"]!=435715 or
                info.get("geometry_source_sha256")!=SPATIAL_SHA or
                info["files"].get("spatial_ids.npz")!=SPATIAL_SHA or
                set(info["files"])!={"spatial_ids.npz","frame_410.npz","frame_420.npz"} or
                [s["frame_id"] for s in info["sources"]]!=[410,420] or
                any(s["arrays"]!=["PointData/U","PointData/p"] or
                    ROOT/s["path"]!=NATIVE/f"inner/source_{s['frame_id']/100:.2f}.vtu"
                    for s in info["sources"])):
            raise ValueError("Additional endpoint bundle has unexpected files, sources, scope or geometry")
    for name,digest in info["files"].items():
        if sha(path/name)!=digest:
            raise ValueError(f"Additional input changed: {name}")
    with np.load(path/"spatial_ids.npz") as z:
        ids,depth,xyz=z["point_id"],z["distance_m"],z["xyz"]
    if np.intersect1d(base_ids,ids).size:
        raise ValueError("Additional native observations overlap base training data")
    y=[]
    for f in frames:
        with np.load(path/f"frame_{f}.npz") as z:
            if not np.all(z["frame_id"]==f) or not np.array_equal(z["point_id"],ids):
                raise ValueError("Additional native frame assignment mismatch")
            y.append(z["uvwp"])
    return xyz,np.stack(y,axis=1),depth,ids


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=201127)
    p.add_argument("--candidates",type=int,default=1100000)
    p.add_argument("--bulk",type=int,default=280000)
    p.add_argument("--per-layer",type=int,default=32000)
    prepare(p.parse_args())
