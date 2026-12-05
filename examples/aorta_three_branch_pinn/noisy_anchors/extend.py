"""Add distinct noisy native measurements without changing the first noise draw."""
import argparse
import hashlib
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
import torch
import vtk

from ..neural10_data import SOURCE, ROOT, read_json, sha, write_json
from examples.navier_stokes_aorta.three_frame_prepare import DATA, NATIVE, REPO, read_mesh, wall_dist
from .data import FRAMES
from .prepare import corrupt, error_summary


def geometry(old_ids, jet_quota, other_quota, rng):
    # Same native and projected supports as the registered 400k/835715 splits.
    specs = [(SOURCE/"data/spatial_ids.npz",("native_ids","dev_native_ids","layer_ids")),
             (DATA/"near_wall_c/validation_geometry.npz",("vertex_ids",)),
             (DATA/"near_wall_c/native_wall_interior_three_frames.npz",("vertex_ids",)),
             (REPO/"artifacts/efficient_geometry/sobol.npz",("ids",))]
    exclusions = []
    for path,names in specs:
        with np.load(path,allow_pickle=False) as z:
            exclusions.extend(z[k].ravel() for k in names)
    with np.load(specs[0][0],allow_pickle=False) as z:
        dev = z["dev_projected_ids"]
    test = torch.load(DATA/"index/test_indices_n100k_101t.pth",weights_only=True,map_location="cpu")["t4.10"].numpy()
    projected = read_mesh(DATA/"data_inner/field_4.1.vtp",fields=()).points.copy()
    mesh = read_mesh(NATIVE/"inner/source_4.10.vtu",fields=())
    reserve = np.zeros(mesh.n_points,dtype=bool)
    reserve[np.concatenate(exclusions)] = True
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(mesh)
    locator.BuildLocator()
    verts = vtk.vtkIdList()
    for pt in projected[np.union1d(test,dev)]:
        cell = locator.FindCell(pt)
        if cell < 0:
            nearest = vtk.reference(0)
            locator.FindClosestPoint(pt,[0.]*3,nearest,vtk.reference(0),vtk.reference(0.))
            cell = int(nearest)
        mesh.GetCellPoints(cell,verts)
        for i in range(verts.GetNumberOfIds()):
            reserve[verts.GetId(i)] = True
    expected = read_json(SOURCE/"dense/manifest.json")["spatial"]["excluded_ids_sha256"]
    actual = hashlib.sha256(np.flatnonzero(reserve).astype("int64").tobytes()).hexdigest()
    if actual != expected or reserve[old_ids].any():
        raise ValueError("Original registered spatial reserve differs")
    reserve[old_ids] = True
    ids = np.flatnonzero(~reserve)
    xyz = mesh.points[ids].copy()
    del locator,mesh,reserve
    exclude_xyz=[projected]+[read_mesh(NATIVE/f"{patch}/source_4.10.vtp",fields=()).points.copy()
                              for patch in ("outlet1","outlet2","inlet")]
    available=np.isinf(cKDTree(np.vstack(exclude_xyz)).query(xyz,distance_upper_bound=1e-7,workers=2)[0])
    window=(xyz[:,2]>=-.100)&(xyz[:,2]<=-.047)
    wall=read_mesh(NATIVE/"aortaWall/source_4.10.vtp",fields=()).clean().triangulate()
    chosen,depths=[],[]
    for mask,quota in ((window,jet_quota),(~window,other_quota)):
        order=rng.permutation(np.flatnonzero(available & mask))
        used=0
        for i in range(0,len(order),100000):
            take=order[i:i+100000]
            dist=wall_dist(xyz[take],wall)
            interior=dist>=1.e-5
            sel=take[interior][:quota-used]
            chosen.append(sel)
            depths.append(dist[interior][:len(sel)])
            used+=len(sel)
            if used==quota:
                break
        print(f"Selected {used}/{quota} additional native sites",flush=True)
    ix=np.concatenate(chosen)
    return xyz[ix],np.concatenate(depths).astype("f4"),ids[ix],actual


def main(args):
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(out)
    spec = read_json(args.data/"manifest.json")
    for file,digest in spec["sha256"].items():
        if sha(args.data/file)!=digest:
            raise ValueError(f"Original noisy file changed: {file}")
    with np.load(args.data/"spatial.npz",allow_pickle=False) as z:
        old_xyz,old_dep,old_ids=z["xyz"],z["distance_m"],z["point_id"]
    rng=np.random.default_rng(np.random.SeedSequence([20261127,1]))
    noise_rng=np.random.default_rng(np.random.SeedSequence([20261127,2]))
    xyz,dep,ids,reserve=geometry(old_ids,args.jet,args.other,rng)
    full_ids=np.r_[old_ids,ids]
    if len(np.unique(full_ids))!=len(full_ids):
        raise ValueError("Repeated measurement")
    with TemporaryDirectory(dir=out.parent) as temp:
        stage=Path(temp)/"bundle"
        stage.mkdir()
        for name in ("geometry.npz","outlet_gate.json"):
            copyfile(args.data/name,stage/name)
        np.savez(stage/"spatial.npz",xyz=np.vstack((old_xyz,xyz)),distance_m=np.r_[old_dep,dep],point_id=full_ids)
        audit={}
        for f in FRAMES:
            source=NATIVE/f"inner/source_{f/100:.2f}.vtu"
            mesh=read_mesh(source,("U","p"))
            if not np.array_equal(mesh.points[ids],xyz):
                raise ValueError("Measurement geometry moved")
            true=np.column_stack((mesh.point_data["U"][ids],mesh.point_data["p"][ids]))
            del mesh
            values=corrupt(true,noise_rng,.25)
            audit[str(f)]=dict(source=str(source.relative_to(ROOT)),source_sha256=sha(source),
                               additional_noise=error_summary(true,values))
            with np.load(args.data/f"frame_{f}.npz",allow_pickle=False) as z:
                if not np.array_equal(old_ids,z["point_id"]) or not np.all(z["frame_id"]==f):
                    raise ValueError("Original pairs changed")
                full=np.vstack((z["uvwp"],values))
            path=stage/f"frame_{f}.npz"
            np.savez(path,frame_id=np.full(len(full_ids),f,"i2"),point_id=full_ids,uvwp=full)
            with np.load(path,allow_pickle=False) as reread, np.load(args.data/path.name,allow_pickle=False) as old:
                if not np.array_equal(reread["uvwp"][:len(old_ids)],old["uvwp"]):
                    raise ValueError("Original noisy observation changed")
            print(f"Frame {f} frozen",flush=True)
        digests={p.name:sha(p) for p in sorted(stage.iterdir())}
        write_json(stage/"manifest.json",dict(spec,sha256=digests,native_points_per_frame=len(full_ids),
            base_noisy_manifest_sha256=sha(args.data/"manifest.json")))
        stage.rename(out)
    write_json(out.parent/(out.name+"_audit.json"),dict(frames=audit,existing_count=len(old_ids),
        additional_count=len(ids),original_noisy_values_preserved=True, registered_exclusions_sha256=reserve,
        selection_seed=[20261127,1],noise_seed=[20261127,2],initial_jet_quota=args.jet,initial_other_quota=args.other,
        axial_window_m=[-.100,-.047],noise="Independent Gaussian draw on additional sites, exactly 25% per field and frame. Original noisy array preserved, hence combined relative noise is also 25%.",
        selection_depends_on_fields=False,source_sha256=sha(Path(__file__)),manifest_sha256=sha(out/"manifest.json")))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--jet",type=int,default=650000)
    p.add_argument("--other",type=int,default=400000)
    main(p.parse_args())
