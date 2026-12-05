"""Re-extract only the two endpoint fields on the winner's registered extra geometry."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from .neural10_data import ROOT, SOURCE, sha, write_json
from examples.navier_stokes_aorta.three_frame_prepare import NATIVE, read_mesh


SPATIAL_SHA = "7604158803fe79ae260ce8aab52090132a245697f5164fb20352a59f37c13736"


def prepare(geometry,destination):
    if sha(geometry)!=SPATIAL_SHA:
        raise ValueError("Expected the pre-registered 435715 geometry-only additional vertex identities")
    destination.mkdir(parents=True,exist_ok=False)
    spatial=destination/"spatial_ids.npz"
    shutil.copyfile(geometry,spatial)
    with np.load(spatial,allow_pickle=False) as z:
        if set(z.files)!={"point_id","xyz","distance_m"}:
            raise ValueError("The geometry file must be free of field arrays")
        ids,xyz,depth=z["point_id"],z["xyz"],z["distance_m"]
    with np.load(SOURCE/"dense/spatial_ids.npz",allow_pickle=False) as z:
        if np.intersect1d(z["point_id"],ids).size:
            raise ValueError("Additional vertex IDs overlap the base split")
    if len(np.unique(ids))!=435715 or not np.isfinite(xyz).all() or not np.all(depth>0):
        raise ValueError("Invalid additional geometry")
    files={spatial.name:sha(spatial)}
    sources=[]
    for frame in (410,420):
        path=NATIVE/f"inner/source_{frame/100:.2f}.vtu"
        mesh=read_mesh(path,fields=("U","p"))
        if not np.array_equal(mesh.points[ids],xyz):
            raise ValueError("Endpoint native geometry changed")
        y=np.column_stack((mesh.point_data["U"][ids],mesh.point_data["p"][ids]))
        if not np.isfinite(y).all():
            raise ValueError("Nonfinite endpoint observation")
        out=destination/f"frame_{frame}.npz"
        np.savez_compressed(out,frame_id=np.full(len(ids),frame,"i2"),point_id=ids,uvwp=y)
        files[out.name]=sha(out)
        sources.append(dict(frame_id=frame,path=str(path.relative_to(ROOT)),arrays=["PointData/U","PointData/p"]))
        del mesh
    write_json(destination/"manifest.json",dict(mode="two",frames=[410,420],point_count=len(ids),sources=sources,
               files=files,base_spatial_sha256=sha(SOURCE/"dense/spatial_ids.npz"),
               geometry_source_sha256=SPATIAL_SHA,source_sha256=sha(Path(__file__)),
               geometry_selection="Geometry only, identical to the 20261120 extra split with historical control exclusions."))
    print(f"Re-extracted {len(ids)} additional vertices at 4.10 and 4.20 s",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("geometry",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    prepare(a.geometry,a.destination)
