"""Export the registered geometry and independent inlet prescription without reading flow fields."""
import argparse
from pathlib import Path
import shutil

import numpy as np

from ..neural10_data import sha, verify, write_json
from ..neural10_regular_fit import INLET
from ..noisy_anchors.train import GEOMETRY_HASHES, JET_GEOM, SLOPE_GEOM
from .prepare import GEOMETRY, GEOMETRY_HASH


def export(out):
    out.mkdir(parents=True,exist_ok=False)
    for name,digest in GEOMETRY_HASH.items():
        verify(GEOMETRY/name,digest)
        shutil.copyfile(GEOMETRY/name,out/name)
    bank={}
    for name,path in (("jet",JET_GEOM),("whole",SLOPE_GEOM)):
        verify(path,GEOMETRY_HASHES[path])
        with np.load(path,allow_pickle=False) as src:
            for key in ("xyz","h"):
                bank[name+"_"+key]=src[key]
    np.savez(out/"stencils.npz",**bank)
    verify(INLET,"83212ebc8de367ea5e1e37e14bb6bbd44e229af5b4d7412cc8efbdf7a8ce9e39")
    shutil.copyfile(INLET,out/"transportProperties")
    write_json(out/"manifest.json",dict(sha256={p.name:sha(p) for p in sorted(out.iterdir())},
               source_stencils={str(k):v for k,v in GEOMETRY_HASHES.items() if k in (JET_GEOM,SLOPE_GEOM)},
               fields=[],base_count=835715,extended_count=1885715))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    export(p.parse_args().out)
