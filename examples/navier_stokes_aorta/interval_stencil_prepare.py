"""Compute FD spacing and verify every eligible spatial stencil on the allowed first mesh."""
import argparse
import json
from pathlib import Path

import numpy as np

from .three_frame_prepare import NATIVE, OUTPUT, read_mesh, sha, wall_dist


def prepare(data):
    dest = data/"stencil_mask.npz"
    if dest.exists():
        raise FileExistsError(dest)
    mesh = read_mesh(NATIVE/"inner/source_4.10.vtu")
    surfaces = [read_mesh(NATIVE/patch/"source_4.10.vtp").clean().triangulate()
                for patch in ("aortaWall", "inlet", "outlet1", "outlet2")]
    arrays, records = {}, {}
    with np.load(data/"geometry.npz") as geom:
        for kind in ("bulk","layer"):
            xyz = geom[kind+"_xyz"].astype("f4")
            depth = np.min([wall_dist(xyz, surface) for surface in surfaces], axis=0)
            h = (.27 * depth).clip(0, .000075).astype("f4")
            # Some exported volume cells are irregular or unrepresented in
            # nearby surface patches. Check the actual final float32 points.
            valid = h >= .000002
            todo = np.flatnonzero(valid)
            reduced = set()
            while len(todo):
                delta = np.eye(3, dtype=np.float32)[None] * h[todo, None, None]
                pos = xyz[todo,None]
                pts = np.concatenate((pos, pos+delta, pos-delta), axis=1)
                hit = mesh.find_containing_cell(pts.reshape(-1,3)).reshape(len(todo),7)
                bad = todo[(hit < 0).any(axis=1)]
                reduced.update(bad.tolist())
                h[bad] *= .5
                valid[bad] = h[bad] >= .000002
                todo = bad[valid[bad]]
            h[~valid] = 0
            arrays[kind+"_h_m"] = h
            arrays[kind+"_valid"] = valid
            records[kind] = dict(total=len(h), all_seven_inside=int(valid.sum()),
                                 reduced_site_count=len(reduced), excluded=int((~valid).sum()))
    np.savez_compressed(dest, **arrays)
    record = dict(geometry_sha256=sha(data/"geometry.npz"), stencil_sha256=sha(dest),
                  source="4.10 native volume geometry and 4 boundary patches, positions only",
                  spatial_order=["centre","+x","+y","+z","-x","-y","-z"], records=records)
    (data/"stencil_mask.json").write_text(json.dumps(record, indent=2),encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=OUTPUT)
    prepare(parser.parse_args().data)
