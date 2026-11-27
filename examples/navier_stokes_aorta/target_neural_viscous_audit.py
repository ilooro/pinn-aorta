"""Verify frame provenance and complete collocation journals for the wall PINN."""
import argparse
import json
from pathlib import Path
import numpy as np
from .interval_training import DT
from .three_frame_prepare import REPO,sha
from .target_anchor import OLD


def inspect(root):
    config=json.loads((root/"config.json").read_text())
    frames=config["frames"]
    if frames not in ([410,420],[410,415,420]): raise ValueError("Unexpected training frames")
    excluded=np.array([i/100 for i in range(410,421) if i not in frames],"f4")
    with np.load(OLD/"data/stencil_mask.npz") as data: valid=data["layer_valid"]
    with np.load(OLD/"data/geometry.npz") as data: geom=data["layer_xyz"]
    journals=[];coords=[]
    with np.load(root/"collocation.npz") as samples:
        for j,segment in enumerate(config["segments"]):
            start,end=frames[j:j+2]
            archive=REPO/segment["archive"];run=REPO/segment["run"]
            with np.load(archive) as a:
                if list(a["frames"])!=[start,end] or str(a["trajectory_sha256"])!=sha(run/"fields.npy"):
                    raise ValueError("Viscous-direction archive belongs to a different interval")
                source_ids=a["train_indices"]
                with np.load(OLD/f"dense/native_{start}.npz") as first:
                    if not np.array_equal(first["xyz"][source_ids],a["xyz"]):
                        raise ValueError("Slope sites do not belong to the training pool")
            trajectory=json.loads((run/"config.json").read_text())
            if trajectory["first"]!=start or trajectory["end"]<end:
                raise ValueError("Wrong native initialization frame")
            ids=samples[f"segment{j}_id"];times=samples[f"segment{j}_t"]
            if not valid[ids].all() or len(np.unique(ids))!=len(ids):
                raise ValueError("Invalid spatial PDE sites")
            if times.shape!=(len(ids),config["draws"]):raise ValueError("Invalid time sampling")
            arms=times.reshape(-1,1)+np.array([0,DT,-DT],dtype="f4")
            if np.any(np.abs(arms[:,:,None]-excluded)<5e-7):raise ValueError("Prohibited stencil time")
            if arms.min()<np.float32(start/100) or arms.max()>np.float32(end/100):raise ValueError("Outside interval")
            for i in range(0,len(ids),128):
                coords.append(np.tile(geom[ids[i:i+128]],(config["draws"],1)))
            journals.append(dict(start=start,end=end,spatial_sites=len(ids),continuous_times=times.size,
                                 checked_temporal_stencil_arms=arms.size,viscous_stencil_train_centres=len(source_ids)))
    all_coords=np.concatenate(coords)
    with np.load(root/"split.npz") as s:
        a,b=s["training"],s["development"]
        if len(np.union1d(a,b))!=len(all_coords) or len(np.intersect1d(a,b)):
            raise ValueError("Overlapping or incomplete validation rows")
        x={tuple(v) for v in all_coords[a]};y={tuple(v) for v in all_coords[b]}
        if x&y:raise ValueError("Spatial leakage into independent physical validation")
    return dict(training=root.resolve().relative_to(REPO).as_posix(),frames=frames,seed=config["seed"],journal=journals,
                training_rows=len(a),validation_rows=len(b),training_sites=len(x),validation_sites=len(y),
                prohibited_cfd_collocation_hits=0,shared_validation_sites=0)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path);p.add_argument("runs",type=Path,nargs="+");a=p.parse_args()
    records=[inspect(r) for r in a.runs]
    with a.out.open("x") as f:json.dump(records,f,indent=2)
    print(f"Verified {len(records)} training runs")
