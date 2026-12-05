"""Train the final neural time correction directly on momentum and continuity."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .. import neural_mlp_jet_train as jet
from ..neural10_data import read_json, sha, verify, write_json
from ..noisy_anchors.train import GEOMETRY_HASHES, JET_GEOM, JET_LAYOUT, guard_reads
from ..simplified.field import GlobalFlow


def gated_checkpoint(net, cap):
    """Serialize the fitted field with the prescribed zero on both outlet caps."""
    config = dict(net.config, cap=cap, regional_floor=0.)
    if (config["zlo"], config["zhi"]) != (-.100, -.047):
        raise ValueError("The readout and training envelope differ")
    state = net.state_dict()
    field = GlobalFlow(config, state, net.active, net.jet_mlp.positions, net.jet_mlp.output_scale)
    keys = field.load_state_dict(state, strict=False)
    if set(keys.missing_keys) != {"cap.vertices", "cap.faces"} or keys.unexpected_keys:
        raise ValueError(keys)
    return dict(kind="global_anchor_pinn", config=config, state=field.state_dict())


def train(data, source, out, steps=1600, slabs=12, device="cuda", frame_period=48):
    started = perf_counter()
    manifest = data / "manifest.json"
    cap_file = data / "outlet_gate.json"
    freeze = source.with_name("freeze.json")
    reads = guard_reads([manifest, cap_file, source, freeze, JET_GEOM, JET_LAYOUT], out)
    obs = read_json(manifest)
    data_hash = sha(manifest)
    parent = read_json(freeze)
    if obs["frames"] != [410, 415, 420] or parent["noisy_manifest_sha256"] != data_hash:
        raise ValueError("Expected the slope fit for these three observations")
    verify(source, parent["model_sha256"])
    verify(cap_file, obs["sha256"][cap_file.name])
    for path in (JET_GEOM, JET_LAYOUT):
        verify(path, GEOMETRY_HASHES[path])
    cap = read_json(cap_file)
    with np.load(JET_GEOM) as geometry:
        xyz, h = geometry["xyz"], geometry["h"]
    # Outside the cap transition the physical pressure and all stencil values
    # equal those used by the sparse momentum operator.
    gap = float((xyz[:, 2] - h.ravel()).min() - np.max(np.asarray(cap["vertices"])[:, 2]))
    if gap <= cap["width_m"]:
        raise ValueError("The pressure gate intersects the physics stencils")

    options = argparse.Namespace(out=out, steps=steps, seed=20261123, device=device,
        slopes=source, layout=JET_LAYOUT, collocation=JET_GEOM, cold=True, teacher=None,
        subdivisions=slabs, time_samples=12 if frame_period else 10, frame_period=frame_period,
        rank=20, width=80, warm_steps=0,
        points=len(xyz), lr=.004, weak_radius_mm=1.35, weak_centres=8192,
        weak_neighbours=96, strong_fraction=.1, curl_weight=.3, save_every=100,
        resume=False, stop_after=-1)
    jet.run(options, registered_noisy_manifest=data_hash, checkpoint_factory=lambda net: gated_checkpoint(net, cap))
    with np.load(out / "physics_times.npz") as plan:
        times = plan["time_s"]
    counts = {f: int(np.sum(np.abs(times - f/100) < 1e-12)) for f in range(410, 421)}
    if min(counts.values()) < 1 or times.min() < 4.1-1e-12 or times.max() > 4.2+1e-12:
        raise ValueError("Incomplete physical time coverage")
    write_json(out / "freeze.json", dict(model_sha256=sha(out / "model.pt"),
        config_sha256=sha(out / "config.json"), source_sha256=sha(source),
        manifest_sha256=data_hash, exact_time_counts=counts, distinct_times=len(np.unique(times)),
        cap_stencil_z_gap_m=gap, elapsed_s=perf_counter()-started, numerical_reads=sorted(reads)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=1600)
    p.add_argument("--slabs", type=int, default=12)
    p.add_argument("--frame-period", type=int, default=48,
                   help="Use 12 queries and include all frame times every N segment pairs")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    if args.steps < 48 or args.slabs < 2:
        p.error("Use at least 48 steps and two subdivisions")
    train(args.data.resolve(), args.source.resolve(), args.out.resolve(), args.steps, args.slabs,
          args.device, args.frame_period)
