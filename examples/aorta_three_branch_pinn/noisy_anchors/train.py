"""Train the cold jet or joint three-branch PINN from a frozen noisy-only predecessor."""
import argparse
import os
import sys
from pathlib import Path
from time import perf_counter

from .. import neural_mlp_jet_train as jet
from ..neural10_data import REPO, ROOT, read_json, sha, verify, write_json
from ..neural_pinn import train as joint
from .data import load_noisy


GEOMETRY = REPO / "artifacts/neural10_20261120"
JET_GEOM = GEOMETRY / "jet_verified/collocation.npz"
JET_LAYOUT = GEOMETRY / "jet_verified/config.json"
SLOPE_GEOM = GEOMETRY / "slopes_verified/collocation.npz"
GEOMETRY_HASHES = {
    JET_GEOM: "ac1a673b7b2dbb94dc5f2637b6fca7eb9a04dde320999ff8b49dfe489dfa9952",
    JET_LAYOUT: "b4a7f4c236ef14a48b2b5859bfd31d85d573735dffe2f6cc481d37e5de4c074c",
    SLOPE_GEOM: "a1097b7f928a1e25404b4485cb6285ae71bc929e617ed1060f1e074afa552f3f",
}


def guard_reads(permitted, output):
    """Limit numerical workspace reads to declared stage inputs and its own outputs."""
    output = output.resolve()
    permitted = {p.resolve() for p in permitted}
    reads = set()
    data_suffixes = {".json",".npy",".npz",".pt",".pth",".ckpt",".vtu",".vtp",".vtk",
                     ".foam",".h5",".hdf5",".csv",".dat",".parquet",".stl",".vti",".yaml"}

    def check(event, args):
        if event != "open" or not isinstance(args[0], (bytes,str,Path)):
            return
        path = Path(os.fsdecode(args[0]))
        if path.suffix.lower() not in data_suffixes or args[2] & os.O_WRONLY:
            return
        path = path.resolve()
        if not path.is_relative_to(ROOT):
            return
        if path not in permitted and not path.is_relative_to(output):
            raise PermissionError(f"Undeclared workspace data in noisy training: {path}")
        reads.add(str(path.relative_to(ROOT)))

    sys.addaudithook(check)
    return reads


def run(a):
    start = perf_counter()
    wrapper_sha = sha(Path(__file__))
    noisy = a.noisy_data.resolve()
    manifest = noisy / "manifest.json"
    source = a.source.resolve()
    freeze = source.parent / "freeze.json"
    out = a.out.resolve()
    if out == source.parent or out == noisy:
        raise ValueError("Use a separate output directory")
    geometry = (JET_GEOM, JET_LAYOUT) if a.stage == "jet" else (JET_GEOM, SLOPE_GEOM)
    if a.stage == "jet" and a.whole_vessel:
        geometry += (SLOPE_GEOM,)
    files = [source, freeze, manifest, *geometry]
    if a.stage == "joint":
        files.extend(noisy / name for name in ("geometry.npz","spatial.npz","outlet_gate.json",
                     "frame_410.npz","frame_415.npz","frame_420.npz"))
    reads = guard_reads(files, out)
    manifest_sha = sha(manifest)
    parent = read_json(freeze)
    jet_sources = {"cold_jet", "regional_jet_distillation"}
    if parent["noisy_manifest_sha256"] != manifest_sha or (a.stage == "joint" and parent.get("stage") not in jet_sources):
        raise ValueError("Initializer is not a frozen noisy-only predecessor for the requested stage")
    verify(source, parent["model_sha256"])
    for path in geometry:
        verify(path, GEOMETRY_HASHES[path])

    common = dict(out=out, steps=a.steps, seed=a.seed, resume=a.resume, stop_after=a.stop_after,
                  noisy_data=noisy, noisy_manifest_sha256=manifest_sha, device=a.device)
    if a.stage == "jet":
        opt = argparse.Namespace(**common, source_sha=parent["model_sha256"],
            slopes=source, layout=JET_LAYOUT, collocation=JET_GEOM, teacher=None, cold=True,
            points=a.points, subdivisions=a.subdivisions, time_samples=12, midpoint_times=a.midpoints,
            rank=20, width=80, warm_steps=0, lr=.004, save_every=100)
        if a.weak_radius_mm > 0:
            opt.weak_radius_mm = a.weak_radius_mm
            opt.weak_centres = a.weak_centres
            opt.weak_neighbours = a.weak_neighbours
            opt.strong_fraction = a.strong_fraction
            if getattr(a,"curl_weight",0.):
                opt.curl_weight=a.curl_weight
        if a.whole_vessel:
            opt.extra_geometry = SLOPE_GEOM
        if getattr(a, "jet_spacing_mm", None) is not None:
            opt.jet_spacing_mm = a.jet_spacing_mm
        jet.run(opt, registered_noisy_manifest=manifest_sha)
    else:
        opt = argparse.Namespace(**common, source=source, source_sha=parent["model_sha256"],
            mode="three", main_rank=20, slope_rank=10, width=64, warm_steps=40,
            sites=a.sites, batch=a.batch, data_batch=a.data_batch, lr=a.lr,
            physics_weight=a.physics_weight, bc_weight=.04, wall_balanced=True, warm_cpu_rng=None,
            midpoint_times=a.midpoints, offgrid_times=not a.midpoints, outlet_gate_width=.0005)
        gate = noisy / "outlet_gate.json"
        verify(gate, read_json(manifest)["sha256"][gate.name])
        joint.main(opt, observation_loader=lambda: load_noisy(noisy), outlet_geometry=read_json(gate))
    if (out/"model.pt").exists():
        record = read_json(out/"freeze.json") if a.stage == "joint" else {}
        record.update(stage="cold_jet" if a.stage == "jet" else "joint_pinn",
            model_sha256=sha(out/"model.pt"), config_sha256=sha(out/"config.json"),
            noisy_manifest_sha256=manifest_sha, source_sha256=parent["model_sha256"],
            source_freeze_sha256=sha(freeze), wrapper_sha256=wrapper_sha, steps=a.steps,
            numerical_read_allowlist=[str(p.resolve().relative_to(ROOT)) for p in files],
            final_invocation_elapsed_s=perf_counter()-start,
            numerical_files_read=sorted(reads))
        write_json(out/"freeze.json", record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("jet","joint"))
    p.add_argument("--noisy-data", required=True, type=Path)
    p.add_argument("--source", type=Path, required=True, help="Frozen noisy slope model or cold noisy jet")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20261123)
    p.add_argument("--device", default="cuda")
    p.add_argument("--steps", type=int)
    p.add_argument("--midpoints", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int, default=-1)
    p.add_argument("--subdivisions", type=int, default=3, help="Jet intervals per 0.05 s half")
    p.add_argument("--points", type=int, default=54000, help="Jet collocation sites")
    p.add_argument("--whole-vessel", action="store_true", help="Extend spatial jet support over the full lumen")
    p.add_argument("--jet-spacing-mm", type=float, help="Choose a smaller cubic-grid spacing for the jet")
    p.add_argument("--weak-radius-mm", type=float, default=0.,
                   help="Gaussian quadrature bandwidth for jet PDE residuals in mm")
    p.add_argument("--weak-centres", type=int, default=8192)
    p.add_argument("--curl-weight", type=float, default=0., help="Additional weak interior vorticity constraint on momentum")
    p.add_argument("--weak-neighbours", type=int, default=96)
    p.add_argument("--strong-fraction", type=float, default=.10,
                   help="Pointwise PDE weight mixed with the spatially averaged residual")
    p.add_argument("--sites", type=int, default=2048, help="Joint collocation sites")
    p.add_argument("--batch", type=int, default=96, help="Joint physics batch")
    p.add_argument("--data-batch", type=int, default=256, help="Joint observation batch")
    p.add_argument("--lr", type=float, default=2e-5, help="Joint Adam learning rate")
    p.add_argument("--physics-weight", type=float, default=.025, help="Joint PDE loss weight")
    args = p.parse_args()
    if args.steps is None:
        args.steps = 1600 if args.stage == "jet" else 180
    if args.steps < 1 or args.batch < 11 or args.sites < 4 or args.points < 1 or args.data_batch < 4:
        p.error("Positive step count and valid spatial/temporal batch sizes required")
    if args.weak_radius_mm < 0 or not 0 <= args.strong_fraction <= 1 or args.weak_centres < 1 or args.weak_neighbours < 2:
        p.error("Invalid weak quadrature parameters")
    if args.curl_weight < 0 or (args.curl_weight and (args.stage != "jet" or args.weak_radius_mm <= 0)):
        p.error("The interior curl test requires the cold jet stage, spatial quadrature, and a nonnegative weight")
    if args.stage != "jet" and (args.whole_vessel or args.weak_radius_mm > 0):
        p.error("Spatial support and weak quadrature are defined at the cold jet stage")
    run(args)
