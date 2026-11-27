"""Seal a chosen velocity ensemble, independent pressure head and prescribed inlet before scoring."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .target_evaluate import PROTOCOL, REPO, freeze, record
from .target_pressure import INLET


def seal(ensemble,comparison,proxy,output):
    components=json.loads(ensemble.read_text(encoding="utf-8-sig"))
    if components["frames"]!=[410,415,420]:
        raise ValueError("The final candidate requires all three permitted anchors")
    if not components.get("dependencies"): raise ValueError("Missing component checksums")
    output.mkdir(parents=True,exist_ok=False)
    outer=output/"checkpoint.json"
    outer.write_text(json.dumps(dict(loader="examples.navier_stokes_aorta.target_neural_mixture:load_model",
                               checkpoint=ensemble.resolve().relative_to(REPO).as_posix(),inlet_width_m=.00015),indent=2))
    cfg=output/"config.json"
    cfg.write_text(json.dumps(dict(frames=[410,415,420],metric="relative L2, fixed physical pressure gauge",
        velocity="equal-weight ensemble of physics-informed viscous velocity corrections on body-fitted finite-volume trajectories",
        networks=components["networks"],pressure=components["pressure"],inlet_trace_width_m=.00015,
        midpoint_model_comparison=record(comparison),midpoint_selected_check=record(proxy),
        selection="Lowest arithmetic mean of endpoint-only midpoint errors in projection and native near-wall vertices among eligible candidates",
        protocol=record(PROTOCOL)),indent=2))
    root=Path(__file__).parent
    case=REPO.parent/"inlet_refine"
    generation={root/name for name in ("target_native_mesh.py","target_native_flow.py","target_native_cuda.py",
                "target_anchor.py","target_neural_viscous_suite.py","target_neural_viscous.py","target_pressure.py")}
    generation.update([case/"0/U",case/"0/p",case/"constant_last/transportProperties",case/"system/fvSchemes"])
    generation.update(case/"constant_last/polyMesh"/k for k in ("owner","neighbour","points","faces","boundary"))
    generation.update((REPO/"artifacts/aorta_20261119"/p) for p in ("data/split.json","dense/manifest.json",
                      "dense/spatial_ids.npz","data/spatial_ids.npz","support_masks.npz"))
    for filename in components["dependencies"]:
        file=REPO/filename
        if file.name!="config.json": continue
        params=json.loads(file.read_text(encoding="utf-8-sig"))
        if "mesh" in params and "steps" in params:
            generation.add(REPO/params["mesh"])
            generation.add(file.with_name("summary.json"))
            if params.get("restriction"):
                generation.add(REPO/params["restriction"])
                rst=REPO/"artifacts/target10/solver/foam_init"
                generation.update(rst/name for name in (f"anchors_{params['first']}.json",f"U_{params['first']}.npy",f"p_{params['first']}.npy"))
    for filename in components["networks"]:
        path=REPO/filename
        generation.update(path.with_name(name) for name in ("initial.pt","resume.pt","collocation.npz","split.npz",
                                                            "history.jsonl","stage.json"))
    provenance=output/"generation.json"
    provenance.write_text(json.dumps([record(x) for x in sorted(generation)],indent=2))
    deps=[*components["dependencies"],ensemble,comparison,proxy,INLET,root/"inlet_profile.py",
          root/"three_frame_prepare.py",root/"target_freeze_family.py",root/"target_physics.py",root/"target_figure.py",provenance]
    freeze(SimpleNamespace(name="Aorta-10",loader="examples.navier_stokes_aorta.target_inlet:load_model",
                          checkpoint=outer,config=cfg,protocol=PROTOCOL,dependency=deps,output=output/"freeze.json",
                          expected_components=components["dependencies"]))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("ensemble","comparison","proxy","output"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    seal(args.ensemble,args.comparison,args.proxy,args.output)
