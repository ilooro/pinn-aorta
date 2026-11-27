"""Package the passing checkpoint and its verified experimental evidence."""
import argparse
from pathlib import Path
from shutil import copyfile

from ..neural10_data import read_json, sha, verify, write_json
from .lineage import lineage


def archive(a):
    selected=a.run/a.selected
    score=a.run/(a.selected+"_score")
    decision=read_json(score/"decision.json")
    label=next(k for k in decision if k!="C")
    if decision[label]["native_lumen"]["all_hidden_frames_both_below_10"] is not True:
        raise ValueError("A complete passing evaluation is required")
    freeze=read_json(selected/"freeze.json")
    digest=freeze["model_sha256"]
    recorded=read_json(score/"freeze.json")
    if recorded["checkpoint"]["sha256"]!=digest or recorded["config"]["sha256"]!=freeze["config_sha256"]:
        raise ValueError("Training and evaluation hashes differ")
    if read_json(selected/"autonomy.json")["checkpoint_sha256"]!=digest:
        raise ValueError("Wrong independent inference check")
    if read_json(a.run/"denoising"/"diagnostic.json")["checkpoint_sha256"]!=digest:
        raise ValueError("Wrong clean-anchor comparison")
    export=read_json(a.run/"recovered_native.json")
    if export["checkpoint_sha256"]!=digest or export["frames"]!=list(range(410,421)):
        raise ValueError("Wrong full-field export")
    verify(a.run/"recovered_native.vtu",export["sha256"])
    graph=lineage(a.run,selected)
    a.out.mkdir(parents=True,exist_ok=False)
    def copy(src,dest):
        path=a.out/dest
        path.parent.mkdir(exist_ok=True,parents=True)
        copyfile(src,path)
    copy(Path(__file__).resolve().parents[3]/"artifacts/jet_time_ablation_20261127/.gitattributes",".gitattributes")
    with (a.out/".gitattributes").open("a",encoding="ascii") as f:
        f.write("\n*.py -text whitespace=trailing-space,space-before-tab,cr-at-eol\n")
    write_json(a.out/"lineage.json",graph)
    for file in ("model.pt","config.json","freeze.json","autonomy.json","probe.npy","boundary.json"):
        copy(selected/file,file)
    for file in ("per_frame.csv","summary.csv","decision.json","freeze.json"):
        copy(score/file,"score_freeze.json" if file=="freeze.json" else file)
    cpu=a.run/(a.selected+"_cpucheck")
    if (cpu/"decision.json").is_file():
        if read_json(cpu/"freeze.json")["checkpoint"]["sha256"]!=digest:
            raise ValueError("CPU evaluation used different weights")
        for file in ("decision.json","per_frame.csv","freeze.json"):
            copy(cpu/file,"cpu_primary/"+file)
    for name in sorted(set(graph["observations"].values())):
        copy(a.run/name/"manifest.json","observations/"+name+"/manifest.json")
    for file in ("comparison.csv","comparison_summary.json","metrics_ru.md","experiments_ru.md","recovered_native.json","prereg.json",
                 "data25_noise_audit.json","noise_reproducibility.json","short_resume_audit.json","spatial_coverage.json",
                 "time_audit_candidates.json","noisy_loader_read_audit.json"):
        if (a.run/file).is_file():
            copy(a.run/file,file)
    for file in ("slice_415.png","on_observed_sites.csv","diagnostic.json","native_ids.npz"):
        copy(a.run/"denoising"/file,"denoising/"+file)
    for info in graph["stages"]:
        name=info["directory"]
        folder=a.run/name
        for p in folder.glob("*"):
            if p.is_file() and (p.suffix==".json" or p.name in {"physics_times.npz","pde_samples.npy","boundary_times.npy","warm_cpu_rng.npy","collocation.npz","whole_support.npz","weak_quadrature.npz","fit_at_run.py"}):
                copy(p,"stages/"+name+"/"+p.name)
        for item in (folder/"sources").glob("*.py"):
            copy(item,"stages/"+name+"/sources/"+item.name)
    if "data25plus" in graph["observations"].values():
        for file in ("extra_plan.json","data25plus_audit.json","data25plus_readback.json","pipeline_F.json"):
            copy(a.run/file,file)
    if "data25plus" in graph["observations"].values():
        parent_manifest=a.run/"data25"/"manifest.json"
        verify(parent_manifest,read_json(a.run/"data25plus"/"manifest.json")["base_noisy_manifest_sha256"])
        copy(parent_manifest,"observations/data25/manifest.json")
    diagnostic=a.run/(a.selected+"_regions")
    if (diagnostic/"by_region.csv").exists():
        if read_json(diagnostic/"freeze.json")["model_sha256"]!=digest:
            raise ValueError("Regional diagnostics used different weights")
        for file in ("by_region.csv","freeze.json"):
            copy(diagnostic/file,"velocity_regions/"+file)
    verify(a.out/"model.pt",digest)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("selected")
    p.add_argument("out",type=Path)
    archive(p.parse_args())
