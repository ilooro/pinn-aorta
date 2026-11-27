"""Freeze and score one physical (xyzt -> uvwp) candidate against C and 10%."""
import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from . import anchor_evaluate as paired
from . import anchor_results as charts
from .efficient_evaluate import ANCHORS, C_RUN, FRAMES, REPO, PhysicalC, digest, errors, metrics, predict, write_rows


ROOT = REPO.parent
DATA = ROOT/"data/Aorta_ryzhov_01_refined"
GEOMETRY = REPO/"artifacts/efficient_geometry/sobol.npz"
REGIONS = GEOMETRY.with_name("sobol_wall.npz")
WALL = DATA/"near_wall_c/validation_geometry.npz"
SPLIT = DATA/"index/test_indices_n100k_101t.pth"
SUPPORT = REPO/"artifacts/aorta_20261119/support_masks.npz"
C_PATH = ROOT/"results/grey"/C_RUN/"checkpoints/30000.pth"
PROTOCOL = Path(__file__).with_name("target10_protocol.json")


def record(path):
    path=Path(path).resolve(strict=True)
    loc=path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else str(path)
    return {"path":loc,"sha256":digest(path)}


def path_for(entry):
    path = REPO/entry["path"]
    if digest(path) != entry["sha256"]:
        raise ValueError(f"Frozen file changed: {path}")
    return path


def freeze(args):
    name = args.name
    if name == "C" or not name.strip():
        raise ValueError("Supply a distinct candidate name")
    mod,func = args.loader.split(":")
    loader_file = importlib.util.find_spec(mod)
    if not loader_file or not loader_file.origin or not func:
        raise ValueError("Cannot locate the selected model loader")
    cfg_path = C_PATH.parents[1]/"used_config.yaml"
    cfg=OmegaConf.load(cfg_path)
    scales = [DATA/"scalers"/Path(cfg.paths[k]).name for k in ("path_pnt_sc","path_val_sc")]
    dependencies = {Path(p).resolve() for p in [loader_file.origin, Path(__file__), paired.__file__, charts.__file__,
                     Path(__file__).with_name("efficient_evaluate.py"), *args.dependency]}
    if mod == __package__+".target_hybrid_pinn" and func == "load_model":
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        for filename, checksum in payload["config"]["components"].items():
            source = (REPO/filename).resolve()
            if digest(source) != checksum:
                raise ValueError(f"Hybrid model component no longer matches its training state: {source}")
            dependencies.add(source)
    elif args.checkpoint.suffix.lower() == ".json":
        payload = json.loads(args.checkpoint.read_text(encoding="utf-8-sig"))
        declared = payload.get("dependencies", {})
        if isinstance(declared, dict):
            for filename, checksum in declared.items():
                source = (REPO/filename).resolve()
                if digest(source) != checksum:
                    raise ValueError(f"Declared candidate dependency changed: {source}")
                dependencies.add(source)
    spec=dict(name=name, loader=args.loader, checkpoint=record(args.checkpoint),
              config=record(args.config), protocol=record(args.protocol), dependencies=[record(p) for p in sorted(dependencies)],
              reference=record(C_PATH), reference_setup=[record(p) for p in [cfg_path,*scales]],
              scoring_reserves=[record(p) for p in (GEOMETRY,REGIONS,WALL,SPLIT,SUPPORT)],
              thresholds=dict(hidden_strict_pct=10,known_vs_c_pp=.5), python=platform.python_version())
    expected=getattr(args,"expected_components",{})
    actual={entry["path"]:entry["sha256"] for entry in spec["dependencies"]}
    for path,checksum in expected.items():
        if actual.get(path)!=checksum:
            raise ValueError(f"Selected ensemble component changed before freeze: {path}")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(spec,f,indent=2,ensure_ascii=False)
    return spec


def load_npz(path):
    with np.load(path,allow_pickle=False) as z:
        return dict(z)


def score_frame(models, frame, split, geometry, regions, wall, support, device, batch):
    rows = []
    for dataset, xyz, reference in paired.field_sets(ROOT, DATA, frame, split, geometry, regions, wall):
        truth = reference.astype(np.float64)
        if not np.isfinite(truth).all():
            raise ValueError(f"Nonfinite reference {dataset} {frame}")
        masks = list(paired.masks(dataset, wall, regions))
        if frame in ANCHORS and dataset in support:
            masks.append(("support_disjoint", support[dataset]))
        for name, net in models.items():
            values = predict(net, xyz, frame/100, device, batch)
            if values.shape != truth.shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid prediction {name} {dataset} {frame}")
            for band, mask in masks:
                pred, ref = values[mask], truth[mask]
                row = metrics(errors(ref, pred))
                rows.append(dict(model=name, dataset=dataset, band=band,
                                 subset="known" if frame in ANCHORS else "hidden",
                                 time_s=frame/100, **row, p_mean_bias=float(np.mean(pred[:, 3]-ref[:, 3]))))
    return rows


def score(args):
    spec=json.loads(args.freeze.read_text(encoding="utf-8-sig"))
    check=path_for(spec["checkpoint"])
    baseline=path_for(spec["reference"])
    for entry in (spec["config"],spec["protocol"],*spec["dependencies"],*spec["scoring_reserves"],*spec["reference_setup"]):
        path_for(entry)
    output=args.output
    if not args.resume:
        output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    name=spec["name"]
    module,fn=spec["loader"].split(":")
    candidate=getattr(importlib.import_module(module),fn)(check,args.device)
    if hasattr(candidate,"eval"):
        candidate.eval()
    models={"C":PhysicalC(baseline,DATA,args.device).eval(),name:candidate}
    geometry, regions, wall, support = [load_npz(p) for p in (GEOMETRY,REGIONS,WALL,SUPPORT)]
    split=torch.load(SPLIT,weights_only=True,map_location="cpu")
    frames = list(args.anchors) if args.anchors else list(FRAMES)
    manifest = dict(freeze=record(args.freeze), models={"C":spec["reference"],name:spec["checkpoint"]},
                    device=args.device, batch_size=args.batch_size, frames=frames,
                    units={"U":"m/s","p":"m2/s2","xyz":"m","t":"s"},
                    pressure_gauge="OpenFOAM outlet p=0, no per-frame shift")
    manifest_file = output/"evaluation_manifest.json"
    if args.resume:
        if manifest != json.loads(manifest_file.read_text(encoding="utf-8")):
            raise ValueError("Resume requires the identical freeze, controls, frames, device and batch size")
    else:
        with manifest_file.open("x", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)
    journal = output/"frames"
    journal.mkdir(exist_ok=True)
    rows = []
    for frame in frames:
        saved = journal/f"{frame}.json"
        if args.resume and saved.exists():
            rows.extend(json.loads(saved.read_text(encoding="utf-8")))
            continue
        current = score_frame(models, frame, split, geometry, regions, wall, support, args.device, args.batch_size)
        temporary = saved.with_suffix(".tmp")
        temporary.write_text(json.dumps(current, allow_nan=False), encoding="utf-8")
        temporary.replace(saved)
        rows.extend(current)
        print(f"Scored {frame/100:.2f} s",flush=True)
    pooled,summary=paired.summary(rows)
    write_rows(output/"field_metrics_by_frame.csv",rows)
    write_rows(output/"field_metrics_pooled.csv",pooled)
    write_rows(output/"frame_summary.csv",summary)
    if not args.anchors:
        report(output)


def report(folder):
    # Keep the historical frame tables, layer tables and renderers identical.
    old=charts.render(folder)
    summary=pd.read_csv(folder/"frame_summary.csv")
    candidate=next(n for n in summary.model.unique() if n!="C")
    checks=[]
    for r in summary[summary.model.eq(candidate) & summary.band.eq("all") & summary.subset.eq("hidden")].itertuples():
        for measure,col in (("pooled","pooled_pct"),("mean","mean_frame_pct"),("max","worst_frame_pct")):
            val=float(getattr(r,col))
            checks.append(dict(dataset=r.dataset,field=r.field,measure=measure,error_pct=val,
                               time_s=r.worst_frame_time_s if measure=="max" else None,threshold_pct=10.,passed=val<10.))
    write_rows(folder/"target10_checks.csv",checks)
    pooled=[r for r in checks if r["measure"]=="pooled"]
    native=[r for r in pooled if r["dataset"]=="native_lumen"]
    maximum=[r for r in checks if r["measure"]=="max"]
    passed_known = old.query("family=='known_frame'").passed
    decision={"primary_native_volume":all(r["passed"] for r in native),
              "all_six_pooled":all(r["passed"] for r in pooled),
              "all_hidden_frames_all_populations":all(r["passed"] for r in maximum),
              "known_preserved":bool(passed_known.all()),"known_passing":int(passed_known.sum())}
    (folder/"decision.json").write_text(json.dumps(decision,indent=2),encoding="utf-8")
    lines=["# Порог 10% по скорости и давлению","",
           "Строгий порог применяется к относительной норме L₂ без покадрового сдвига давления. "
           "В столбце максимума указан худший результат среди восьми промежуточных кадров.","",
           "| Выборка | Поле | Объединённая, % | Средняя по кадрам, % | Максимум, % | Время максимума, с |",
           "|---|---|---:|---:|---:|---:|"]
    for r in summary[summary.model.eq(candidate) & summary.band.eq("all") & summary.subset.eq("hidden")].itertuples():
        lines.append(f"| {charts.POPULATIONS[r.dataset]} | {r.field} | {r.pooled_pct:.3f} | {r.mean_frame_pct:.3f} "
                     f"| {r.worst_frame_pct:.3f} | {r.worst_frame_time_s:.2f} |".replace(".",","))
    lines+=["",f"Порог в нативном объёме по обеим объединённым ошибкам "
              f"{'достигнут' if decision['primary_native_volume'] else 'не достигнут'}. "
              f"Из шести объединённых показателей во всех выборках ниже 10% — {sum(r['passed'] for r in pooled)}. "
              f"Допуск на известных кадрах выполнен в {decision['known_passing']} из 18 проверок.","",
            "[Покадровые сравнения с C, слои и RMS](RESULTS_RU.md) · [Точные значения](target10_checks.csv)",""]
    (folder/"TARGET10_RU.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(decision),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    f=commands.add_parser("freeze")
    for key in ("checkpoint","config","output"):
        f.add_argument("--"+key,type=Path,required=True)
    f.add_argument("--protocol",type=Path,default=PROTOCOL)
    f.add_argument("--name",required=True)
    f.add_argument("--loader",required=True)
    f.add_argument("--dependency",type=Path,action="append",default=[])
    e=commands.add_parser("score")
    e.add_argument("--freeze",type=Path,required=True)
    e.add_argument("--output",type=Path,required=True)
    e.add_argument("--device",default="cuda")
    e.add_argument("--batch-size",type=int,default=8192)
    e.add_argument("--anchors",type=int,nargs="+",choices=ANCHORS,help="Optional validation run only on allowed anchors")
    e.add_argument("--resume",action="store_true",help="Continue the same frozen evaluation using its per-frame journal")
    cmd=parser.parse_args()
    if cmd.command=="freeze":
        freeze(cmd)
    else:
        if cmd.batch_size<1:
            parser.error("--batch-size must be positive")
        score(cmd)
