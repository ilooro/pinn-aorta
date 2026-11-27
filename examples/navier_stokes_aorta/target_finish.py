"""Seal the selected clean model, score it, and render the physical and frame diagnostics."""
import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import pandas as pd
from threadpoolctl import threadpool_limits

from .target_evaluate import score
from .target_figure import draw
from .target_freeze_family import seal
from .target_physics import audit
from .three_frame_prepare import REPO


def append_context(selection,out):
    cfg=json.loads((selection/"config.json").read_text())
    report=out/"TARGET10_RU.md"
    heading="## Обучение и физическая проверка"
    if heading in report.read_text(encoding="utf-8"): return
    stats=json.loads((out/"physics/metrics.json").read_text())
    times=[]
    runs=set()
    for network in cfg["networks"]:
        directory=(REPO/network).parent
        times.append(json.loads((directory/"stage.json").read_text()))
        params=json.loads((directory/"config.json").read_text())
        runs.update(seg["run"] for seg in params["segments"])
    integration=sum(json.loads((REPO/path/"summary.json").read_text())["elapsed_s"] for path in runs)
    def num(x,places=2): return f"{x:.{places}f}".replace(".",",")
    text=[
        "",heading,"",
        "Скорость восстанавливает гибридная PINN. Начальное поле каждого интервала получено из разрешённой опоры. "
        "Движение между опорами рассчитывается уравнениями импульса и неразрывности на сетке, повторяющей форму аорты. "
        "Нейросеть обучена по физическим невязкам и корректирует вязкую составляющую скорости у стенки. "
        "Давление использует собственный численный прогноз, закон ускорения на входе и нулевое давление на обоих выходах.","",
        f"Выбранные расчёты динамики скорости заняли {num(integration,1)} с. Обучение пристеночной коррекции заняло "
        f"{num(sum(row['training_s'] for row in times),1)} с за {sum(row['steps'] for row in times)} обновлений. "
        "Построение геометрии и пространственных опор, расчёт поля давления, отбор моделей и оценка учитываются отдельно.","",
        f"На новом физическом контроле RMS невязки импульса в объёме составила {num(stats['volume']['momentum_rms_m_s2'])} м/с², "
        f"в слое — {num(stats['layer']['momentum_rms_m_s2'])} м/с². RMS дивергенции равна "
        f"{num(stats['volume']['divergence_rms_s'])} и {num(stats['layer']['divergence_rms_s'])} с⁻¹ соответственно. "
        f"RMS скорости на стенке составила {stats['wall']['velocity_rms_m_s']:.3g} м/с, относительная ошибка на входе — "
        f"{100*stats['inlet']['relative_l2']:.3g}%, максимальное абсолютное давление на выходах — "
        f"{stats['outlet']['max_abs_m2_s2']:.3g} м²/с².","",
        "Все восемь промежуточных кадров оценивались в прежних исследованиях. В этой серии состав модели и контрольные "
        "суммы зафиксированы до их открытия. Результат характеризует одну геометрию и окно 4,10–4,20 с.","",
        "[Покадровый график с порогом 10%](threshold_by_frame.png) · [Физические метрики](physics/metrics.json) "
        "· [Воспроизведение](../../../examples/navier_stokes_aorta/TARGET10_RUN_RU.md)",""]
    with report.open("a",encoding="utf-8") as dest: dest.write("\n".join(text))


def finish(args):
    selection=args.root/"selected"
    freeze=selection/"freeze.json"
    out=args.root/"final"
    if not args.resume:
        seal(args.ensemble,args.comparison,args.proxy,selection)
        print("Frozen",freeze,flush=True)
    elif not freeze.exists():
        raise FileNotFoundError("No finished freeze exists to resume")
    if not (out/"decision.json").exists():
        score(SimpleNamespace(freeze=freeze,output=out,device=args.device,batch_size=8192,
                              resume=(out/"evaluation_manifest.json").exists(),anchors=None))
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    if not (out/"physics"/"metrics.json").exists():
        audit(SimpleNamespace(freeze=freeze,output=out/"physics",device="cpu",n=384))
    draw(out)
    append_context(selection,out)
    table=pd.read_csv(out/"frame_summary.csv")
    display=table[(table.band=="all")&(table.subset=="hidden")]
    print("HIDDEN SUMMARY",display[["model","dataset","field","pooled_pct","mean_frame_pct",
                                  "worst_frame_pct","worst_frame_time_s"]].to_json(orient="records"),flush=True)
    fields=pd.read_csv(out/"field_metrics_by_frame.csv")
    selected=fields[(fields.model!="C")&(fields.band=="all")&(fields.subset=="hidden")]
    print("PER FRAME",selected[["time_s","dataset","U_relative_l2","p_relative_l2"]].to_json(orient="records"),flush=True)
    layers=table[(table.model!="C")&(table.dataset=="native_wall")&(table.band!="all")&(table.subset=="hidden")]
    print("WALL BANDS",layers[["band","field","pooled_pct","worst_frame_pct"]].to_json(orient="records"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=Path("artifacts/target10"))
    for name in ("ensemble","comparison","proxy"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--resume",action="store_true")
    a=p.parse_args()
    if not a.resume and any(getattr(a,k) is None for k in ("ensemble","comparison","proxy")):
        p.error("A first freeze requires ensemble, comparison and proxy")
    with threadpool_limits(2): finish(a)
