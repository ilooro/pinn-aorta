"""Finalize a pre-scored equal-weight selection before the hidden-field evaluator runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from .target_neural_serial import ROOT,PRESS,REPO
from .three_frame_prepare import sha


def winner():
    path=ROOT/"suite280_two/comparison.json"
    obj=json.loads(path.read_text())
    scores=obj["midpoint"]
    names=sorted(scores["native"],key=lambda n:scores["projected"][n]+scores["native"][n])
    if len(names)!=15 or names!=obj["ranking"] or names[0]!=obj["selected"]:raise ValueError("Incorrect ranking")
    return path,names[0].split("+"),scores


def paths(names):
    tag="_".join(names)
    return ROOT/f"selected_{tag}_three.json",ROOT/f"selected_{tag}_proxy.json",ROOT/f"selected_{tag}_known.json"


def network(grid):
    if grid=="390":return ROOT/"suite390_three/training/model_001500.pt"
    if grid=="280":return ROOT/"suite280_three/training/model_001500.pt"
    if grid=="520":return ROOT/"suite520_three/training/model_001500.pt"
    if grid=="720":return ROOT/"suite720_three/training/model_001500.pt"
    raise ValueError(grid)


def audit_proxy(names,scores,out):
    from .solver_pressure_pack import load_pressure
    from .target_anchor import OLD
    from .interval_select import read_dev
    pack=PRESS/"coarse_two_v3.json";p=load_pressure(pack)
    archives={}
    for n in ("280","390"):
        if n in names:archives[n]=np.load(ROOT/f"suite{n}_two/proxy_vectors.npz")
    report=dict(frames=[410,420],held=415,components=names,pressure=pack.as_posix(),pressure_sha256=sha(pack),
                velocity_mean="Arithmetic mean of the actual endpoint-only network predictions on matched rows",
                proxy={},controls={})
    for kind in ("projected","native"):
        x,y=read_dev(OLD/"data/midpoint",kind,415)
        parts=[]
        with np.load(ROOT/f"pair520_720_{kind}.npz") as pair:
            for n in names:
                if n in archives:
                    z=archives[n]
                    if not np.array_equal(x,z[kind+"_xyz"]):raise ValueError("Mismatched stored coordinates")
                    parts.append(z[kind+"_U"])
                else:
                    if not np.array_equal(x,pair["x"]):raise ValueError("Mismatched pair coordinates")
                    mesh,delta=("fine","df") if n=="520" else ("coarse","dc")
                    parts.append(pair[mesh]+pair[delta])
        v=np.mean(parts,axis=0);pr=p.predict(x,4.15)
        uerr=float(np.linalg.norm(v-y[:,:3])/np.linalg.norm(y[:,:3]))
        perr=float(np.linalg.norm(pr-y[:,3])/np.linalg.norm(y[:,3]))
        if abs(uerr-scores[kind]["+".join(names)])>1e-8 or not np.isfinite(perr):raise ValueError("Proxy mismatch")
        report["proxy"][kind]={"U":uerr,"p":perr}
        report["controls"][kind]={"n":len(x),"coordinate_sha256":hashlib.sha256(np.ascontiguousarray(x)).hexdigest()}
    for z in archives.values():z.close()
    with out.open("x") as f:json.dump(report,f,indent=2)
    print(report["proxy"],flush=True)


def prepare():
    _,names,scores=winner()
    spec,proxy,_=paths(names)
    if not proxy.exists():audit_proxy(names,scores,proxy)
    if not spec.exists():
        from .target_neural_mixture import make
        make([network(n) for n in names],PRESS/"coarse_three_v3.json",spec)
        m=json.loads(spec.read_text())
        extra=[Path(__file__).with_name(s) for s in ("target_neural_selection.py","target_neural_serial.py",
               "target_neural_viscous_audit.py","target_neural_wall_diffusion.py","three_frame_prepare.py",
               "interval_training.py","interval_select.py","inlet_profile.py")]
        for n in names:
            d=network(n).parent
            extra.extend(d/f for f in ("initial.pt","collocation.npz","split.npz","stage.json","history.jsonl"))
        for p in extra:m["dependencies"][p.resolve().relative_to(REPO).as_posix()]=sha(p)
        tmp=spec.with_suffix(".tmp");tmp.write_text(json.dumps(m,indent=2));tmp.replace(spec)
    print(spec,proxy,flush=True)


def check():
    from .target_neural_mixture import check as inspect,load_model
    import torch
    _,names,_=winner()
    spec,_,known=paths(names)
    if not known.exists():
        torch.set_num_threads(2)
        with torch.inference_mode():inspect(load_model(spec),known)
    print(known,flush=True)


def accept():
    comparison,names,scores=winner()
    spec,proxy,known=paths(names)
    manifest=json.loads(spec.read_text());res=json.loads(proxy.read_text());k=json.loads(known.read_text())
    expected=[network(n).as_posix() for n in names]
    if manifest["networks"]!=expected or manifest["frames"]!=[410,415,420]:raise ValueError("Different selection")
    for path in expected:
        if sha(REPO/path)!=manifest["dependencies"][path]:raise ValueError("Trained weights changed")
    for area in ("projected","native"):
        val=res["proxy"][area]
        if abs(val["U"]-scores[area]["+".join(names)])>1e-8:raise ValueError("Proxy disagrees with ranking")
        if not np.isfinite([val["U"],val["p"],k["known"][area]["U"],k["known"][area]["p"]]).all():
            raise ValueError("Incomplete permitted controls")
    marker=ROOT/"selection_ready.json"
    if marker.exists():raise FileExistsError(marker)
    stage=json.loads((ROOT/"suite280_three/training/stage.json").read_text())
    audit=ROOT/"audit_280.json"
    if stage["steps"]!=1500 or not audit.exists():raise ValueError("Missing training or collocation accounting")
    text=("Одна обученная PINN на сетке 0,28 мм получила лучший результат среди 15 вариантов по "
          "заранее установленному критерию. На разрешённом кадре её физическая база дала 3,418% "
          "и 8,243% по скорости, сама PINN дала 3,443% и 8,345%. "
          "Среди 15 равновесных составов выбран минимум среднего относительного L2 скорости на "
          "2048 проекционных и 640 пристеночных точках разрешённого 4,15 с. "
          "Давление проверено отдельно при фиксированном нуле на выходах. "
          "Трёхкадровый загрузчик проверен на независимых пространственных точках всех трёх опор.")
    record=dict(ensemble=spec.as_posix(),comparison=comparison.as_posix(),proxy=proxy.as_posix(),
                known=known.as_posix(),reason=text,grids_um=[int(n) for n in names],training_audit=audit.as_posix(),
                training_steps=stage["steps"],training_seconds=stage["training_s"],
                ensemble_sha256=sha(spec),comparison_sha256=sha(comparison),proxy_sha256=sha(proxy),known_sha256=sha(known))
    tmp=marker.with_suffix(".tmp")
    with tmp.open("x",encoding="utf8") as f:
        json.dump(record,f,indent=2,ensure_ascii=False);f.flush();os.fsync(f.fileno())
    tmp.replace(marker)
    print(marker,record["grids_um"],flush=True)


def finish():
    from .target_neural_viscous_audit import inspect as audit_run
    _,names,_=winner()
    if names!=["280"]:raise ValueError("Finish path must match the selected single 280-micrometre neural model")
    audit=ROOT/"audit_280.json"
    if not audit.exists():
        details=[audit_run(ROOT/f"suite280_{f}/training") for f in ("two","three")]
        with audit.open("x") as f:json.dump(details,f,indent=2)
    records=json.loads(audit.read_text())
    for report,k in zip(records,(1,2),strict=True):
        if len(report["journal"])!=k or report["prohibited_cfd_collocation_hits"] or report["shared_validation_sites"]:
            raise ValueError("Invalid training journal")
        for seg in report["journal"]:
            if (seg["spatial_sites"],seg["continuous_times"],seg["checked_temporal_stencil_arms"])!=(1024,5120,15360):
                raise ValueError("Unexpected collocation count")
    print("Verified times, centers and spatial split",flush=True)
    prepare();check()
    _,proxy,known=paths(names)
    reference=json.loads((ROOT/"mixture390_720_three_check.json").read_text())["known"]
    values=json.loads(known.read_text())["known"]
    if any(abs(values[k][f]-reference[k][f])>1e-5 for k in reference for f in ("U","p")):
        raise ValueError("Hard-anchor reproduction changed")
    # Record the selected experiment and its physical comparator in the guide.
    guide=Path(__file__).with_name("TARGET10_VISCOUS_PINN_RU.md")
    doc=guide.read_text(encoding="utf8")
    if "## Итоговый выбор из 15 составов" not in doc:
        title,rest=doc.split("\n\n",1)
        _,remaining=rest.split("\n\n",1)
        p=json.loads(proxy.read_text())["proxy"]
        fmt=lambda v:f"{100*v:.3f}".replace(".",",")
        first=("Из 15 вариантов обученной PINN и равновесных ансамблей по проверке при 4,15 с выбрана одна модель "
               "на сетке 0,28 мм. Относительная ошибка U составила "+fmt(p["projected"]["U"])+"% на проекционных "
               "точках и "+fmt(p["native"]["U"])+"% у стенки, ошибка давления соответственно "
               +fmt(p["projected"]["p"])+"% и "+fmt(p["native"]["p"])+"%. Физическая траектория до добавления "
               "обученной поправки дала 3,418% и 8,243% по U. Эти контрольные точки относятся к одному "
               "разрешённому моменту времени. Восемь скрытых кадров оцениваются отдельно после фиксации модели.")
        d2=json.loads((ROOT/"suite280_two/training/stage.json").read_text())
        d3=json.loads((ROOT/"suite280_three/training/stage.json").read_text())
        extra=("\n\n## Итоговый выбор из 15 составов\n\nПри шаге сетки 0,28 мм 1500 обновлений заняли "
               +str(round(d2["training_s"],2)).replace(".",",")+" с на двух кадрах и "
               +str(round(d3["training_s"],2)).replace(".",",")+" с на трёх. В каждом из двух интервалов "
               "финального обучения проверены 1024 центра и 5120 непрерывных времён. Число запрещённых "
               "совпадений среди 30 720 временных плеч равно нулю. Полный рейтинг хранится в "
               "`artifacts/target10/neural/suite280_two/comparison.json`, журнал проверки в "
               "`artifacts/target10/neural/audit_280.json`. Чекпойнт полного поля представлен файлом "
               "`artifacts/target10/neural/selected_280_three.json`. Для собственного прогона замените "
               "в командах suite фоновые файлы на `base280_two.json` и `base280_three.json`, а давление "
               "на соответствующие `coarse_two_v3.json` и `coarse_three_v3.json`. При сборке передайте "
               "только сеть 0,28 мм. Для запуска уже проверенной ветви доступны команды:\n\n"
               "```powershell\n& $py -m \"$mod.target_neural_serial\" two\n& $py -m \"$mod.target_neural_serial\" three\n```\n")
        updated=(title+"\n\n"+first+"\n\n"+remaining+extra).replace(
                  'load_model("artifacts/target10/neural/mixture390_720_three.json")',
                  'load_model("artifacts/target10/neural/selected_280_three.json")')
        tmp=guide.with_suffix(".pending");tmp.write_text(updated,encoding="utf8");tmp.replace(guide)
    accept()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=("prepare","check","accept","finish"))
    a=p.parse_args()
    with threadpool_limits(limits=2):{"prepare":prepare,"check":check,"accept":accept,"finish":finish}[a.action]()
