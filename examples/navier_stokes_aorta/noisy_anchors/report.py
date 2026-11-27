"""Generate Russian comparison tables from the frozen common-protocol scores."""
import argparse
import csv
from pathlib import Path

from ..neural10_data import read_json, sha
from ..neural10_eval import PROTOCOL
from ..jet_time_ablation.compare import load


def fmt(value):
    return f"{float(value):.3f}".replace(".", ",")


def main(a):
    protocol = read_json(PROTOCOL)
    digest = sha(PROTOCOL)
    if any(read_json(folder/"freeze.json")["protocol"]["sha256"] != digest
           for folder in (a.score, a.clean)):
        raise ValueError("The two score sets use different protocols")
    noisy, clean = load(a.score), load(a.clean)
    with (a.score/"per_frame.csv").open(encoding="utf-8-sig", newline="") as f:
        baseline = {(int(r["frame_id"]), r["dataset"], r["band"]):r
                    for r in csv.DictReader(f) if r["model"]=="C"}
    if noisy.keys()!=clean.keys() or noisy.keys()!=baseline.keys():
        raise ValueError("Missing model or time")
    for k in noisy:
        for col in ("n","U_ref","p_ref"):
            if len({float(rows[k][col]) for rows in (baseline, clean, noisy)}) != 1:
                raise ValueError(f"Different reference fields or control counts at {k}")
    lines = ["# Ошибки относительно чистого CFD", "",
             "Все числа в таблицах — проценты. Скорость оценена общей нормой по трём компонентам, давление — отдельной скалярной нормой. Для каждой строки знаменатель равен норме соответствующего чистого поля на тех же точках и в тот же момент.",
             "", "## Объём, 23 410 контрольных точек", "",
             "Модель C и трёхветвевая PINN с четырьмя внутренними временными узлами обучались на чистых опорах в предыдущих экспериментах. Колонки «шум 25%» относятся к одному чекпойнту новой трёхветвевой PINN.", "",
             "| Время, с | Кадр | C, U | C, p | Чистые опоры, U | Чистые опоры, p | Шум 25%, U | Шум 25%, p |",
             "|---:|:---|---:|---:|---:|---:|---:|---:|"]
    hidden = protocol["hidden_frame_ids"]
    for f in sorted(hidden+protocol["train_frame_ids"]):
        key = (f,"native_lumen","all")
        nums = [fmt(group[key][c]) for group in (baseline,clean,noisy) for c in ("U_pct","p_pct")]
        lines.append("| "+" | ".join([f"{f/100:.2f}".replace(".",","),
                                      "скрытый" if f in hidden else "опорный",*nums])+" |")
    lines.extend(["", "## Пространственное распределение на восьми скрытых кадрах", "",
                  "По каждой группе приведены худшие покадровые ошибки итоговой модели и времена, когда они получены. Последняя колонка показывает число кадров, одновременно прошедших оба порога.", "",
                  "| Контрольные точки | Число точек | Макс. U, % | Время, с | Макс. p, % | Время, с | Кадров из 8 |",
                  "|:---|---:|---:|---:|---:|---:|---:|"])
    labels = {"native_lumen":"Исходная объёмная сетка","projected_test":"Проекция","native_wall":"Пристеночные узлы"}
    terms = {band for _,area,band in noisy if area=="native_wall" and band!="all"}
    def lower(band):
        return int("".join(c if c.isdigit() else " " for c in band).split()[0])
    bands = [("native_lumen","all"),("projected_test","all"),("native_wall","all"),
             *(("native_wall", b) for b in sorted(terms,key=lower))]
    for area, band in bands:
        rows = [noisy[(f,area,band)] for f in hidden]
        u,p = (max(rows,key=lambda row:float(row[m])) for m in ("U_pct","p_pct"))
        n_pass = sum(float(r["U_pct"])<10 and float(r["p_pct"])<10 for r in rows)
        name = labels[area] if band=="all" else band.replace("um"," мкм").replace("_"," ")
        lines.append("| "+" | ".join([name,u["n"],fmt(u["U_pct"]),fmt(u["time_s"]),
                                      fmt(p["p_pct"]),fmt(p["time_s"]),str(n_pass)])+" |")
    selected = read_json(a.score/"freeze.json")["checkpoint"]["sha256"]
    lines.extend(["",f"SHA-256 итогового чекпойнта `{selected}`. Полные значения для каждого кадра и расстояния до стенки приведены в `per_frame.csv`.",""])
    with a.out.open("x",encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("score","clean","out"):
        ap.add_argument("--"+name,type=Path,required=True)
    main(ap.parse_args())
