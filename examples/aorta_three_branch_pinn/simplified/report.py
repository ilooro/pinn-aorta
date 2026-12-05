"""Compare frozen paired predictions and publish the full frame- and wall-resolved errors."""
import argparse
import csv
from pathlib import Path
import json
import math

from ..neural10_data import sha, write_json

CASES = [("clean",0,None),("extended",0,None)] + [
    (f"p{level}s{str(seed)[-2:]}",level,seed)
    for level in (10,25,50) for seed in (20261127,20261201)]


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        result = {}
        for r in csv.DictReader(stream):
            if r["model"] == "C":
                continue
            key=(int(r["frame_id"]),r["dataset"],r["band"])
            if key in result or not all(math.isfinite(float(r[k])) for k in ("U_pct","p_pct")):
                raise ValueError((path,key))
            result[key]=r
    return result


def pct(row):
    return f'{float(row["U_pct"]):.2f} / {float(row["p_pct"]):.2f}'


def run(root, out, variant, clean_variant=None):
    out.mkdir(parents=True,exist_ok=True)
    records, summary, text = [], {}, [
        "# Покадровая проверка", "",
        "В каждой ячейке указаны относительные ошибки в процентах: скорость / кинематическое давление. "
        "Норма скорости объединяет три компоненты. На обеих выходных границах отсчёт давления равен нулю. "
        "Основной критерий применяется к каждому скрытому кадру на 23 410 точках просвета.",
        "", "## Чистые опоры", ""]
    by_case = {}
    for case,level,seed in CASES:
        old=root/("score_baseline" if case=="clean" else case+"/original/score")
        new=root/case/((clean_variant if case=="clean" and clean_variant else variant)+"_score")
        old_rows,new_rows = rows(old/"per_frame.csv"),rows(new/"per_frame.csv")
        if old_rows.keys()!=new_rows.keys() or len(old_rows)!=132:
            raise ValueError(f"Paired score incomplete at {case}")
        by_case[case]=(old_rows,new_rows)
        summary[case] = {}
        for method,table,folder in (("original",old_rows,old),("simplified",new_rows,new)):
            primary=[r for (f,pop,band),r in table.items() if pop=="native_lumen" and band=="all" and r["subset"]=="hidden"]
            if len(primary)!=8:
                raise ValueError(case)
            summary[case][method]=dict(max_U=max(float(r["U_pct"]) for r in primary),
                max_p=max(float(r["p_pct"]) for r in primary),
                passed=sum(max(float(r["U_pct"]),float(r["p_pct"]))<10 for r in primary),
                failed_frames=[int(r["frame_id"]) for r in primary if max(float(r["U_pct"]),float(r["p_pct"]))>=10],
                score_sha256=sha(folder/"per_frame.csv"),freeze=json.loads((folder/"freeze.json").read_text())["checkpoint"])
        for key,baseline in old_rows.items():
            trial=new_rows[key]
            for field in ("n","U_ref","p_ref"):
                if float(baseline[field]) != float(trial[field]):
                    raise ValueError(f"Different reference {case}/{key}/{field}")
            record=dict(case=case,noise_pct=level,noise_seed=seed,frame_id=key[0],time_s=baseline["time_s"],
                        subset=baseline["subset"],population=key[1],band=key[2],n=baseline["n"])
            for prefix,row in (("original",baseline),("simplified",trial)):
                for field in ("U_pct","p_pct","U_rmse","p_rmse","p_mean_bias"):
                    record[prefix+"_"+field]=row[field]
            records.append(record)
    a,b=by_case["clean"]
    text+=["| t, с | Кадр | Исходная, объём | Новая, объём | Исходная, стенка 10–500 мкм | Новая, стенка 10–500 мкм |",
           "|---:|---|---:|---:|---:|---:|"]
    for f in range(410,421):
        values=[pct(tab[(f,pop,"all")]) for pop in ("native_lumen","native_wall") for tab in (a,b)]
        text.append("| "+" | ".join([f"{f/100:.2f}","опора" if f in (410,415,420) else "скрытый",*values])+" |")
    text+=["","## Устойчивость к шуму","","Максимумы скорости и давления взяты по отдельности. "
           "Число прошедших кадров учитывает строгий порог для обоих полей. "
           "Чистый контроль расширенной выборки использует те же координаты, что все шумные опыты.","",
           "| Наблюдения | Seed шума | Исходная, макс. U / p | Кадры | Новая, макс. U / p | Кадры |",
           "|---|---:|---:|---:|---:|---:|"]
    for case,level,seed in CASES:
        vals=[]
        for m in ("original","simplified"):
            d=summary[case][m]
            vals.extend([f'{d["max_U"]:.3f} / {d["max_p"]:.3f}',f'{d["passed"]}/8'])
        label=("0%, 835 715 точек" if case=="clean" else "0%, 1 885 715 точек" if case=="extended" else f"{level}%")
        text.append("| "+" | ".join([label,str(seed or "—"),*vals])+" |")
    for case,level,seed in CASES[1:]:
        text+=["",f"### {level}%"+(f", seed {seed}" if seed else ", расширенная геометрия"),"",
               "| t, с | Исходная, объём | Новая, объём | Исходная, стенка | Новая, стенка |","|---:|---:|---:|---:|---:|"]
        a,b=by_case[case]
        for f in range(410,421):
            vals=[pct(tab[(f,pop,"all")]) for pop in ("native_lumen","native_wall") for tab in (a,b)]
            text.append("| "+" | ".join([f"{f/100:.2f}",*vals])+" |")
    text+=["","В файле [paired_metrics.csv](paired_metrics.csv) также приведены ошибки на 100 000 точках проекции, "
           "по пяти отдельным пристеночным слоям и абсолютные RMS в физических единицах."]
    with (out/"paired_metrics.csv").open("w",newline="",encoding="utf-8-sig") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    write_json(out/"paired_summary.json",summary)
    (out/"RESULTS_RU.md").write_text("\n".join(text)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--variant",default="final")
    p.add_argument("--clean-variant", help="Clean run directory label when the historical-clean ablation is also present")
    a=p.parse_args()
    run(a.root,a.out,a.variant,a.clean_variant)
