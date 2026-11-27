"""Compare all frozen models on identical registered CFD controls."""
import argparse
import csv
from pathlib import Path

from ..neural10_data import read_json, write_json


def load(directory):
    with (directory/"per_frame.csv").open(encoding="utf-8-sig", newline="") as stream:
        items = [r for r in csv.DictReader(stream) if r["model"] != "C"]
    by_key = {(int(r["frame_id"]), r["dataset"], r["band"]): r for r in items}
    if len(items) != len(by_key) or len(items) != 132:
        raise ValueError(f"Incomplete or repeated evaluation in {directory}")
    return by_key


def export(scores, out, spec):
    rows = {}
    for name, directory in scores:
        if name in rows:
            raise ValueError(f"Repeated model label {name}")
        freeze = read_json(directory/"freeze.json")
        if freeze["protocol"]["sha256"] != spec["protocol_sha256"]:
            raise ValueError(f"Protocol mismatch for {name}")
        if name == "original" and freeze["checkpoint"]["sha256"] != spec["baseline_sha256"]:
            raise ValueError("Wrong three-branch baseline")
        rows[name] = load(directory)
    base = next(iter(rows.values()))
    if any(r.keys() != base.keys() for r in rows.values()):
        raise ValueError("Different evaluation controls")
    with out.open("x", encoding="utf-8-sig", newline="") as stream:
        header = ["frame_id","time_s","subset","dataset","band","n"]
        output = csv.DictWriter(stream, fieldnames=header + [n+"_"+m for n in rows
                                for m in ("U_pct","p_pct","U_rmse","p_rmse")])
        output.writeheader()
        for key, ref in sorted(base.items()):
            row = {k:ref[k] for k in header}
            for name, by_key in rows.items():
                item = by_key[key]
                if any(float(item[c]) != float(ref[c]) for c in ("n","U_ref","p_ref")):
                    raise ValueError(f"Different CFD denominator for {key}")
                for metric in ("U_pct","p_pct","U_rmse","p_rmse"):
                    row[name+"_"+metric] = item[metric]
            output.writerow(row)
    return rows


def plot(rows, audit, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10.5, 7.3), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[.7, 1])
    timeline = fig.add_subplot(grid[0, :])
    colors = {"original": "#795324", "trained12": "#237397", "trained3": "#99487c", "midpoint": "#327361"}
    labels = {"original": "22 узла, исходная модель",
              "trained12": "22 узла, коллокация вне скрытых времён",
              "trained3": "4 узла, тот же режим", "midpoint": "4 узла, физика в 13 временах"}
    ticks = sorted(map(int, audit["knots"]["12"]["queries"]))
    times = [i/100 for i in ticks]
    known = [i/100 for i in audit["registered_known_frames"]]
    for t in times:
        timeline.axvline(t, color="#cbd1d5", linewidth=.85, zorder=0)
    timeline.scatter(known, [4]*len(known), color="#226543", marker="D", s=55)
    timeline.scatter(times, [3]*len(times), color="#474747", marker="v", s=50)
    probes = sorted(known + [4.105 + i*.01 for i in range(10)])
    timeline.scatter(probes, [0]*len(probes), color=colors["midpoint"], marker="|", s=115)
    for k,y,name in (("12",2,"original"),("3",1,"trained3")):
        axis = audit["knots"][k]["knots_s"]
        timeline.scatter(axis,[y]*len(axis), s=44, color=colors[name])
    timeline.set_yticks([0,1,2,3,4],["13 времён для физики","4 узла струи","22 узла струи","Оценка CFD","Обучающие CFD"])
    timeline.set_ylim(-.5,4.5)
    timeline.set_xticks(sorted(times+known), [f"{t:.2f}".replace(".",",") for t in sorted(times+known)])
    timeline.set_xlabel("Время, с")
    timeline.set_title("Временные узлы ветви струи и доступные кадры")
    for j,(metric,title) in enumerate((("U_pct","Скорость"),("p_pct","Давление"))):
        ax = fig.add_subplot(grid[1,j])
        for name, marker in (("original","o"),("trained12","x"),("trained3","s"),("midpoint","D")):
            ax.plot(times, [float(rows[name][i,"native_lumen","all"][metric]) for i in ticks],
                    color=colors[name], label=labels[name], marker=marker, markerfacecolor="white", linewidth=1.5)
        ax.axhline(10, color="#666", linestyle="--", linewidth=1, label="Порог 10%")
        ax.set_xticks(times, [f"{t:.2f}".replace(".",",") for t in times], rotation=30)
        ax.set_xlabel("Скрытый кадр, с")
        ax.set_ylabel("Относительная ошибка в объёме, %")
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y",alpha=.22)
    handles, texts = ax.get_legend_handles_labels()
    fig.legend(handles, texts, loc="outside lower center", ncol=2, frameon=False)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def maxima(rows):
    report = {}
    for name, metrics in rows.items():
        groups = {}
        for (frame, population, band), row in metrics.items():
            if row["subset"] == "hidden":
                groups.setdefault((population, band), []).append(row)
        report[name] = {}
        for (population, band), items in groups.items():
            limits = {}
            for field in ("U_pct", "p_pct"):
                worst = max(items, key=lambda r: float(r[field]))
                limits[field] = dict(max=float(worst[field]), frame_id=int(worst["frame_id"]))
            limits["both_pass"] = sum(float(r["U_pct"]) < 10 and float(r["p_pct"]) < 10 for r in items)
            report[name].setdefault(population, {})[band] = limits
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--score", action="append", nargs=2, metavar=("LABEL","DIRECTORY"), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--audit", type=Path)
    p.add_argument("--figure", type=Path)
    p.add_argument("--summary", type=Path)
    a = p.parse_args()
    spec = read_json(Path(__file__).with_name("prereg.json"))
    rows = export([(label,Path(directory)) for label,directory in a.score], a.out, spec)
    if a.summary:
        write_json(a.summary, maxima(rows))
    if a.figure:
        if not a.audit:
            p.error("--figure requires --audit")
        plot(rows, read_json(a.audit), a.figure)
