"""Render a Russian per-frame comparison and wall-depth summary from a final full score."""
import argparse
import csv
import json
from pathlib import Path


SETS = {"native_lumen": "Нативный объём, 23 410 точек",
        "projected_test": "Проекция, 100 000 точек",
        "native_wall": "Пристеночная выборка, 2 560 вершин"}
LAYERS = ("10-25um", "25-50um", "50-100um", "100-200um", "200-500um")


def decimal(value, places=2):
    return f"{float(value):.{places}f}".replace(".", ",")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def render(folder, destination):
    rows = read_csv(folder / "per_frame.csv")
    summary = read_csv(folder / "summary.csv")
    config = json.loads((folder / "freeze.json").read_text(encoding="utf-8"))
    decisions = json.loads((folder / "decision.json").read_text(encoding="utf-8"))
    name = config["model"]
    if name == "C" or set(config["populations"]) != set(SETS) or config["frames"] != list(range(410,421)):
        raise ValueError("Report requires a frozen candidate scored on all three populations and all eleven frames")
    lookup = {(r["model"], r["dataset"], r["band"], int(r["frame_id"])): r for r in rows}
    passing = 8-len(decisions[name]["native_lumen"]["failed"])
    report = ["# Покадровая оценка автономной PINN", "",
              f"Модель `{name}`, SHA-256 чекпойнта `{config['checkpoint']['sha256']}`.",
              f"На основной выборке обе ошибки строго ниже 10% в {passing} из 8 скрытых кадров. "
              "Все восемь промежуточных кадров уже использовались в предыдущих экспериментах и доступны для отбора. "
              "Независимых промежуточных кадров в интервале не осталось.", "",
              "Значения в таблицах приведены в процентах. На каждом кадре норма разности с CFD "
              "делится на норму соответствующего поля CFD. Норма скорости включает все три компоненты. "
              "Уровень кинематического давления задаётся нулевым давлением на обоих выходах.", ""]
    for code, title in SETS.items():
        report += ["## " + title, "", "| Время, с | Кадр | U модели C | p модели C | U PINN | p PINN |",
                   "|---:|---|---:|---:|---:|---:|"]
        for frame in config["frames"]:
            pair = [lookup[m,code,"all",frame] for m in ("C",name)]
            category = "опорный" if pair[0]["subset"] == "known" else "скрытый"
            numbers = [decimal(r[f]) for r in pair for f in ("U_pct", "p_pct")]
            report.append("| " + " | ".join([decimal(frame/100), category, *numbers]) + " |")
        report.append("")
    pooled = {(r["model"],r["dataset"],r["band"],r["field"]): r for r in summary if r["subset"]=="hidden"}
    report += ["## Ошибки по расстоянию до стенки", "",
               "Для каждой полосы приводятся относительные ошибки по объединённым суммам квадратов восьми кадров "
               "и максимальные покадровые ошибки PINN. Первые пять строк получены на 512 нативных вершинах на кадр. "
               "Две последние делят контрольный нативный объём по расстоянию 500 мкм.", "",
               "| Выборка и слой | U модели C | p модели C | U PINN | p PINN | Макс. U PINN (время, с) | Макс. p PINN (время, с) |",
               "|---|---:|---:|---:|---:|---:|---:|"]
    strata = [("native_wall",b,b.removesuffix("um").replace("-","–") + " мкм") for b in LAYERS]
    strata += [("native_lumen","wall_lt_500um","Объём <500 мкм"), ("native_lumen","wall_ge_500um","Объём ≥500 мкм")]
    for code, band, label in strata:
        items = [pooled[m,code,band,f] for m in ("C",name) for f in ("U","p")]
        values = [decimal(r["pooled_pct"]) for r in items]
        worst = [decimal(r["worst_frame_pct"]) + " (" + decimal(r["worst_frame_time_s"]) + ")" for r in items[2:]]
        report.append("| " + " | ".join([label,*values,*worst]) + " |")
    report += ["", "### Пристеночная ошибка PINN на каждом скрытом кадре", "",
               "В каждой ячейке указаны ошибки скорости и давления в процентах через косую черту.", "",
               "| Время, с | 10–25 мкм | 25–50 мкм | 50–100 мкм | 100–200 мкм | 200–500 мкм |",
               "|---:|---:|---:|---:|---:|---:|"]
    for frame in config["frames"]:
        bands = [lookup[name, "native_wall", band, frame] for band in LAYERS]
        if bands[0]["subset"] == "hidden":
            entries = [decimal(r["U_pct"]) + " / " + decimal(r["p_pct"]) for r in bands]
            report.append("| " + " | ".join([decimal(frame/100), *entries]) + " |")
    report += ["", "Покадровые значения для всех слоёв, суммы квадратов и число точек записаны в "
               "`per_frame.csv` рядом с `freeze.json` и `decision.json` в каталоге оценки.", ""]
    destination.write_text("\n".join(report), encoding="utf-8")


def draw(folder, destination):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    rows = read_csv(folder / "per_frame.csv")
    summary = read_csv(folder / "summary.csv")
    config = json.loads((folder / "freeze.json").read_text(encoding="utf-8"))
    frames = config["frames"]
    times = [frame / 100 for frame in frames]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.15), layout="constrained",
                             gridspec_kw={"width_ratios": [1.26, 1.26, 1]})
    handles = []
    anchor_color = "#e5ecf3"
    threshold_color = "#a35526"
    for model, label, color, marker in (("C", "Модель C", "#626978", "s"), (config["model"], "Автономная PINN", "#006f78", "o")):
        native = [r for r in rows if r["model"] == model and r["dataset"] == "native_lumen"
                  and r["band"] == "all"]
        native.sort(key=lambda r: int(r["frame_id"]))
        if [int(r["frame_id"]) for r in native] != frames or [float(r["time_s"]) for r in native] != times:
            raise ValueError(f"Incomplete or inconsistent volume time series for {model}")
        for ax, key in zip(axes, ("U_pct", "p_pct")):
            ax.plot(times, [float(r[key]) for r in native], marker=marker, color=color,
                    linewidth=1.8, markersize=4.8, clip_on=False)
        bands = {r["band"]: r for r in summary if r["model"] == model and r["dataset"] == "native_wall"
                 and r["subset"] == "hidden" and r["field"] == "U"}
        line, = axes[2].plot(range(len(LAYERS)), [float(bands[b]["pooled_pct"]) for b in LAYERS],
                             marker=marker, color=color, linewidth=1.8, markersize=5, label=label)
        handles.append(line)
    anchor_times = [float(r["time_s"]) for r in rows if r["model"] == "C" and r["dataset"] == "native_lumen"
                    and r["band"] == "all" and r["subset"] == "known"]
    for ax, title in zip(axes, ("Скорость в объёме", "Давление в объёме", "Скорость у стенки")):
        ax.axhline(10, color=threshold_color, linewidth=1.2, linestyle="--", zorder=1.5)
        ax.set_title(title, fontsize=12, loc="left", pad=12)
        ax.set_ylim(bottom=0)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    for ax in axes[:2]:
        for t in anchor_times:
            ax.axvspan(t - .0014, t + .0014, color=anchor_color, linewidth=0, zorder=0)
        ax.set_xticks(times, [decimal(t) for t in times], fontsize=9)
        ax.set_xlim(times[0] - .0025, times[-1] + .0025)
        ax.set_xlabel("Время, с")
    axes[0].set_ylabel("Относительная ошибка L₂, %")
    axes[2].set_xticks(range(len(LAYERS)), [b[:-2].replace("-", "–") for b in LAYERS], fontsize=9)
    axes[2].set_xlabel("Расстояние, мкм · 8 промежуточных кадров")
    handles.extend([Patch(facecolor=anchor_color, label="Кадр с обучающими данными CFD"),
                    Line2D([], [], color=threshold_color, linestyle="--", label="Порог 10%")])
    fig.legend(handles=handles, loc="outside lower center", ncols=4, frameon=False, fontsize=10)
    fig.savefig(destination, dpi=160, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("score", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--figure", type=Path, help="Optional PNG of volume and wall-layer errors")
    args = parser.parse_args()
    render(args.score, args.output)
    if args.figure:
        draw(args.score, args.figure)
