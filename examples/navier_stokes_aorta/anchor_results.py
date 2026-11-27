"""Render the frozen two-model field comparison and its preregistered decisions."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from .efficient_evaluate import ANCHORS, FRAMES, WALL_EDGES_UM


POPULATIONS = {
    "projected_test": "Проекция",
    "native_lumen": "Объём CFD",
    "native_wall": "Слой CFD 10–500 мкм",
}
WALL_BANDS = [f"{lo}-{hi}um" for lo, hi in zip(WALL_EDGES_UM, WALL_EDGES_UM[1:])]
COLORS = ("#49505b", "#007e7a")
FIELDS = {"U": "Скорость", "p": "Давление"}


def number(value, digits=2):
    return f"{value:.{digits}f}".replace(".", ",")


def table(columns, rows):
    def line(values):
        return "| " + " | ".join(str(v) for v in values) + " |"
    return [line(columns), line(["---"] * len(columns)), *(line(r) for r in rows), ""]


def compare(frame, pooled, candidate):
    rows = []

    def record(family, dataset, field, measure, time, c, new, tolerance):
        passed = (new - c <= tolerance) if family == "known_frame" else (new < c)
        rows.append(dict(family=family, dataset=dataset, field=field, measure=measure,
                         time_s=time, C_pct=c, candidate_pct=new, delta_pp=new - c,
                         allowed_delta_pp=tolerance, passed=bool(passed)))

    for dataset in POPULATIONS:
        for field in FIELDS:
            col = field + "_relative_l2"
            c, new = (100 * pooled.at[(m, dataset, "all", "hidden"), col]
                      for m in ("C", candidate))
            record("hidden_pooled", dataset, field, "pooled", None, c, new, 0)
            c, new = (100 * frame.loc[(m, dataset, "all", "known"), col]
                      for m in ("C", candidate))
            for time in np.asarray(ANCHORS) / 100:
                record("known_frame", dataset, field, "single_frame", time, c[time], new[time], .5)
            if dataset == "native_lumen":
                c, new = (100 * frame.loc[(m, dataset, "all", "hidden"), col]
                          for m in ("C", candidate))
                for measure in ("mean", "max"):
                    record("hidden_frames", dataset, field, measure, None,
                           getattr(c, measure)(), getattr(new, measure)(), 0)
    return pd.DataFrame(rows)


def style_axis(ax):
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(length=3, color="#888e94")
    ax.grid(axis="y", color="#d4dadd", linewidth=.7)
    ax.set_axisbelow(True)


def draw_frames(folder, frame, candidate):
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.8), layout="constrained", sharex=True)
    for j, (dataset, label) in enumerate(POPULATIONS.items()):
        for i, (field, name) in enumerate(FIELDS.items()):
            ax = axes[i, j]
            style_axis(ax)
            for time in np.asarray(ANCHORS) / 100:
                ax.axvline(time, color="#a4adb4", linewidth=.9, linestyle=":", zorder=0)
            for m, color, marker in zip(("C", candidate), COLORS, ("o", "D")):
                y = frame.loc[(m, dataset, "all"), field + "_relative_l2"].droplevel("subset").sort_index()
                ax.plot(y.index, 100 * y, label=m, color=color, lw=1.7, ms=4.2,
                        marker=marker, markeredgewidth=.6, markeredgecolor="white")
            ax.set_ylim(bottom=0)
            ax.set_xticks([4.10, 4.12, 4.15, 4.18, 4.20], ["4,10", "4,12", "4,15", "4,18", "4,20"])
            if i == 0:
                ax.set_title(label, fontsize=12)
            else:
                ax.set_xlabel("Время, с")
            if j == 0:
                ax.set_ylabel(f"{name}, ошибка L₂, %")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], color="#8d949d", linewidth=1.5, linestyle=":"))
    fig.legend(handles, [*labels, "Известное время"], loc="outside upper center",
               ncol=3, frameon=False, fontsize=10)
    fig.savefig(folder / "frame_errors.png", dpi=170, facecolor="white")
    plt.close(fig)


def draw_layers(folder, pooled, candidate):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5), layout="constrained")
    x = np.arange(len(WALL_BANDS))
    for ax, (field, title) in zip(axes, FIELDS.items()):
        style_axis(ax)
        for offset, m, color in zip((-.18, .18), ("C", candidate), COLORS):
            val = [100 * pooled.at[(m, "native_wall", band, "hidden"), field + "_relative_l2"]
                   for band in WALL_BANDS]
            ax.bar(x + offset, val, width=.34, color=color, label=m)
        ax.set_title(title)
        ax.set_ylabel("Объединённая ошибка L₂, %")
        ax.set_xticks(x, [v[:-2].replace("-", "–") for v in WALL_BANDS])
        ax.set_xlabel("Расстояние до стенки, мкм")
    axes[0].legend(loc="upper right", frameon=False, fontsize=9)
    fig.suptitle("Восемь промежуточных кадров, по 512 нативных вершин в слое", fontsize=13)
    fig.savefig(folder / "wall_layers.png", dpi=170, facecolor="white")
    plt.close(fig)


def render(folder):
    by = pd.read_csv(folder / "field_metrics_by_frame.csv")
    names = [n for n in by.model.unique() if n != "C"]
    if len(names) != 1 or "C" not in set(by.model):
        raise ValueError("Expected exactly C and the selected model")
    candidate = names[0]
    fields = by[by.band.eq("all")].groupby(["model", "dataset"]).time_s
    if (len(fields) != 6 or any(not np.array_equal(np.sort(np.round(t * 100)), FRAMES) for _, t in fields)):
        raise ValueError("The report requires all eleven frames of both models in every population")
    frame = by.set_index(["model", "dataset", "band", "subset", "time_s"], verify_integrity=True).sort_index()
    pooled = pd.read_csv(folder / "field_metrics_pooled.csv").set_index(
        ["model", "dataset", "band", "subset"], verify_integrity=True).sort_index()
    decisions = compare(frame, pooled, candidate)
    decisions.to_csv(folder / "criteria.csv", index=False)
    draw_frames(folder, frame, candidate)
    draw_layers(folder, pooled, candidate)
    text = [f"# Сравнение {candidate} с моделью C", ""]
    totals = decisions.groupby("family").passed.agg(["sum", "size"])
    wins = int(decisions.passed.sum())
    text.extend([f"Выполнено {wins} из {len(decisions)} заранее заданных проверок. "
                 + ("Модель выполнила все критерии." if wins == len(decisions)
                    else "Ниже перечислены показатели, по которым критерий не выполнен."), ""])
    conditions = {"hidden_pooled": "Объединённая ошибка U и p на скрытых кадрах ниже C в трёх выборках",
                  "hidden_frames": "Средняя и наихудшая покадровая ошибка U и p в объёме ниже C",
                  "known_frame": "На каждом известном кадре увеличение ошибки U и p не превышает 0,50 п. п."}
    text += table(["Критерий", "Выполнено"], [(title, f"{totals.at[k, 'sum']}/{totals.at[k, 'size']}")
                                               for k, title in conditions.items()])
    if wins < len(decisions):
        labels = {"pooled": "объединённая", "mean": "средняя", "max": "максимальная",
                  "single_frame": "покадровая"}
        failed = []
        for row in decisions[~decisions.passed].itertuples():
            scope = f"{number(row.time_s)} с" if pd.notna(row.time_s) else "скрытые"
            failed.append((scope, POPULATIONS[row.dataset], row.field, labels[row.measure],
                           number(row.C_pct, 3), number(row.candidate_pct, 3), number(row.delta_pp, 3)))
        text += table(["Кадры", "Выборка", "Поле", "Ошибка", "C, %", f"{candidate}, %", "Δ, п. п."], failed)
    text.extend(["## Объединённая ошибка на скрытых кадрах", "",
                 "Сравнение использует одни и те же точки и времена для обеих моделей. "
                 "L₂ суммирует квадраты ошибок и эталонов по всем точкам восьми кадров до деления и извлечения корня. "
                 "RMS скорости вычислен по норме векторной ошибки. Давление кинематическое, с нулём на обоих выходах. "
                 "Покадровый сдвиг давления не вычитался.", ""])
    main = []
    for dataset, label in POPULATIONS.items():
        for m in ("C", candidate):
            r = pooled.loc[(m, dataset, "all", "hidden")]
            main.append((label, m, number(100*r.U_relative_l2), number(100*r.p_relative_l2),
                         number(r.U_rmse, 4), number(r.p_rmse, 4)))
    text += table(["Выборка", "Модель", "U L₂, %", "p L₂, %", "U RMS, м/с", "p RMS, м²/с²"], main)
    distribution = []
    for dataset, label in POPULATIONS.items():
        for m in ("C", candidate):
            parts = [label, m]
            for field in FIELDS:
                vals = 100 * frame.loc[(m, dataset, "all", "hidden"), field + "_relative_l2"]
                parts.extend([number(vals.mean()), f"{number(vals.max())} ({number(vals.idxmax())} с)"])
            distribution.append(parts)
    text.extend(["## Средняя и наихудшая покадровые ошибки", "",
                 "Все восемь скрытых кадров имеют одинаковый вес при вычислении средней.", ""])
    text += table(["Выборка", "Модель", "U средняя, %", "U максимум, %", "p средняя, %", "p максимум, %"],
                  distribution)
    text.extend(["## Ошибки по кадрам", "",
                 f"В каждой ячейке приведены C / {candidate}, относительная L₂ в процентах. "
                 "Полужирным выделены максимумы среди восьми скрытых кадров для соответствующей модели и поля.", ""])
    times = []
    for fr in FRAMES:
        subset = "known" if fr in ANCHORS else "hidden"
        values = [number(fr / 100), "известный" if subset == "known" else "скрытый"]
        for dataset in POPULATIONS:
            for field in FIELDS:
                pair = []
                for m in ("C", candidate):
                    series = frame.loc[(m, dataset, "all", subset), field + "_relative_l2"]
                    val = number(100 * series.at[fr / 100])
                    pair.append(f"**{val}**" if subset == "hidden" and fr/100 == series.idxmax() else val)
                values.append(" / ".join(pair))
        times.append(values)
    text += table(["Время, с", "Кадр", "Проекция U", "Проекция p", "Объём U", "Объём p", "Слой U", "Слой p"], times)
    text.extend(["![Ошибки скорости и давления по кадрам](frame_errors.png)", "",
                 "## Расстояние до стенки", "",
                 f"Таблица показывает объединённые ошибки C / {candidate} в процентах. "
                 "В объёме координаты выбраны равномерно по просвету. В нативном пристеночном резерве "
                 "пять равных групп по числу вершин. Нижняя граница проекционного облака составляет 266 мкм.", ""])
    strata = []
    for dataset, bins in (("native_wall", WALL_BANDS),
                          ("native_lumen", ["wall_lt_500um", "wall_ge_500um"]),
                          ("projected_test", ["wall_lt_500um", "wall_ge_500um"])):
        for band in bins:
            depth = {"wall_lt_500um": "<500", "wall_ge_500um": "≥500"}.get(band, band[:-2].replace("-", "–"))
            per_frame = int(pooled.at[("C", dataset, band, "hidden"), "n"]) // 8
            parts = [POPULATIONS[dataset], depth, per_frame]
            for subset in ("known", "hidden"):
                for field in FIELDS:
                    a, b = (100 * pooled.at[(m, dataset, band, subset), field + "_relative_l2"]
                            for m in ("C", candidate))
                    parts.append(f"{number(a)} / {number(b)}")
            strata.append(parts)
    text += table(["Выборка", "Слой, мкм", "Точек/кадр", "U известные", "p известные", "U скрытые", "p скрытые"],
                  strata)
    text.extend(["![Скорость и давление по нативным пристеночным слоям](wall_layers.png)", ""])
    if "support_disjoint" in by.band.values:
        text.extend(["## Проверка пространственного резерва на известных кадрах", "",
                     "В эту дополнительную выборку вошли точки, в чьих исходных CFD-ячейках отсутствуют нативные "
                     "обучающие вершины. Ошибки U и p объединены по трём известным кадрам. "
                     "Основные критерии рассчитаны на полных выборках.", ""])
        extra = []
        for dataset in ("projected_test", "native_lumen"):
            for m in ("C", candidate):
                r = pooled.loc[(m, dataset, "support_disjoint", "known")]
                extra.append((POPULATIONS[dataset], int(r["n"] // 3), m,
                              number(100*r.U_relative_l2, 3), number(100*r.p_relative_l2, 3),
                              number(r.U_rmse, 5), number(r.p_rmse, 5)))
        text += table(["Выборка", "Точек/кадр", "Модель", "U L₂, %", "p L₂, %",
                       "U RMS, м/с", "p RMS, м²/с²"], extra)
    text.extend([
                 "Промежуточные времена 4,11–4,14 и 4,16–4,19 с ранее использовались при исследовании и выборе "
                 "исторических моделей. Результаты характеризуют это окно и эти контрольные точки.", "",
                 "[Все ошибки и RMS по кадрам](field_metrics_by_frame.csv) · "
                 "[Точные значения по критериям](criteria.csv) · [Параметры оценки](evaluation_manifest.json)", ""])
    (folder / "RESULTS_RU.md").write_text("\n".join(text), encoding="utf-8")
    return decisions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    result = render(args.evaluation)
    print(result.groupby("family").passed.agg(["sum", "size"]).to_string())
