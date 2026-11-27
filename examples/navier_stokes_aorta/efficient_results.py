"""Summarize frozen scores, including absolute errors, physical constraints and a figure."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def root_mean_square(values):
    return np.sqrt(np.mean(np.square(values)))


def summarize(folder):
    scores = pd.read_csv(folder/"field_metrics_pooled.csv")
    primary = scores[(scores.band == "all") & (scores.subset == "hidden")]
    fields = primary.pivot(index="model", columns="dataset", values=["U_relative_l2", "p_relative_l2"])
    fields.columns = [f"{dataset}_{field}_pct" for field, dataset in fields.columns]
    result = fields * 100
    physics = pd.read_csv(folder/"physics_by_time.csv")
    primary = physics[physics.stencil_ratio == 1]
    pooled = primary.groupby(["model", "region"])[["momentum_rms", "divergence_rms"]].agg(root_mean_square)
    for key in pooled.index.get_level_values("region").unique():
        for metric in pooled:
            result[f"{key}_{metric}"] = pooled.xs(key, level="region")[metric]
    flux = pd.read_csv(folder/"flux_by_time.csv")
    for model, group in flux.groupby("model"):
        denom = root_mean_square(group.prescribed_m3_s)
        result.loc[model, "outlet_imbalance_rms_pct_of_inlet"] = 100*root_mean_square(
            group.imbalance_outlet_m3_s)/denom
    result.to_csv(folder/"comparison.csv")
    return result


def figure(folder, names):
    frame = pd.read_csv(folder/"field_metrics_by_frame.csv")
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 6.7), constrained_layout=True, sharex=True)
    colors = ["#2c343f", "#007d8a", "#ba512d", "#4a66ad", "#9a4696"]
    symbols = ["o", "s", "^", "D", "v"]
    for j, (panel, label) in enumerate((("projected_test", "Проекция, 100 000 точек"),
                                        ("native_lumen", "Объём CFD, 23 410 точек"),
                                        ("native_wall", "Слой 10–500 мкм, 2 560 вершин"))):
        for k, name in enumerate(names):
            rows = frame[(frame.model == name) & (frame.dataset == panel) & (frame.band == "all")]
            if len(rows) != 11:
                raise ValueError(f"Missing frames for {name}, {panel}")
            for i, field in enumerate(("U", "p")):
                ax = axes[i, j]
                ax.plot(rows.time_s, rows[field+"_relative_l2"]*100, marker=symbols[k], ms=3.5,
                        color=colors[k], label=name, lw=1.7)
                if k == 0:
                    for t in (4.1, 4.15, 4.20):
                        ax.axvline(t, color="#a4a8ac", lw=.85, ls=":", zorder=0)
                    ax.grid(axis="y", alpha=.25)
                    ax.spines[["right", "top"]].set_visible(False)
                    ax.set_xticks([4.10, 4.12, 4.15, 4.18, 4.20])
        axes[0, j].set_title(label)
        axes[1, j].set_xlabel("Время, с")
        for ax in axes[:, j]:
            ax.set_ylim(bottom=0)
    axes[0, 0].set_ylabel("Ошибка скорости L₂, %")
    axes[1, 0].set_ylabel("Ошибка давления L₂, %")
    fig.suptitle("Ошибки по кадрам. Пунктиром отмечены три известных времени", fontsize=15)
    axes[0, 0].legend(fontsize=9, frameon=False)
    fig.savefig(folder/"frame_errors.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--plot-models", nargs="+")
    args = parser.parse_args()
    table = summarize(args.folder)
    if args.plot_models:
        figure(args.folder, args.plot_models)
    print(table.round(3).to_string())
