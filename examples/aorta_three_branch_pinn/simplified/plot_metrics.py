"""Render the clean frame errors and the matched noise study from the verified paired table."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot(source, output):
    with source.open(encoding="utf-8-sig") as stream:
        rows = [r for r in csv.DictReader(stream) if r["band"]=="all"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), layout="constrained")
    ink, blue, red, gray = "#124a62", "#007e9d", "#ac493c", "#66727c"
    for ax in axes:
        ax.axhline(10, color=red, linestyle=":", lw=1.5)
        ax.spines[["right","top"]].set_visible(False)
        ax.grid(axis="y", color="#dde4e6", linewidth=.6)
        ax.set_ylim(bottom=0)
        ax.set_ylabel("Относительная L₂-ошибка, %")
    for ax, field, title in zip(axes[:2], ("U","p"), ("Скорость на чистых кадрах","Давление на чистых кадрах")):
        for method, pop, label, color, style in (
                ("original","native_lumen","Исходная, просвет",gray,"--"),
                ("simplified","native_lumen","Новая, просвет",ink,"-"),
                ("simplified","native_wall","Новая, слой 10–500 мкм",blue,"-.")):
            part = sorted((r for r in rows if r["case"]=="clean" and r["population"]==pop),key=lambda r:r["frame_id"])
            ax.plot([float(r["time_s"]) for r in part], [float(r[f"{method}_{field}_pct"]) for r in part],
                    color=color, ls=style, marker="o", ms=3, label=label)
        ax.set(xticks=[4.10,4.12,4.14,4.16,4.18,4.20], xlabel="Время, с", title=title, ylim=(0,18))
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    ax=axes[2]
    seeds = sorted({r["noise_seed"] for r in rows if r["noise_seed"]})
    markers = ("o", "s", "^", "D", "v")
    for index, seed in enumerate(seeds):
        marker = markers[index % len(markers)]
        offset = 1.3 * (index - (len(seeds) - 1) / 2)
        for field,color in (("U",ink),("p",blue)):
            for level in (0,10,25,50):
                part = [r for r in rows if r["subset"]=="hidden" and r["population"]=="native_lumen" and
                        (r["case"]=="extended" if level==0 else int(r["noise_pct"])==level and r["noise_seed"]==seed)]
                if not part or (level == 0 and index > 0):
                    continue
                ax.scatter(level+(offset if level else 0), max(float(r[f"simplified_{field}_pct"]) for r in part),
                           marker=marker, facecolors=color if field=="U" else "white", edgecolors=color, s=35,zorder=3)
    ax.set(title="Худший скрытый кадр, просвет", xlabel="Шум в наблюдениях, %", xticks=[0,10,25,50], xlim=(-3,54), ylim=(0,15))
    handles=[Line2D([],[],ls="",marker=markers[i % len(markers)],color=gray,label="seed "+seed)
             for i,seed in enumerate(seeds)]
    handles += [Line2D([],[],ls="",marker="o",mfc=mfc,mec=col,label=label) for mfc,col,label in ((ink,ink,"Скорость"),("white",blue,"Давление"))]
    ax.legend(handles=handles,frameon=False,fontsize=8,loc="lower right",ncol=2)
    fig.savefig(output,dpi=175,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("table",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    plot(a.table,a.output)
