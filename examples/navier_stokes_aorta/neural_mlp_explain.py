"""Illustrate the temporal weights at 4.12 s without using any flow data."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


OUTPUT = Path(__file__).resolve().parents[2] / "artifacts/neural_mlp_20261123/correction_weights.png"
BLUE = "#166185"
ORANGE = "#B24E20"
DARK = "#192D38"
GREY = "#52626B"
TEAL = "#166A63"


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": DARK, "axes.labelcolor": GREY, "axes.edgecolor": GREY,
                         "xtick.color": GREY, "ytick.color": GREY, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(11, 8), facecolor="white")
    label = fig.text
    label(.075, .947, "Как рассчитывается поправка в 4,12 с", fontsize=23, weight="bold")
    label(.075, .906, "Доля интервала между опорами   s = (4,12 − 4,10) / (4,15 − 4,10) = 0,4.", fontsize=13, color=GREY)
    label(.075, .837, "Две формы глобальной поправки", fontsize=17, weight="bold")

    ax = fig.add_axes([.105, .535, .465, .25])
    s = np.linspace(0, 1, 401)
    t = 4.10 + .05*s
    first = 4*s*(1-s)
    second = first*(2*s-1)
    ax.axhline(0, color="#829198", lw=.9)
    ax.axvline(4.12, color=GREY, ls=":", lw=1.2)
    ax.plot(t, first, color=BLUE, lw=2.7)
    ax.plot(t, second, color=ORANGE, lw=2.7, ls="--")
    ax.scatter([4.12, 4.12], [.96, -.192], c=[BLUE, ORANGE], s=45, zorder=4)
    ax.scatter([4.10, 4.15], [0, 0], s=27, c=DARK, zorder=4)
    ax.set(xlim=(4.0985, 4.1515), ylim=(-.53, 1.16), ylabel="Вес")
    ax.set_xticks(np.linspace(4.1, 4.15, 6), ["4,10", "4,11", "4,12", "4,13", "4,14", "4,15"])
    ax.set_yticks([-.4, 0, .4, .8, 1.0], ["−0,4", "0", "0,4", "0,8", "1"])
    ax.set_xlabel("Время, с", labelpad=4)
    ax.tick_params(length=3, labelsize=10)
    ax.spines[["right", "top"]].set_visible(False)
    label(.615, .762, r"$4s(1-s)$", fontsize=15, color=BLUE)
    label(.615, .730, "Общий изгиб. В 4,12 с вес равен 0,96.", fontsize=11.2)
    label(.615, .677, r"$4s(1-s)(2s-1)$", fontsize=15, color=ORANGE)
    label(.615, .645, "Меняет знак в середине. Вес −0,192.", fontsize=11.2)
    label(.615, .580, "Для одной компоненты скорости", fontsize=11.2)
    label(.615, .540, r"$\Delta u = 0{,}96\,A - 0{,}192\,B$", fontsize=16, weight="bold")
    label(.075, .441, "A и B получаем из обученных коэффициентов соседних пространственных узлов.",
          fontsize=11.3, color=GREY)
    fig.add_artist(plt.Line2D([.075, .95], [.412, .412], transform=fig.transFigure, color="#D8E1E3", lw=1))

    label(.075, .360, "Одиннадцать внутренних узлов локальной поправки", fontsize=17, weight="bold")
    label(.075, .320, "Интервал разбит на 12 равных частей. На двух концах поправка равна нулю.",
          fontsize=11.5, color=GREY)
    full = fig.add_axes([.095, .215, .43, .073])
    full.set(xlim=(-.5, 12.5), ylim=(-.8, 1.3))
    full.axis("off")
    full.plot([0, 12], [0, 0], color="#9AAAB0", lw=2)
    full.plot([4, 5], [0, 0], color=TEAL, lw=5)
    full.scatter(np.arange(1, 12), np.zeros(11), s=26, color=TEAL, zorder=3)
    full.scatter([0, 12], [0, 0], s=36, color="white", edgecolors=DARK, lw=1.4, zorder=3)
    full.scatter([4.8], [.55], marker="v", color=DARK, s=32)
    for i, text in ((0, "4,10"), (12, "4,15")):
        full.text(i, -.52, text, ha="center", va="center", fontsize=10.5)
    label(.095, .182, "13 границ − 2 конца = 11 внутренних узлов.", fontsize=11.5)
    label(.095, .130, "Для 4,12 с нужны только узлы № 4 и № 5.", fontsize=11.1, color=GREY)

    label(.590, .268, "Выбранный отрезок крупнее", fontsize=12.4, weight="bold")
    zoom = fig.add_axes([.590, .133, .343, .115])
    zoom.set(xlim=(-.16, 1.18), ylim=(-.65, .83))
    zoom.axis("off")
    zoom.plot([0, 1], [0, 0], color=TEAL, lw=3)
    zoom.scatter([0, 1], [0, 0], s=46, c=TEAL, zorder=3)
    zoom.scatter([.8], [0], marker="v", c=DARK, s=55, zorder=4)
    for point, stamp in ((0, "4,11667"), (1, "4,12083")):
        zoom.text(point, -.32, stamp, ha="center", fontsize=10.5)
    zoom.text(.8, .31, "4,12 с", ha="center", fontsize=11, weight="bold")
    label(.590, .107, "20% поправки № 4 + 80% поправки № 5", fontsize=12.2, color=TEAL, weight="bold")
    label(.075, .041, "В модели NeuralJetCold общая сеть вычисляет амплитуды локальной поправки в узлах струи.",
          fontsize=11.4, color=GREY)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
