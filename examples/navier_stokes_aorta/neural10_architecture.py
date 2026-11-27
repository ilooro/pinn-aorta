"""Draw the trained aorta PINN and trace one interior query through its forward pass."""
import argparse
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import torch

from .neural10_slabs import load_model


@torch.inference_mode()
def example(checkpoint):
    torch.set_num_threads(2)
    model = load_model(checkpoint, "cpu")
    # A verified interior collocation centre. No data arrays are needed here.
    query = torch.tensor([[-.007105875, -.013038077, -.083417319, 4.12]])
    t = query[:, 3]
    features = model.encode(query[:, :3])
    modes = model.anchor_modes(features)
    gate = torch.tanh(features["depth"] / .00045)
    display = torch.tensor([2, 3])  # w (z-velocity) and p.
    weights_u, weights_p = model.temporal(t)
    anchors = modes[0, :3].clone()
    anchors[:, :3] *= gate
    base = torch.cat(((weights_u[0, :, None] * anchors[:, :3]).sum(0),
                      (weights_p[0] * anchors[:, 3]).sum().reshape(1)))
    clock_u, clock_p = model.clock(t)
    global_modes = modes[0, 3:]
    global_term = torch.cat(((clock_u[0, 3:, None] * global_modes[:, :3]).sum(0) * gate,
                             (clock_p[0, 3:] * global_modes[:, 3]).sum().reshape(1)))
    full = model(query)[0]
    # Isolate the local term using the same decoder with and without its spatial gate.
    both_global = model.decode(dict(features, envelope=torch.zeros_like(features["envelope"])), t)[0]
    local_term = full - both_global
    torch.testing.assert_close(base + global_term + local_term, full, atol=2e-6, rtol=1e-6)
    return dict(anchors=anchors[:, display], weights=torch.stack((weights_u[0], weights_p[0])),
                base=base[display], global_term=global_term[display], local_term=local_term[display],
                full=full, xyz_mm=query[0, :3] * 1000, depth_mm=features["depth"].item() * 1000)


def num(x, places=3, signed=False):
    spec = f"{'+' if signed else ''}.{places}f"
    return format(float(x), spec).replace("-", "−").replace(".", ",")


def draw(sample, output):
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": "aorta-architecture"})
    fig = plt.figure(figsize=(12.5, 8.65), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1200), ylim=(830, 0))
    ax.axis("off")
    dark, gray, rule = "#102832", "#38505b", "#526873"
    blue, purple, green = "#18557e", "#594391", "#0e6154"

    def txt(x, y, value, size=13, color=dark, weight="normal", align="left"):
        ax.text(x, y, value, fontsize=size, color=color, weight=weight, ha=align, va="center")

    def box(x, y, w, h, face, edge):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=10",
                                    facecolor=face, edgecolor=edge, linewidth=1.0))

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                    mutation_scale=13, color=rule, lw=1.5, shrinkA=1, shrinkB=1))

    def table(x, positions, rows):
        for column, value in zip(positions, ["4,10 с", "4,15 с", "4,20 с"]):
            txt(column, 278, value, size=12, color=gray, align="center")
        ax.plot([x, positions[-1] + 34], [295, 295], color="#c9d3d7", lw=.8)
        for y, (label, values) in zip([317, 348], rows):
            txt(x, y, label, size=13)
            for column, value in zip(positions, values):
                txt(column, y, value, size=14, align="center")

    txt(37, 35, "Как одна PINN вычисляет скорость и давление", size=23, weight="bold")
    txt(38, 72, "Проследим компоненту скорости w вдоль оси z и кинематическое давление p в одной точке. Числа округлены.",
        size=13.2, color=gray)
    box(38, 96, 1124, 54, "#f0f4f5", "#cbd6d9")
    coordinates = "    ".join(f"{n} = {num(v)} мм" for n, v in zip(("x", "y", "z"), sample["xyz_mm"]))
    txt(58, 123, "Запрос к модели", size=13, weight="bold")
    txt(285, 123, coordinates, size=14)
    txt(955, 123, "t = 4,12 с", size=15, weight="bold", color=purple)
    arrow(310, 151, 310, 173)
    arrow(890, 151, 890, 173)

    box(38, 176, 545, 233, "#eef6fa", "#adc7d7")
    txt(58, 204, "Координаты → три опорных поля", size=16.5, weight="bold", color=blue)
    txt(58, 236, "Кубические сплайны дают значения в этой точке.")
    anchors = sample["anchors"]
    table(58, [287, 402, 515], [("w, м/с", [num(v) for v in anchors[:, 0]]),
                                 ("p, м²/с²", [num(v) for v in anchors[:, 1]])])
    txt(58, 382, f"До стенки {num(sample['depth_mm'], 2)} мм. Расстояние задаёт вклад", size=11.6, color=gray)
    txt(58, 399, "пристеночных весов и затухание скорости.", size=11.6, color=gray)

    box(617, 176, 545, 233, "#f4f1fa", "#cec1e0")
    txt(637, 204, "Время → веса трёх опор", size=16.5, weight="bold", color=purple)
    txt(637, 236, "По сохранённому закону скорости на входе q(t).")
    table(637, [861, 975, 1090], [("Для скорости", [num(v, 2) for v in sample["weights"][0]]),
                                  ("Для давления", [num(v, 2) for v in sample["weights"][1]])])
    txt(637, 382, "Для U учитываются q и интеграл q² по времени.", size=11.6, color=gray)
    txt(637, 399, "Для p — ускорение dq/dt и сглаженная величина q·|q|.", size=11.6, color=gray)

    arrow(310, 410, 460, 453)
    arrow(890, 410, 740, 453)
    box(252, 456, 696, 95, "#f2f5f6", "#c1cfd3")
    txt(600, 479, "Базовый прогноз в 4,12 с", size=16.7, weight="bold", align="center")
    txt(600, 507, "Для каждого поля умножаем три значения на их веса и складываем.", size=12.5, align="center")
    base_w, base_p = sample["base"]
    txt(600, 534, f"w₀ = {num(base_w, 4)} м/с         p₀ = {num(base_p, 4)} м²/с²",
        size=14, weight="bold", align="center")
    arrow(600, 552, 600, 594)

    box(38, 600, 308, 137, "#eff7f3", "#a8c9b8")
    txt(55, 626, "Поправка во всей аорте", size=14.3, color=green, weight="bold")
    txt(55, 655, "Меняет только скорость.", size=12.3)
    txt(55, 691, f"Δw = {num(sample['global_term'][0], 4, True)} м/с", size=14, weight="bold")
    txt(55, 716, "Вычисляется по (x, y, z, t).", size=11.5, color=gray)
    box(854, 600, 308, 137, "#eff7f3", "#a8c9b8")
    txt(872, 626, "Поправка в области струи", size=13.7, color=green, weight="bold")
    txt(872, 655, "Меняет скорость и давление.", size=12.1)
    txt(872, 687, f"Δw = {num(sample['local_term'][0], 4, True)} м/с", size=13.4, weight="bold")
    txt(872, 712, f"Δp = {num(sample['local_term'][1], 4, True)} м²/с²", size=13.4, weight="bold")
    arrow(347, 670, 395, 670)
    arrow(853, 670, 805, 670)

    box(398, 597, 404, 145, "#173f46", "#173f46")
    txt(600, 624, "Итог = основа + две поправки", size=14.5, color="white", weight="bold", align="center")
    txt(600, 660, f"w = {num(sample['full'][2], 4)} м/с", size=18.5, color="white", weight="bold", align="center")
    txt(600, 697, f"p = {num(sample['full'][3], 4)} м²/с²", size=18.5, color="white", weight="bold", align="center")
    txt(600, 726, "Полный выход модели — (u, v, w, p).", size=11.5, color="#d2e6e5", align="center")
    txt(38, 776, "Что модель выучила заранее", size=13, weight="bold", color=dark)
    txt(38, 803, "Сплайны подогнаны по трём снимкам CFD. Обе поправки обучены по уравнениям течения и равны нулю в опорные моменты.",
        size=12.2, color=gray)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=170, facecolor="white")
    svg = StringIO()
    fig.savefig(svg, format="svg", facecolor="white", metadata={"Date": None})
    output.with_suffix(".svg").write_text(
        "\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_stem", type=Path)
    args = parser.parse_args()
    draw(example(args.checkpoint), args.output_stem)
