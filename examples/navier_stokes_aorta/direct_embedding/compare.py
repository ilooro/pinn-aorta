"""Join frozen scores for the direct network, the three-branch PINN and C."""
import argparse
import csv
import hashlib
import json
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def indexed(rows, name):
    records = [r for r in rows if r["model"] == name]
    result = {(int(r["frame_id"]), r["dataset"], r["band"]): r for r in records}
    if len(result) != len(records):
        raise ValueError(f"Repeated controls for {name}")
    return result


def compare(direct_dir, baseline_dir, destination):
    spec = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
    baseline_csv = baseline_dir / "per_frame.csv"
    if hashlib.sha256(baseline_csv.read_bytes()).hexdigest() != spec["reference_scores_sha256"]:
        raise ValueError("Unexpected three-branch baseline")
    freeze = json.loads((direct_dir / "freeze.json").read_text(encoding="utf-8"))
    if freeze["protocol"]["sha256"] != spec["base_protocol_sha256"]:
        raise ValueError("Scoring protocols differ")
    label = freeze["model"]
    orig, new = read(baseline_csv), read(direct_dir / "per_frame.csv")
    models = {"C": indexed(orig, "C"), "three_branch": indexed(orig, spec["reference_three_branch"]),
              "direct": indexed(new, label)}
    if models["direct"].keys() != models["three_branch"].keys():
        raise ValueError("Expected the complete series for all three populations and all bands")
    rows = []
    for key, direct in sorted(models["direct"].items()):
        result = {k: direct[k] for k in ("frame_id", "time_s", "subset", "dataset", "band", "n")}
        for name, model in models.items():
            score = model[key]
            if any(float(score[k]) != float(direct[k]) for k in ("n", "U_ref", "p_ref")):
                raise ValueError(f"Different CFD denominator at {key} for {name}")
            for k in ("U_pct", "p_pct", "U_rmse", "p_rmse"):
                result[f"{name}_{k}"] = score[k]
        rows.append(result)
    with destination.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def plot(rows, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.2), sharex=True, layout="constrained")
    for pair, dataset, title in zip(axes, ("native_lumen", "native_wall"),
                                    ("Весь просвет", "Слой 10–500 мкм")):
        series = [r for r in rows if r["dataset"] == dataset and r["band"] == "all" and r["subset"] == "hidden"]
        times = [float(r["time_s"]) for r in series]
        for ax, metric, quantity in zip(pair, ("U_pct", "p_pct"), ("скорость", "давление")):
            for name, label, color, marker in (("three_branch", "Три ветви", "#bb6100", "o"),
                                               ("direct", "Один декодер", "#176984", "s")):
                ax.plot(times, [float(r[f"{name}_{metric}"]) for r in series], color=color,
                        marker=marker, linewidth=1.6, markerfacecolor="white", label=label)
            ax.axhline(10, color="#595959", linestyle="--", linewidth=1, label="Порог 10%")
            ax.set_title(f"{title}, {quantity}")
            ax.set_ylabel("Относительная ошибка, %")
            ax.set_ylim(bottom=0)
            ax.set_xticks(times, [f"{t:.2f}".replace(".", ",") for t in times])
            ax.grid(axis="y", alpha=.22)
    for ax in axes[-1]:
        ax.set_xlabel("Время, с")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(destination, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct-dir", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    joined = compare(args.direct_dir, args.baseline_dir, args.out)
    if args.figure:
        plot(joined, args.figure)
