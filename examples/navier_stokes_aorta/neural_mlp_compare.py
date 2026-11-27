"""Compare frozen neural-on/off and spline predictions on the registered CFD frames."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


FRAMES = tuple(range(410, 421))
ANCHORS = (410, 415, 420)
HIDDEN = tuple(f for f in FRAMES if f not in ANCHORS)
FIELDS = ("U", "p")


def read_scores(folder, name):
    freeze = json.loads((folder / "freeze.json").read_text(encoding="utf-8"))
    if tuple(sorted(freeze["frames"])) != FRAMES:
        raise ValueError(f"Expected all 11 frames in {folder}")
    for item in [freeze["checkpoint"], freeze["protocol"], freeze["config"],
                 *freeze["dependencies"]]:
        with Path(item["path"]).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                raise ValueError(f"Frozen dependency changed: {item['path']}")
    with (folder / "per_frame.csv").open(encoding="utf-8", newline="") as stream:
        rows = [r for r in csv.DictReader(stream)
                if r["model"] == name and r["dataset"] == "native_lumen" and r["band"] == "all"]
    by_frame = {int(r["frame_id"]): r for r in rows}
    if len(rows) != len(FRAMES) or set(by_frame) != set(FRAMES):
        raise ValueError(f"Missing or duplicate frame for {name} in {folder}")
    for r in rows:
        for field in FIELDS:
            calculated = 100 * math.sqrt(float(r[field + "_sse"]) / float(r[field + "_ref"]))
            if not math.isclose(calculated, float(r[field + "_pct"]), rel_tol=1e-10):
                raise ValueError(f"Inconsistent percentage for {name} at frame {r['frame_id']}")
    return by_frame, freeze


def summarize(rows):
    score = {}
    for field in FIELDS:
        errors = {f: float(rows[f][field + "_pct"]) for f in HIDDEN}
        worst = max(errors, key=errors.get)
        score[field] = {"worst_pct": errors[worst], "worst_frame": worst,
                        "pooled_pct": 100 * math.sqrt(
                            sum(float(rows[f][field + "_sse"]) for f in HIDDEN) /
                            sum(float(rows[f][field + "_ref"]) for f in HIDDEN))}
    score["passing_frames"] = [f for f in HIDDEN
                               if all(float(rows[f][field + "_pct"]) < 10 for field in FIELDS)]
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("on", "off", "prior"):
        parser.add_argument("--" + key, type=Path, required=True, metavar="EVAL_DIR")
        parser.add_argument("--" + key + "-name", required=True, metavar="MODEL")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    scores = {}
    manifests = {}
    for key in ("on", "off", "prior"):
        scores[key], manifests[key] = read_scores(getattr(args, key), getattr(args, key + "_name"))
    if manifests["on"]["checkpoint"]["sha256"] != manifests["off"]["checkpoint"]["sha256"]:
        raise ValueError("Ablation must use the same checkpoint")
    if len({m["protocol"]["sha256"] for m in manifests.values()}) != 1:
        raise ValueError("Evaluation protocols differ")
    for f in FRAMES:
        for field in FIELDS:
            ref = float(scores["on"][f][field + "_ref"])
            if any(not math.isclose(ref, float(rows[f][field + "_ref"]), rel_tol=1e-10)
                   for rows in scores.values()):
                raise ValueError(f"Reference norms differ at frame {f}")
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    frame_rows = []
    for f in FRAMES:
        frame = {"frame_id": f, "time_s": f / 100, "observed": f in ANCHORS}
        for field in FIELDS:
            for key, rows in scores.items():
                frame[f"{key}_{field}_pct"] = float(rows[f][field + "_pct"])
            frame[f"off_minus_on_{field}_pp"] = frame[f"off_{field}_pct"] - frame[f"on_{field}_pct"]
        frame_rows.append(frame)
    with (output / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=frame_rows[0])
        writer.writeheader()
        writer.writerows(frame_rows)
    report = {key: summarize(rows) for key, rows in scores.items()}
    report["checkpoint_sha256"] = manifests["on"]["checkpoint"]["sha256"]
    report["primary_pass"] = report["on"]["passing_frames"] == list(HIDDEN)
    (output / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                            encoding="utf-8")
    labels = {"on": "С нейросетью", "off": "С отключённой сетью", "prior": "Прежняя сплайновая модель"}
    colors = {"on": "#007b74", "off": "#b04d18", "prior": "#495b94"}
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, constrained_layout=True)
    for ax, field, title in zip(axes, FIELDS, ("Скорость", "Кинематическое давление")):
        for key in ("prior", "off", "on"):
            ax.plot([f / 100 for f in FRAMES], [r[f"{key}_{field}_pct"] for r in frame_rows],
                    color=colors[key], label=labels[key], marker="o", markersize=4,
                    linestyle={"on": "-", "off": "--", "prior": ":"}[key])
        ax.axhline(10, color="#785247", linewidth=1, linestyle="--")
        for f in ANCHORS:
            ax.axvline(f / 100, color="#9ca5ad", linewidth=1, alpha=.45, zorder=0)
        ax.set_title(title, loc="left")
        ax.set_ylabel("Относительная L₂, %")
        ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, ncol=3, fontsize=9)
    axes[-1].set_xticks([f / 100 for f in FRAMES], [f"{f / 100:.2f}".replace(".", ",") for f in FRAMES])
    axes[-1].set_xlabel("Время, с. Вертикальные линии обозначают три опорных кадра.")
    fig.savefig(output / "comparison.png", dpi=160)
    plt.close(fig)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
