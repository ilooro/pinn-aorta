"""Pair frozen frame metrics against the immediate six-stage baseline."""
import argparse
import csv
from pathlib import Path

from ..neural10_data import REPO, read_json, verify, write_json
from ..simplified.report import CASES, rows


def frame_tables(records, summary, cases):
    def pair(u, p):
        return f"{u:.3f} / {p:.3f}".replace(".", ",")

    lines = ["# Ошибки скорости и кинематического давления", "",
             "Значения в ячейках даны в процентах в порядке U / p. Для скорости норма объединяет три компоненты.", "",
             "## Чистые наблюдения", "",
             "| Время, с | Кадр | Базовая, просвет | Новая, просвет | Базовая, стенка | Новая, стенка |",
             "|---:|---|---:|---:|---:|---:|"]
    clean = {(r["frame_id"], r["population"]): r for r in records if r["case"] == "clean" and r["band"] == "all"}
    for frame in range(410, 421):
        kind = "опора" if frame in (410, 415, 420) else "скрытый"
        cells = []
        for pop in ("native_lumen", "native_wall"):
            row = clean[frame, pop]
            for model in ("original", "simplified"):
                cells.append(pair(row[model + "_U_pct"], row[model + "_p_pct"]))
        lines.append(f"| {frame/100:.2f} | {kind} | " + " | ".join(cells) + " |")
    lines += ["", "## Максимумы по восьми скрытым кадрам просвета", "",
              "| Шум | Seed | Базовая U / p | Прошли | Новая U / p | Прошли | Кадры с превышением у новой |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for case, level, seed in cases:
        row = summary[case]
        a, b = [row[k]["native_lumen_hidden"] for k in ("baseline", "new")]
        noise = f"{level}%" + (" на расширенной геометрии" if case == "extended" else "")
        failed = ", ".join(f"{frame/100:.2f}" for frame in b["failed"]) or "—"
        lines.append(f"| {noise} | {seed or '—'} | {pair(a['max_U'], a['max_p'])} | {a['passed']}/8 | "
                     f"{pair(b['max_U'], b['max_p'])} | {b['passed']}/8 | {failed} |")
    lines += ["", "Полные данные включают известные кадры, скрытые кадры, проекционный контроль и пять пристеночных полос. "
              "[Скачать CSV](per_frame.csv)", ""]
    return "\n".join(lines)


def compare(study, baseline, out, holdout=None):
    published = Path(__file__).parents[1] / "simplified/results"
    registered = read_json(published / "paired_summary.json")
    lineage = read_json(published / "lineage.json")
    records, summary = [], {}
    cases = list(CASES)
    inputs = {case: (baseline / case / ("package_score" if case == "clean" else "raw_score"),
                     study / (case + "_score"), lineage[case]["observation_manifest_sha256"],
                     lineage[case]["final_sha256"]) for case, _, _ in cases}
    if holdout:
        registration = read_json(holdout / "registration.json")
        verify(Path(__file__).with_name("recipe.json"), registration["final_recipe_sha256"])
        cases.append(("holdout25", round(100 * registration["level"]), registration["seed"]))
        base_model = holdout / "baseline/final/model.pt"
        base_record = read_json(base_model.with_name("freeze.json"))
        verify(base_model, base_record["model_sha256"])
        verify(base_model.with_name("config.json"), base_record["config_sha256"])
        manifest_hash = read_json(base_model.with_name("config.json"))["manifest_sha256"]
        verify(holdout / "data/manifest.json", manifest_hash)
        inputs["holdout25"] = (holdout / "baseline_score", holdout / "new_score",
                               manifest_hash, base_record["model_sha256"])
    for case, noise, seed in cases:
        before, after, manifest_hash, baseline_hash = inputs[case]
        if case in registered:
            verify(before / "per_frame.csv", registered[case]["simplified"]["score_sha256"])
        before_id = read_json(before / "freeze.json")["checkpoint"]["sha256"]
        if before_id != baseline_hash:
            raise ValueError(f"Baseline checkpoint differs for {case}")
        frozen = read_json(after / "freeze.json")
        after_id = frozen["checkpoint"]["sha256"]
        checkpoint = REPO / frozen["checkpoint"]["path"]
        verified = read_json(checkpoint.with_name("freeze.json"))
        verify(checkpoint, after_id)
        if verified["model_sha256"] != after_id or verified["manifest_sha256"] != manifest_hash:
            raise ValueError(f"Different observation bundle or weights for {case}")
        if frozen["protocol"]["sha256"] != read_json(before / "freeze.json")["protocol"]["sha256"]:
            raise ValueError("Control registration differs")
        old, new = rows(before / "per_frame.csv"), rows(after / "per_frame.csv")
        if len(old) != 132 or old.keys() != new.keys():
            raise ValueError(f"Incomplete paired scores for {case}")
        for (frame, pop, band), a in old.items():
            b = new[frame, pop, band]
            if any(float(a[f]) != float(b[f]) for f in ("n", "U_ref", "p_ref")):
                raise ValueError((case, frame, pop, band))
            item = dict(case=case, noise_pct=noise, noise_seed=seed, frame_id=frame, time_s=frame/100,
                        subset=a["subset"], population=pop, band=band, n=a["n"])
            for family, values in [("original", a), ("simplified", b)]:
                for field in ("U_pct", "p_pct", "U_rmse", "p_rmse", "p_mean_bias"):
                    item[family + "_" + field] = float(values[field])
            records.append(item)
        result = dict(observation_sha256=verified["manifest_sha256"], baseline_sha256=before_id,
                      new_sha256=after_id, elapsed_neural_s=verified["elapsed_s"])
        for label, table in [("baseline", old), ("new", new)]:
            result[label] = {}
            for pop in ("native_lumen", "native_wall", "projected_test"):
                for subset in ("known", "hidden"):
                    part = [v for (_, p, band), v in table.items()
                            if p == pop and band == "all" and v["subset"] == subset]
                    failures = [int(v["frame_id"]) for v in part if max(float(v[k]) for k in ("U_pct","p_pct")) >= 10]
                    result[label][pop + "_" + subset] = dict(max_U=max(float(v["U_pct"]) for v in part),
                        max_p=max(float(v["p_pct"]) for v in part), passed=len(part)-len(failures), failed=failures)
        summary[case] = result
    out.mkdir(parents=True, exist_ok=True)
    with (out / "per_frame.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    write_json(out / "summary.json", summary)
    (out / "frames_ru.md").write_text(frame_tables(records, summary, cases), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "baseline", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--holdout", type=Path)
    a = p.parse_args()
    compare(a.study, a.baseline, a.out, a.holdout)
