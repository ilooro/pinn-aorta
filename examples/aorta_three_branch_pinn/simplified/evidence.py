"""Collect the measured ablations and stage-level provenance of the December study."""
import argparse
import csv
from pathlib import Path

from ..neural10_data import read_json, sha, write_json
from .report import CASES


def collect(root, out):
    out.mkdir(parents=True, exist_ok=True)
    records, lineage, regions = [], {}, []
    archive = root.parent/"noisy_anchors_20261127"
    for case, level, seed in CASES:
        d = root / case
        score_dirs = [p for p in d.glob("*_score") if (p/"per_frame.csv").is_file()]
        for folder in sorted(score_dirs):
            source = folder/"per_frame.csv"
            with source.open(encoding="utf-8-sig") as f:
                rows = [r for r in csv.DictReader(f) if r["model"] != "C" and r["subset"]=="hidden" and r["band"]=="all"]
            for population in sorted({r["dataset"] for r in rows}):
                part = [r for r in rows if r["dataset"]==population]
                worst_u = max(part, key=lambda r: float(r["U_pct"]))
                worst_p = max(part, key=lambda r: float(r["p_pct"]))
                records.append(dict(case=case, run=folder.name.removesuffix("_score"), population=population,
                                    hidden_frames=len(part), worst_U_frame=worst_u["frame_id"], max_U=worst_u["U_pct"],
                                    worst_p_frame=worst_p["frame_id"], max_p=worst_p["p_pct"],
                                    source_sha256=sha(source)))
        for path in sorted(d.glob("*/development_regions.csv")):
            with path.open() as f:
                regions.extend(dict(case=case,run=path.parent.name,**row) for row in csv.DictReader(f))
        if case == "p25s27":
            data, jet, final = archive/"data25plus", archive/"jetCurlF", d/"raw"
        elif case == "clean":
            data, jet, final = d/"data", d/"replay/jet", d/"replay/final"
        else:
            data, jet, final = d/"data", d/"original/jet", d/"raw"
        manifest = read_json(data/"manifest.json")
        provenance = read_json(final/"config.json")
        if sha(jet/"model.pt") != provenance["source_sha256"] or sha(data/"manifest.json") != provenance["manifest_sha256"]:
            raise ValueError(f"Disconnected input lineage for {case}")
        pressure = read_json(d/"one_pressure/equivalence.json")
        if pressure["changed_tensors"] or pressure["direct_sha256"] != pressure["baseline_sha256"]:
            raise ValueError(f"Pressure equivalence failed for {case}")
        lineage[case] = dict(noise_pct=level, seed=seed, n=manifest["native_points_per_frame"],
            observation_manifest_sha256=sha(data/"manifest.json"), fields_sha256=manifest["sha256"],
            single_pressure_solve=pressure, jet_sha256=provenance["source_sha256"], final_sha256=sha(final/"model.pt"),
            final_elapsed_s=provenance["elapsed_s"], jet_inputs=read_json(jet/"freeze.json")["numerical_files_read"])
        if case == "p25s27":
            rebuilt=read_json((d/"rebuilt/manifest.json"))
            for frame in (410,415,420):
                name=f"frame_{frame}.npz"
                if rebuilt["sha256"][name]!=manifest["sha256"][name]:
                    import numpy as np
                    with np.load(data/name) as a, np.load(d/"rebuilt"/name) as b:
                        if a.files!=b.files or not all(np.array_equal(a[k],b[k]) for k in a.files):
                            raise ValueError("Archived noise realization differs")
            lineage[case]["regenerated_frame_arrays_equal"] = [410,415,420]
    for filename, values in (("ablations.csv", records), ("development_regions.csv", regions)):
        with (out/filename).open("w", newline="", encoding="utf-8-sig") as dst:
            writer = csv.DictWriter(dst, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    write_json(out/"lineage.json", lineage)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    collect(a.root, a.out)
