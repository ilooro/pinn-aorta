"""Select a cap-constrained checkpoint from full, immutable, per-frame scores."""
import argparse
import csv
import json
from pathlib import Path

from .. import neural10_eval as registered


def summarize(folder):
    frozen = json.loads((folder / "freeze.json").read_bytes())
    name = frozen["model"]
    if frozen["frames"] != list(range(410, 421)) or set(frozen["populations"]) != set(registered.POPULATIONS):
        raise ValueError(f"Expected the complete three-population evaluation: {folder}")
    for key in ("checkpoint", "config", "protocol"):
        item = frozen[key]
        if registered.ev.digest(registered.ev.REPO / item["path"]) != item["sha256"]:
            raise ValueError(f"Frozen {key} changed in {folder}")
    cfg = json.loads((registered.ev.REPO / frozen["config"]["path"]).read_bytes())
    gated = cfg["options"].get("outlet_gate_width", 0) > 0
    with (folder / "per_frame.csv").open(encoding="utf8", newline="") as fd:
        rows = [r for r in csv.DictReader(fd) if r["model"] == name and r["subset"] == "hidden" and r["band"] == "all"]
    peaks = {}
    for population in registered.POPULATIONS:
        values = [r for r in rows if r["dataset"] == population]
        if sorted(int(r["frame_id"]) for r in values) != [411, 412, 413, 414, 416, 417, 418, 419]:
            raise ValueError(f"Missing or duplicated frames in {folder}/{population}")
        peaks[population] = {field: max(float(r[field]) for r in values) for field in ("U_pct", "p_pct")}
    eligible = gated and all(x < 10 for population in ("native_lumen", "projected_test") for x in peaks[population].values())
    return dict(model=name, score_dir=str(folder.resolve()), checkpoint=frozen["checkpoint"], config=frozen["config"],
                per_frame_sha256=registered.ev.digest(folder / "per_frame.csv"), peaks=peaks,
                eligible=eligible, exact_outlet_gate_configured=gated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("scores", type=Path, nargs="+")
    args = parser.parse_args()
    candidates = [summarize(p) for p in args.scores]
    passed = [c for c in candidates if c["eligible"]]
    selected = min(passed, key=lambda x: x["peaks"]["native_wall"]["U_pct"]) if passed else None
    with args.out.open("x", encoding="utf8") as f:
        json.dump(dict(rule="All eight frames below 10% in native lumen and projection for velocity and pressure, exact outlet gate, then minimize maximum native-wall velocity error across hidden frames",
                       selected=selected, candidates=candidates), f, indent=2, allow_nan=False)
    print(selected["model"] if selected else "No eligible checkpoint")


if __name__ == "__main__":
    main()
