"""Export completed trial and continuation budgets from immutable stage records."""
import argparse
import csv
import json
from pathlib import Path


def export(runs, output):
    rows = []
    for run in sorted(runs.iterdir()):
        if not (run/"config.json").exists():
            continue
        cfg = json.loads((run/"config.json").read_text(encoding="utf-8"))
        stages = sorted(run.glob("fit_*.json")) or [run/"fit.json"]
        elapsed = 0.
        for stage in stages:
            result = json.loads(stage.read_text(encoding="utf-8"))
            elapsed += result["end_to_end_s_this_invocation"]
            if run.name.startswith("v2_"):
                role = "three-frame trial" if cfg["frames"] == "three" else "4.15 s proxy"
            elif run.name.startswith("clean_"):
                role = "pilot before exact mesh stencil check"
            else:
                role = "excluded historical C initialization"
            rows.append(dict(run=run.name, role=role, frames=cfg["frames"], seed=cfg["seed"],
                             dense=bool(cfg.get("dense_directory")), pressure=cfg["pressure"],
                             bridge=cfg.get("bridge"), anchor_preserving=cfg.get("anchor_preserving"),
                             smooth_force=cfg.get("smooth_force"), layer_sites_per_step=cfg["pde_layer"],
                             steps=result["steps"], optimizer_and_journal_s=result["training_s"],
                             cumulative_wall_clock_s=elapsed,
                             initial_sha256=result["initial_sha256"], model_sha256=result["model_sha256"]))
    with output.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    export(args.runs, args.output)
