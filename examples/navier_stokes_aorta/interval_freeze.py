"""Freeze one eligible checkpoint from development rankings before field evaluation."""
import argparse
import csv
import json
import shutil
from pathlib import Path

from .efficient_evaluate import C_RUN, REPO, digest


def freeze(rankings, output):
    root = Path(__file__).resolve().parent
    inputs = {}
    candidates = []
    for ranking in rankings:
        inputs[ranking.resolve().relative_to(REPO).as_posix()] = digest(ranking)
        with ranking.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if row["name"] == "C":
                    continue
                checkpoint = (REPO / row["checkpoint"]).resolve(strict=True)
                run_dir = checkpoint.parent
                config = run_dir / "config.json"
                cfg = json.loads(config.read_text(encoding="utf-8"))
                if cfg["frames"] != "three" or cfg["pressure"] == "direct":
                    continue
                if "anchor_preserving" not in cfg or not checkpoint.parent.name.startswith("v2_"):
                    raise ValueError("Only independently initialized three-frame runs are eligible")
                if digest(checkpoint) != row["sha256"]:
                    raise ValueError(f"Development checkpoint no longer matches {ranking}: {checkpoint}")
                steps = int(row["name"].rsplit("_", 1)[1])
                fit = json.loads((run_dir / f"fit_{steps:06d}.json").read_text(encoding="utf-8"))
                if fit["steps"] != steps or fit["model_sha256"] != row["sha256"]:
                    raise ValueError(f"Run metadata disagrees with selected step {steps}")
                candidates.append((float(row["gate_excess_pp"]), float(row["score"]),
                                   steps, checkpoint, config, row))
    if not candidates:
        raise ValueError("No eligible three-frame checkpoint")
    _, _, steps, source, config, row = min(candidates, key=lambda v:v[:3])
    output.mkdir(parents=True, exist_ok=False)
    selected = output / source.name
    shutil.copy2(source, selected)
    shutil.copy2(config, output/"config.json")
    protocol = root / "interval_protocol.json"
    sources = [root / name for name in ("interval_training.py", "interval_select.py", "interval_freeze.py",
                                        "interval_dense_spatial.py", "dense_native_prepare.py",
                                        "interval_stencil_prepare.py", "anchor_evaluate.py", "three_frame_prepare.py")]
    cfg = json.loads(config.read_text(encoding="utf-8"))
    dense_files = {}
    if cfg.get("dense_directory"):
        dense_dir = Path(cfg["dense_directory"])
        dense_files = {p.name:digest(p) for p in [dense_dir/"manifest.json",
                       *(dense_dir / f"native_{f}.npz" for f in cfg["frame_ids"])]}
    baseline = REPO.parent/"results/grey"/C_RUN/"checkpoints/30000.pth"
    metadata = dict(name=row["name"], checkpoint=selected.resolve().relative_to(REPO).as_posix(),
                    sha256=digest(selected), loader="examples.navier_stokes_aorta.interval_training:load_model",
                    reference_sha256=digest(baseline),
                    source_checkpoint=source.relative_to(REPO).as_posix(), steps=steps, selected_row=row,
                    config_sha256=digest(config), protocol_sha256=digest(protocol), rankings=inputs,
                    protocol=json.loads(protocol.read_text(encoding="utf-8")),
                    amendment_sha256=digest(root/"interval_protocol_amendment.md"),
                    dense_inputs_sha256=dense_files, code_sha256={p.name:digest(p) for p in sources})
    (output/"selection.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rankings", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    freeze(args.rankings, args.output)
