"""Freeze a diagnostic branch ablation of a noisy-trained neural network."""
import argparse
from pathlib import Path

import torch

from ..neural10_data import read_json, sha, verify, write_json


def freeze(source, out, slope_gain, jet_gain):
    source_freeze = read_json(source.parent / "freeze.json")
    if source_freeze.get("stage") != "joint_pinn":
        raise ValueError("Expected a frozen joint noisy PINN")
    verify(source, source_freeze["model_sha256"])
    model = torch.load(source, weights_only=True, map_location="cpu")
    if model["config"].get("noisy_manifest_sha256") != source_freeze["noisy_manifest_sha256"]:
        raise ValueError("Noisy data provenance mismatch")
    state = model["state"]
    for name in ("slope.center", "slope.scale"):
        state[name].mul_(slope_gain)
    state["jet_mlp.output_scale"].mul_(jet_gain)
    out.mkdir(parents=True, exist_ok=False)
    config = dict(diagnostic=True, source=str(source.resolve()), source_sha256=sha(source),
                  slope_gain=slope_gain, jet_gain=jet_gain, code_sha256=sha(Path(__file__)))
    write_json(out / "config.json", config)
    torch.save(model, out / "model.pt")
    write_json(out / "freeze.json", dict(stage="diagnostic_ablation", source_sha256=sha(source),
        noisy_manifest_sha256=source_freeze["noisy_manifest_sha256"], config_sha256=sha(out/"config.json"),
        model_sha256=sha(out/"model.pt")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jet-gain", type=float, default=1.)
    parser.add_argument("--slope-gain", type=float, default=1.)
    args = parser.parse_args()
    freeze(args.source, args.out, args.slope_gain, args.jet_gain)
