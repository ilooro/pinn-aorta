"""Isolate the effect of the final 18 updates on an archived paired neural fit."""
import argparse
from pathlib import Path

import torch

from ..neural10_data import read_json, sha, verify, write_json
from ..neural_mlp_jet import load_model
from .train import gated_checkpoint


def export(data, source, out):
    manifest = read_json(data / "manifest.json")
    obs_hash = sha(data / "manifest.json")
    parent = read_json(source.with_name("freeze.json"))
    verify(source, parent["model_sha256"])
    verify(data / "outlet_gate.json", manifest["sha256"]["outlet_gate.json"])
    if parent["noisy_manifest_sha256"] != obs_hash:
        raise ValueError("Mismatch between observation set and archived jet")
    net = load_model(source)
    out.mkdir(parents=True, exist_ok=False)
    torch.save(gated_checkpoint(net, read_json(data / "outlet_gate.json")), out / "model.pt")
    write_json(out / "config.json", dict(source_sha256=sha(source), manifest_sha256=obs_hash,
                                          joint_updates=0, model_sha256=sha(out / "model.pt")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "source", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    export(args.data, args.source, args.out)
