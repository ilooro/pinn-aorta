"""Thin the trained jet readout at a nested time grid without any fitting."""
import argparse
from pathlib import Path

import torch

from ..neural10_data import REPO, sha, write_json


REFERENCE = "a6038b6a62d9d6dbbd67c131d1ea63b93fa599fe7c6ff0df9d5b24722406f3c0"
PROTOCOL = Path(__file__).resolve().parents[1] / "neural10_protocol.json"
READOUT = ("jet_mlp.output_scale", "jet_mlp.readout.weight", "jet_mlp.readout.bias")


def thin(source, out, subdivisions):
    if sha(source) != REFERENCE:
        raise ValueError("The checkpoint must match the registered three-branch reference")
    saved = torch.load(source, weights_only=True, map_location="cpu")
    cfg = saved["config"]
    frames = cfg["frames"]
    original = cfg["slabs"]
    if saved["kind"] != "full_field_mlp" or list(frames) != [410, 415, 420] or original != 12:
        raise ValueError("Expected the registered 12-subdivision three-frame PINN")
    if subdivisions < 2 or subdivisions >= original or original % subdivisions:
        raise ValueError("Choose a proper divisor of the original subdivision count, at least 2")

    stride = original // subdivisions
    slots, times = [], []
    for interval, (left, right) in enumerate(zip(frames, frames[1:])):
        for j in range(1, subdivisions):
            slots.append(interval * (original - 1) + j * stride - 1)
            times.append((left + (right-left)*j/subdivisions)/100)
    slots = torch.tensor(slots, dtype=torch.long)
    original_modes = (len(frames)-1)*(original-1)
    state = saved["state"]
    if tuple(state[READOUT[0]].shape) != (original_modes, 4):
        raise ValueError("Expected [temporal mode, physical component] order")
    # Each latent is decoded by the identical shared hidden layers. The final
    # linear rows and their physical units are selected as four-channel groups.
    state = dict(state)
    state[READOUT[0]] = state[READOUT[0]].index_select(0, slots)
    outputs = (4*slots[:, None] + torch.arange(4)[None, :]).flatten()
    for key in READOUT[1:]:
        state[key] = state[key].index_select(0, outputs)
    out.mkdir(parents=True, exist_ok=False)
    target = out / "model.pt"
    torch.save(dict(saved, config=dict(cfg, slabs=subdivisions), state=state), target)
    spec = dict(method="nested grid thinning of the frozen neural readout", training_steps=0,
                source=str(source.resolve()), source_sha256=REFERENCE, protocol_sha256=sha(PROTOCOL),
                source_subdivisions=original, subdivisions_per_anchor_interval=subdivisions,
                selected_old_slots=slots.tolist(), jet_knots_s=times, frames=frames,
                changed_state_keys=list(READOUT), readout_rows_before=4*original_modes,
                readout_rows_after=len(outputs), checkpoint_sha256=sha(target),
                script_sha256=sha(Path(__file__)))
    write_json(out / "config.json", spec)
    print(target, spec["checkpoint_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPO / "artifacts/neural_field_20261123/model.pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--subdivisions", type=int, required=True)
    args = parser.parse_args()
    thin(args.source, args.out, args.subdivisions)
