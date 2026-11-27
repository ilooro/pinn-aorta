"""Rebuild the complete jet predictor immediately before its physics-only phase."""
import argparse
from pathlib import Path

import torch

from .neural_mlp_jet import load_model
from .neural_mlp_verify import file_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Complete final checkpoint")
    parser.add_argument("--pre-physics-state", type=Path, required=True, help="Original decoder state before PDE updates")
    parser.add_argument("--out", type=Path, required=True, help="A new standalone checkpoint for neural10_eval")
    args = parser.parse_args()
    torch.set_num_threads(2)
    full = load_model(args.checkpoint, device="cpu")
    before = torch.load(args.pre_physics_state, map_location="cpu", weights_only=True)
    final_decoder = full.jet_mlp.state_dict()
    changed = [k for k in final_decoder if k in before and not torch.equal(final_decoder[k], before[k])]
    full.jet_mlp.load_state_dict(before, strict=True)
    if not changed:
        raise ValueError("Final and pre-physics decoder states are identical")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    payload["state"] = full.state_dict()
    payload["before_physics_provenance"] = {
        "final_checkpoint_sha256": file_digest(args.checkpoint),
        "pre_physics_state_sha256": file_digest(args.pre_physics_state),
        "replaced_submodule": "jet_mlp",
        "changed_entries": changed,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("xb") as stream:
        torch.save(payload, stream)
    restored = load_model(args.out, device="cpu")
    for name, tensor in restored.jet_mlp.state_dict().items():
        if not torch.equal(tensor, before[name]):
            raise AssertionError(f"Pre-physics state differs after reloading {name}")
    print(f"Restored {len(before)} decoder entries; {len(changed)} differ after physics training")
    print(f"Standalone checkpoint: {args.out} sha256={file_digest(args.out)}")


if __name__ == "__main__":
    main()
