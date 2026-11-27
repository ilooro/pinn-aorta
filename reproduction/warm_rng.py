"""Recreate the recorded CPU RNG position for the strict four-knot clean run."""
import argparse
from pathlib import Path

import numpy as np
import torch

from examples.navier_stokes_aorta.neural10_data import sha
from examples.navier_stokes_aorta.neural_pinn.field import FullField


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jet", type=Path, help="Locally trained clean four-knot jet")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    src = torch.load(args.jet, map_location="cpu", weights_only=True)
    state = dict(src["state"])
    config = dict(src["config"], slabs=12, main_rank=20, slope_rank=10, decoder_width=64,
                  main_nodes=len(state["coefficients"]), slope_nodes=len(state["background_weights"]))
    if config["frames"] != [410, 415, 420]:
        raise ValueError("Expected the original clean three-snapshot geometry")
    # The dense and sparse controls started with different jet readout sizes.
    # Replicate initialization of the dense constructor, then retain only CPU RNG state.
    state["jet_mlp.output_scale"] = torch.ones(22, 4, dtype=state["jet_mlp.output_scale"].dtype)
    torch.set_num_threads(2)
    torch.manual_seed(20261123)
    FullField(config, state)
    with args.out.open("xb") as stream:
        np.save(stream, torch.get_rng_state().numpy(), allow_pickle=False)
    expected = "f1fc8912b1263e54428903a7dda7df0cdcb77345fc76c28a8e157cea4fd350c6"
    if sha(args.out) != expected:
        raise ValueError("RNG state differs from the published clean control. Check Torch version and decoder dimensions.")
    print(f"Verified original 22-knot constructor RNG state {expected}")


if __name__ == "__main__":
    main()
