"""Repeat the original cold neural-correction fit with the positional input alone."""
import runpy
from unittest.mock import patch

import torch

from .. import neural_mlp_jet_train
from ..neural_mlp_jet import NeuralJet


class CoordinatesOnly(NeuralJet):
    def __init__(self, config, *args, **kwargs):
        config["coordinates_only"] = True
        super().__init__(config, *args, **kwargs)
        with torch.no_grad():
            self.jet_mlp.latent.weight.zero_()
        self.jet_mlp.latent.weight.requires_grad_(False)


if __name__ == "__main__":
    with patch.object(neural_mlp_jet_train, "NeuralJet", CoordinatesOnly):
        runpy.run_module("examples.aorta_three_branch_pinn.noisy_anchors.train", run_name="__main__")
