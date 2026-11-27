"""Coordinate model with compulsory neural decoding of every field mode."""
import torch

from ..neural_mlp_jet import NeuralJet
from .decoder import NodeDecoder
from .cap_gate import OutletGate


class FullField(NeuralJet):
    def __init__(self, config, state):
        # The ancestor needs only the length for allocating a temporary parameter.
        scaffold = dict(state, coefficients=[])
        super().__init__(config, scaffold, state["active"], state["jet_mlp.positions"],
                         state["jet_mlp.output_scale"])
        del self.coefficients
        del self.background_weights
        self.main = NodeDecoder(config["main_nodes"], config["main_rank"], config["decoder_width"],
                                (2, len(config["frames"]), 4))
        self.slope = NodeDecoder(config["slope_nodes"], config["slope_rank"], config["decoder_width"],
                                 (2*(len(config["frames"])-1), 4))
        self._decoded = {}
        self.outlet_gate = OutletGate(config["outlet_gate"]) if config.get("outlet_gate") else None

    def train(self, mode=True):
        self._decoded = {}
        return super().train(mode)

    def _apply(self, fn, *args, **kwargs):
        self._decoded = {}
        return super()._apply(fn, *args, **kwargs)

    def encode(self, xyz, distance=None):
        features = super().encode(xyz, distance)
        if self.outlet_gate is not None:
            features["outlet_gate"] = self.outlet_gate(xyz)
        return features

    def decode(self, features, t):
        field = super().decode(features, t)
        if self.outlet_gate is None:
            return field
        return torch.cat((field[:, :3], field[:, 3:] * features["outlet_gate"][:, None]), dim=1)

    def weighted(self, head, ids, weights):
        if not self.training and not torch.is_grad_enabled():
            if head not in self._decoded:
                self._decoded[head] = head()
            return self._combine(self._decoded[head], ids, weights)
        unique, reverse = torch.unique(ids.long(), return_inverse=True)
        table = head(unique)
        return self._combine(table, reverse.reshape(ids.shape), weights)

    def anchor_modes(self, f):
        banks = self.weighted(self.main, f["idx"], f["w"])
        surface = torch.exp(-f["depth"] / .00045)[:, None, None]
        anchors = torch.lerp(banks[:, 0], banks[:, 1], surface)
        slopes = self.weighted(self.slope, f["bi"], f["bw"])
        return torch.cat((anchors, slopes), dim=1)


def load_model(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["kind"] != "full_field_mlp":
        raise ValueError("Expected the full-field neural model")
    model = FullField(saved["config"], saved["state"])
    model.load_state_dict(saved["state"])
    return model.to(device).eval()
