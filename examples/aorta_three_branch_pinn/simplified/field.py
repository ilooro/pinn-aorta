"""One global neural correction and an observed-anchor spline readout."""
import torch

from ..neural10_model import LocalFlow
from ..neural_mlp_jet import NeuralJet
from ..neural_pinn.cap_gate import OutletGate
from ..neural_pinn.eval_geometry import FixedGeometryEvaluator


class FactorDecoder(torch.nn.Module):
    """One shared linear readout of bounded trainable knot features."""
    def __init__(self, positions, scale, rank):
        super().__init__()
        self.register_buffer("output_scale", scale.detach().clone())
        self.codes = torch.nn.Parameter(torch.empty(len(positions), rank))
        torch.nn.init.normal_(self.codes, std=.1)
        self.readout = torch.nn.Linear(rank, scale.numel())

    def forward(self):
        return self.readout(self.codes.tanh()).unflatten(-1,self.output_scale.shape)*self.output_scale


class GlobalFlow(NeuralJet):
    def __init__(self, cfg, state, active, positions, scale):
        super().__init__(cfg, state, active, positions, scale)
        if cfg.get("factor_decoder"):
            self.jet_mlp = FactorDecoder(positions, scale, cfg["latent_size"])
        elif cfg.get("coordinates_only"):
            self.jet_mlp.latent.weight.data.zero_()
            self.jet_mlp.latent.weight.requires_grad_(False)
        self.cap = OutletGate(cfg["cap"])

    def encode(self, xyz, distance=None):
        f = LocalFlow.encode(self, xyz, distance)
        if hasattr(self, "background_grid"):
            f["bi"], f["bw"] = self.background_grid(xyz)
        f["envelope"] = torch.ones_like(f["depth"])
        if self.config.get("regional_floor") is not None:
            z = xyz[:,2]
            window = ((z+.100)/.008).clamp(0,1)*((-.047-z)/.008).clamp(0,1)
            floor = self.config["regional_floor"]
            f["envelope"] = floor + (1-floor)*window.square()*(3-2*window)
        f["pressure_gate"] = self.cap(xyz)
        return f

    def decode(self, f, t):
        result = super().decode(f, t)
        return torch.cat((result[:, :3], result[:, 3:] * f["pressure_gate"][:, None]), 1)


def load_model(path, device="cpu"):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["kind"] != "global_anchor_pinn":
        raise ValueError("Expected a global anchor PINN")
    st = data["state"]
    positions = st.get("jet_mlp.positions")
    if positions is None:
        positions = torch.empty(len(st["active"]), 3)
    model = GlobalFlow(data["config"], st, st["active"], positions, st["jet_mlp.output_scale"])
    model.load_state_dict(st)
    return model.to(device).eval()


def load_evaluator(path, device="cpu"):
    return FixedGeometryEvaluator(load_model(path, device)).eval()
