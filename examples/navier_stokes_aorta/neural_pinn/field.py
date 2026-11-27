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
        if config.get("flux_sections_z"):
            sections=torch.tensor(config["flux_sections_z"],dtype=torch.float32)
            self.register_buffer("flux_z",sections)
            self.flux_amplitude=torch.nn.Parameter(torch.zeros(len(sections)-2,2*(config["slabs"]-1)))

    def flux_spatial_weights(self, z):
        """C1 interpolation along z, tapering to zero at the extreme section planes."""
        j=(torch.searchsorted(self.flux_z,z.contiguous())-1).clamp(0,len(self.flux_z)-2)
        s=((z-self.flux_z[j])/(self.flux_z[j+1]-self.flux_z[j])).clamp(0,1)
        s=s.square()*(3-2*s)
        basis=torch.nn.functional.one_hot(j,len(self.flux_z))*(1-s[:,None])
        basis+=torch.nn.functional.one_hot(j+1,len(self.flux_z))*s[:,None]
        return basis[:,1:-1]

    def flux_temporal_weights(self,t):
        n=self.config["slabs"]
        left,_,s=self.temporal.segment(t.reshape(-1).double())
        phase=(s*n).clamp(0,n)
        k=phase.floor().long().clamp(0,n-1)
        r=(phase-k).to(self.flux_amplitude.dtype)
        offset=left.argmax(1)*(n-1)
        w=r.new_zeros(len(r),2*(n-1))
        for knot,weight in ((k,1-r),(k+1,r)):
            w.scatter_add_(1,(offset+(knot-1).clamp(0,n-2))[:,None],(weight*((knot>0)&(knot<n)))[:,None])
        return w

    def flux_temporal_amplitudes(self,t):
        bound=self.config["flux_gain_bound"]
        return self.flux_temporal_weights(t) @ (bound*(self.flux_amplitude/bound).tanh()).T

    def velocity_gain(self,z,t):
        if not hasattr(self,"flux_amplitude"):
            return torch.ones_like(z)
        return 1+(self.flux_spatial_weights(z)*self.flux_temporal_amplitudes(t)).sum(1)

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
        if hasattr(self,"flux_amplitude"):
            features["flux_z"] = xyz[:,2]
        return features

    def decode(self, features, t):
        field = super().decode(features, t)
        if hasattr(self,"flux_amplitude"):
            u=field[:,:3]*self.velocity_gain(features["flux_z"],t)[:,None]
            field=torch.cat((u,field[:,3:]),1)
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
