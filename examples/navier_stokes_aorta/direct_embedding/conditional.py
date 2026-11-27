"""One interpolated code and one time- and wall-conditioned neural readout."""
import torch
from torch import nn

from .field import DirectField


def clock_features(temporal, t, near_wall, subdivisions):
    """Prescribed inlet features, endpoint curvature and linear time hats."""
    t = t.reshape(-1).double()
    wu, wp = temporal(t)
    left, _, s = temporal.segment(t)
    curve = temporal.curvature(t)
    hermite = torch.stack((curve, curve*(2*s[:, None]-1)), dim=2).flatten(1)
    slots = torch.arange(1, subdivisions, device=t.device)
    hat = (1-(subdivisions*s[:, None]-slots).abs()).clamp_min(0)
    hat = (hat[:, None, :]*left[:, :-1, None]).flatten(1)
    wall = near_wall.reshape(-1, 1)
    return torch.cat((wu, wp, wu*wall, wp*wall, hermite, hat), dim=1)


class ConditionalDecoder(nn.Module):
    """A shared SiLU MLP produces a dense four-output readout of the code."""
    def __init__(self, inputs, rank, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, hidden), nn.SiLU(),
                                 nn.Linear(hidden, (rank+1)*4))

    def forward(self, code, clock):
        matrix = self.net(clock).reshape(len(code), code.shape[1]+1, 4)
        return torch.bmm(code.unsqueeze(1), matrix[:, :-1]).squeeze(1) + matrix[:, -1]

    @torch.no_grad()
    def set_linear_start(self, mapping):
        """Use SiLU(s)-SiLU(-s)=s to initialize an arbitrary linear readout."""
        first, _, last = self.net
        n = first.in_features
        if first.out_features < 2*n:
            raise ValueError("Not enough hidden units for exact initial map")
        first.weight.zero_()
        first.bias.zero_()
        first.weight[:n].copy_(torch.eye(n))
        first.weight[n:2*n].copy_(-torch.eye(n))
        last.weight.zero_()
        last.bias.zero_()
        flattened = mapping.reshape(-1, n)
        last.weight[:, :n].copy_(flattened)
        last.weight[:, n:2*n].copy_(-flattened)


class ConditionalField(DirectField):
    def __init__(self, config, lookup, wall_vertices, wall_faces, inlet_table, outlet):
        super().__init__(config, lookup, wall_vertices, wall_faces, inlet_table, outlet)
        n = 16 + 2*(config["subdivisions"]-1)
        self.decoder = ConditionalDecoder(n, config["rank"], config["width"])

    def decode_latent(self, latent, depth, t):
        wall = torch.exp(-depth.reshape(-1)/self.config["wall_width_m"])
        clock = clock_features(self.temporal, t, wall, self.config["subdivisions"])
        return self.decoder(latent, clock.to(latent))*self.output_scale
