import itertools
from typing import List, Sequence

import torch
import torch.nn as nn

from .activation_function import GELU


@torch.jit.script
def response_function_gauss(x: torch.Tensor) -> torch.Tensor:
    y = 0.25 * x**3
    return torch.where(x > 1, 1 + 3 * (x * (x - 1) - y), y)


@torch.jit.script
def response_function_cubic(x: torch.Tensor) -> torch.Tensor:
    return 0.25 * x**2 * (3 - x)


class ResponseFunctionGauss(nn.Module):
    """Designed for inputs values in range from 0 to 2"""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return response_function_gauss(x)


class ResponseFunctionCubic(nn.Module):
    """Designed for inputs values in range from 0 to 2"""

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return response_function_cubic(x)


class SplineEncoding(nn.Module):
    def __init__(self, shifts: List[Sequence[float]], response_mode: str = "gauss"):
        """
        response_mode: 'lin', 'cubic', 'gauss'
        """
        super().__init__()
        self.shifts = []
        for values in shifts:
            self.shifts.append(torch.tensor(values))
        for i, values in enumerate(shifts):
            self.register_buffer(f"shift_{i}", torch.tensor(values))
        self.shifts = [getattr(self, f"shift_{i}") for i in range(len(shifts))]

        assert all(len(s.shape) == 1 for s in self.shifts), "All tensors must be 1D"
        self.input_dim = len(self.shifts)
        self.encoding_dim = sum(s.shape[0] for s in self.shifts)

        if response_mode == "gauss":
            self.response_function = ResponseFunctionGauss()
        elif response_mode == "cubic":
            self.response_function = ResponseFunctionCubic()
        elif response_mode == "lin":
            self.response_function = nn.Identity()
        else:
            raise ValueError(f"Invalid response_mode: {response_mode}")

    def forward(self, x: torch.Tensor):
        features = []
        for dim in range(self.input_dim):
            distances = torch.abs(self.shifts[dim][None, :] - x[:, dim : dim + 1])
            features.append(distances)
        y = torch.concatenate(features, dim=1)
        y = torch.clamp(2 - y, min=0)
        mask = y > 0
        y[mask] = self.response_function(y[mask])
        return y


class SplineNetwork(nn.Module):
    """
    Don't worry about having a whole step. More points - better.
    Good idea is to make grid 1 bigger than actual box on each side.
    Examples for box [0, 0], [5, 1]:
    example 1 - using Grid:
        grid_for_model = Grid([-1, -1], [6, 2], [8, 4])
        model = SplineModel(
            input_dim,
            output_dim,
            grid_for_model.linspace,
            [32, 64, 128, 64, 32],
            )

    example 2 - using torch.linspace:
        model = SplineModel(
            input_dim,
            output_dim,
            [torch.linspace(-1, 6, 8),
             torch.linspace(-1, 2, 4)
            ],
            [32, 64, 128, 64, 32],
            )

    example 3 - explicit (will work with non-regular values):
        model = SplineModel(
            input_dim,
            output_dim,
            [[-1, 0, 1, 2, 3, 4, 5, 6],
             [-1, 0, 1, 2]
            ],
            [32, 64, 128, 64, 32],
            )
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        shifts: List[Sequence[float]],
        hidden_layers: List[int],
        response_mode: str = "gauss",
    ) -> None:
        super().__init__()
        assert input_dim == len(shifts)
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.encoding = SplineEncoding(shifts, response_mode=response_mode)
        hidden_layers.insert(0, self.encoding.encoding_dim)

        network_layers = []
        for in_features, out_features in zip(hidden_layers[:-1], hidden_layers[1:]):
            network_layers.append(
                nn.Sequential(nn.Linear(in_features, out_features), GELU())
            )
        network_layers.append(nn.Linear(hidden_layers[-1], output_dim))
        self.network_layers = nn.ModuleList(network_layers)

    def forward(self, x: torch.Tensor):
        x = self.encoding(x)
        for layer in self.network_layers:
            x = layer(x)
        return x


class FieldEncoding(nn.Module):
    def __init__(self, low, high, output_dim, response_mode: str = "gauss"):
        """
        response_mode: 'lin', 'cubic', 'gauss'
        """
        super().__init__()
        assert len(low) == len(high)
        assert all(l <= h for l, h in zip(low, high))
        self.register_buffer('low', torch.tensor(low, dtype=torch.float32))
        self.register_buffer('high', torch.tensor(high, dtype=torch.float32))
        self.input_dim = len(low)
        self.output_dim = output_dim
        if response_mode == "gauss":
            self.response_function = ResponseFunctionGauss()
        elif response_mode == "cubic":
            self.response_function = ResponseFunctionCubic()
        elif response_mode == "lin":
            self.response_function = nn.Identity()
        else:
            raise ValueError(f"Invalid response_mode: {response_mode}")

        n_points = (self.high - self.low + 4).int().tolist()
        w = torch.empty(*n_points, self.output_dim, dtype=torch.float32)
        torch.nn.init.normal_(w, std=4**-self.input_dim)
        self.field = nn.Parameter(w)
        shifts = torch.tensor(list(itertools.product([-1, 0, 1, 2], repeat=self.input_dim)))
        self.register_buffer('shifts', shifts)

    def forward(self, x: torch.Tensor):
        ind = torch.floor(x - self.low).int()
        current = ind[None, ...] + self.shifts[:, None, :]
        near = self.low[None, None, :] + current

        dr = 2 - torch.abs(x - near)
        resp = self.response_function(dr)
        resp = torch.prod(resp, dim=-1)
        current += 1

        index_tuple = tuple(current.movedim(-1, 0))  # (Dim, n_shifts, bs)
        window = self.field[index_tuple]  # (n_shifts, bs, channels)
        return (resp[..., None] * window).sum(dim=0)
