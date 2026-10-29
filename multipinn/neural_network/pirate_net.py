import torch
import torch.nn as nn

from .activation_function import GELU
from .fourier_features import FourierEncoding


@torch.jit.script
def interpolation(u: torch.Tensor, v: torch.Tensor, t: torch.Tensor):
    return t * u + (1 - t) * v


class PIModifiedBottleneck(nn.Module):
    """
    Modified bottleneck with parametric interpolation (PI).

    Arguments:
        hidden_size: the size of the hidden layers.
        output_dim: the size of the output vector.
        nonlinearity: the parameter for mixing identity with new features.
    """

    def __init__(self, hidden_size: int, output_dim: int, nonlinearity: float) -> None:
        super().__init__()

        self.layer_1 = nn.Linear(hidden_size, hidden_size)
        self.layer_2 = nn.Linear(hidden_size, hidden_size)
        self.layer_3 = nn.Linear(hidden_size, output_dim)

        self.act = GELU()

        # Alpha controls the degree of interpolation between original and new features
        self.alpha = nn.Parameter(torch.tensor([nonlinearity], dtype=torch.float32))

    def forward(self, x: torch.Tensor, u: torch.Tensor, v: torch.Tensor):
        identity = x

        x = self.layer_1(x)
        x = self.act(x)

        # Interpolation between two data streams u and v
        x = interpolation(u, v, x)

        x = self.layer_2(x)
        x = self.act(x)

        x = interpolation(u, v, x)

        x = self.layer_3(x)
        x = self.act(x)

        # Mixing the original and new features with the alpha parameter
        x = interpolation(x, identity, self.alpha)

        return x


class PirateNet(nn.Module):
    """
    Main PirateNet model using modified PIModifiedBottleneck blocks.

    Implementation of PirateNets: Physics-informed Deep Learning with Residual Adaptive Networks
    Sifan Wang, Bowen Li, Yuhan Chen, Paris Perdikaris

    https://arxiv.org/abs/2402.00326

    Arguments:
        input_dim: number of input features.
        output_dim: number of output features.
        emb_size: embedding size (default is 256).
        hidden_size: size of the hidden layers.
        num_blocks: number of modified bottleneck layers.
        nonlinearity: coefficient for interpolation nonlinearity.
        sigma: coefficient for Fourier encoding.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_size: int = 256,
        num_blocks: int = 3,
        nonlinearity: float = 0.0,
        sigma: float = 1.0,
        trainable_encoder: bool = False,
    ) -> None:
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden_size = hidden_size
        self.num_blocks = num_blocks

        self.encoding = FourierEncoding(
            input_dim, hidden_size, sigma, trainable_encoder
        )
        self.u = nn.Linear(hidden_size, hidden_size)
        self.v = nn.Linear(hidden_size, hidden_size)

        self.blocks = nn.ModuleList(
            [
                PIModifiedBottleneck(hidden_size, hidden_size, nonlinearity)
                for _ in range(num_blocks)
            ]
        )

        self.out = nn.Linear(hidden_size, output_dim)

        self.act = GELU()

    def forward(self, x: torch.Tensor):
        x = self.encoding(x)

        u = self.act(self.u(x))
        v = self.act(self.v(x))

        for b in self.blocks:
            x = b(x, u, v)

        x = self.out(x)

        return x
