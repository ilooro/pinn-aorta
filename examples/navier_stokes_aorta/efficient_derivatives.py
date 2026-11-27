"""Exact forward propagation of coordinate derivatives through the aortic FFNN."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from multipinn.neural_network import FourierFeatureNetwork
from multipinn.neural_network.activation_function import GELU, Sine


def physical_fields_and_derivatives(model, scaled_points, point_std, value_mean, value_std):
    """Return SI field, Jacobian [N,field,coordinate], and spatial Laplacian [N,field].

    Directions 0:4 are first derivatives w.r.t. unscaled x,y,z,t. Direction 4
    carries the trace of the x,y,z Hessian. Linear layers propagate these five
    arrays in one matrix multiplication. All operations retain the parameter graph.
    """
    if not isinstance(model, FourierFeatureNetwork) or model.fourier_encoding.B.shape[0] != 4:
        raise TypeError("forward_laplacian expects the plain four-input FourierFeatureNetwork")
    phases = scaled_points @ model.fourier_encoding.B
    sine, cosine = phases.sin(), phases.cos()
    values = torch.cat((sine, cosine), dim=1)
    slopes = model.fourier_encoding.B / point_std[:, None]
    slopes = torch.cat((slopes, slopes), dim=1)
    phase_derivative = torch.cat((cosine, -sine), dim=1)
    jacobian = phase_derivative[None] * slopes[:, None, :]
    laplacian = -values * slopes[:3].square().sum(0)
    derivatives = torch.cat((jacobian, laplacian[None]), dim=0)

    for block in model.fnn.network_layers[:-1]:
        linear, activation = block
        z = linear(values)
        if isinstance(activation, Sine):
            values = z.sin()
            first, second = z.cos(), -values
        elif isinstance(activation, GELU):
            # Use the same literal as fused_gelu in activation_function.py.
            scaled = z / 1.41421
            cdf = 0.5 * (1 + torch.erf(scaled))
            density = torch.exp(-scaled.square()) / (1.41421 * math.sqrt(math.pi))
            values = z * cdf
            first = cdf + z * density
            second = 2 * density * (1 - scaled.square())
        else:
            raise TypeError(f"Unsupported activation for forward_laplacian: {type(activation).__name__}")
        transformed = F.linear(derivatives, linear.weight)
        laplacian = first * transformed[4] + second * transformed[:3].square().sum(0)
        derivatives = torch.cat((first[None] * transformed[:4], laplacian[None]), dim=0)

    output = model.fnn.network_layers[-1]
    if not isinstance(output, nn.Linear) or output.out_features != 4:
        raise TypeError("forward_laplacian expects four linear output fields")
    physical = output(values) * value_std + value_mean
    derivatives = F.linear(derivatives, output.weight) * value_std
    return physical, derivatives[:4].permute(1, 2, 0), derivatives[4]


def forward_residual(model, arg, *args, point_scaler, val_scaler, momentum_scale=1, continuit_scale=1,
                     viscosity=0.0035 / 1040, apply_scaling=True):
    fields, jac, lap = physical_fields_and_derivatives(model, arg, point_scaler.std,
                                                      val_scaler.mean, val_scaler.std)
    velocity_jac = jac[:, :3, :3]
    momentum = jac[:, :3, 3] + (velocity_jac * fields[:, None, :3]).sum(2) + jac[:, 3, :3] - viscosity * lap[:, :3]
    continuity = velocity_jac.diagonal(dim1=1, dim2=2).sum(1)
    if apply_scaling:
        momentum = momentum * momentum_scale
        continuity = continuity * continuit_scale
    return [*momentum.unbind(1), continuity]
