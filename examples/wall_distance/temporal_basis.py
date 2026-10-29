"""Aorta fields with a STRICT finite Chebyshev basis in physical time.

The coefficient network sees spatial features only. All returned values remain
in the original standardized output coordinates used by the aorta loss.
"""
import torch
from torch import nn


class TemporalBasisNetwork(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_layers, encoding_dim,
                 time_mean, time_std, tmin, tmax, degree=3, sigma=1.,
                 is_trainable=False, xavier_init=False, xavier_init_mode="norm",
                 use_jit=False):
        super().__init__()
        from multipinn.neural_network.fourier_features import FourierFeatureNetwork
        if input_dim not in (4, 5) or output_dim != 4:
            raise ValueError("Expected x_s,y_s,z_s,t_s[,d/L] -> u_s,v_s,w_s,p_s")
        if isinstance(degree, bool) or int(degree) != degree or degree < 0:
            raise ValueError("degree must be a nonnegative integer")
        if tmax <= tmin or time_std <= 0:
            raise ValueError("Require tmax>tmin and time_std>0")
        self.input_dim, self.output_dim, self.degree = input_dim, output_dim, int(degree)
        for name, value in (("time_mean", time_mean), ("time_std", time_std),
                            ("tmin", tmin), ("tmax", tmax)):
            self.register_buffer(name, torch.tensor(float(value), dtype=torch.float32))
        # This branch NEVER receives t, t_s or tau. If input_dim=5 the last
        # coordinate is the static distance, supplied by DistanceFeatureWrapper.
        self.coefficient_network = FourierFeatureNetwork(
            input_dim=input_dim-1, output_dim=output_dim*(self.degree+1),
            hidden_layers=hidden_layers, encoding_dim=encoding_dim, sigma=sigma,
            is_trainable=is_trainable, xavier_init=xavier_init,
            xavier_init_mode=xavier_init_mode, use_jit=use_jit)

    def basis(self, scaled_time):
        physical_time = scaled_time*self.time_std+self.time_mean
        tau = 2*(physical_time-self.tmin)/(self.tmax-self.tmin)-1
        terms = [torch.ones_like(tau)]
        if self.degree:
            terms.append(tau)
        for k in range(2, self.degree+1):
            terms.append(2*tau*terms[-1]-terms[-2])
        # No clipping of tau: FD stencils at endpoints need smooth continuation.
        return torch.stack(terms, dim=-1)

    def coefficients(self, arg):
        spatial = arg[:, :3] if self.input_dim == 4 else torch.cat([arg[:, :3], arg[:, 4:5]], dim=-1)
        return self.coefficient_network(spatial).reshape(-1, self.output_dim, self.degree+1)

    def forward(self, arg):
        coefficients = self.coefficients(arg)
        return (coefficients*self.basis(arg[:, 3]).unsqueeze(1)).sum(dim=-1)
