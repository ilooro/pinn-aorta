import unittest
import torch
from torch import nn

from examples.navier_stokes_aorta.efficient_warm import wall_distance
from examples.navier_stokes_aorta.efficient_warm_physics import CorrectedFlow, NU, pde_terms, prepare_pde


def test_triangle_distance_inside_and_outside_projection():
    triangle = torch.tensor([[[[0., 0., 0.], [.01, 0., 0.], [0., .01, 0.]]]], dtype=torch.float64)
    xyz = torch.tensor([[.002, .002, .001], [-.001, 0., .001]], dtype=torch.float64, requires_grad=True)
    actual = wall_distance(xyz, triangle.expand(2, 1, 3, 3))
    torch.testing.assert_close(actual, xyz.new_tensor([.001, 2**.5 * .001]))
    derivative = torch.autograd.grad(actual.sum(), xyz)[0]
    torch.testing.assert_close(derivative[0], xyz.new_tensor([0., 0., 1.]))


class AnalyticFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("xmean", torch.zeros(4, dtype=torch.float64))

    def forward(self, x):
        return (torch.sin(x * 9) + x.square().sum(1, keepdim=True)) / 5

    def distance(self, xyz):
        return (0.0007 + 0.003 * xyz[:, 0]).square().sqrt()


def test_cached_full_navier_stokes_matches_autodiff():
    generator = torch.Generator().manual_seed(53)
    omega = torch.randn(3, 4, dtype=torch.float64, generator=generator) * 20
    model = CorrectedFlow(AnalyticFlow(), omega)
    with torch.no_grad():
        model.coeff.normal_(0, 0.005, generator=generator)
    x = torch.tensor([[.02, .01, -.0013, 4.114], [.013, -.001, -.01, 4.171]], dtype=torch.float64)
    cached_momentum, cached_div, _ = pde_terms(model, prepare_pde(model, x))
    x = x.requires_grad_()
    y = model(x)
    jac = torch.stack([torch.autograd.grad(y[:, j].sum(), x, create_graph=True)[0] for j in range(4)], 1)
    lap = torch.stack([sum(torch.autograd.grad(jac[:, j, i].sum(), x, retain_graph=True)[0][:, i]
                           for i in range(3)) for j in range(3)], 1)
    direct = jac[:, :3, 3] + (jac[:, :3, :3] * y[:, None, :3]).sum(2) - NU * lap + jac[:, 3, :3]
    torch.testing.assert_close(cached_momentum, direct)
    torch.testing.assert_close(cached_div, jac[:, :3, :3].diagonal(dim1=1, dim2=2).sum(1))
    for t in (4.1, 4.15, 4.2):
        anchor = x.detach().clone()
        anchor[:, 3] = t
        assert torch.equal(model(anchor), model.warm(anchor))


class EfficientWarmTests(unittest.TestCase):
    test_triangle_distance = staticmethod(test_triangle_distance_inside_and_outside_projection)
    test_cached_full_navier_stokes = staticmethod(test_cached_full_navier_stokes_matches_autodiff)


if __name__ == "__main__":
    unittest.main()
