import copy
import unittest

import torch

from examples.navier_stokes_aorta.efficient_derivatives import forward_residual, physical_fields_and_derivatives
from examples.navier_stokes_aorta.problem_norm_nn import reverse_residual
from examples.navier_stokes_aorta.utils import Scaler
from multipinn.neural_network import FFNN


class ForwardLaplacianTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(431)
        self.model = FFNN(4, 4, [11, 9, 7], 12, sigma=1.5, is_trainable=True).double()
        self.ps, self.vs = Scaler(4, "cpu"), Scaler(4, "cpu")
        self.ps.std = torch.tensor([.012, .017, .052, .041], dtype=torch.float64)
        self.vs.std = torch.tensor([.11, .08, .49, .29], dtype=torch.float64)
        self.vs.mean = torch.tensor([-.08, .05, -.4, 1.2], dtype=torch.float64)
        self.points = torch.randn(13, 4, dtype=torch.float64, requires_grad=True)

    def test_fields_physical_jacobian_and_laplacian(self):
        physical_x = (self.points.detach() * self.ps.std).requires_grad_()
        expected = self.model(physical_x / self.ps.std) * self.vs.std + self.vs.mean
        jacobian = torch.stack([torch.autograd.grad(field.sum(), physical_x, create_graph=True)[0]
                                for field in expected.unbind(1)], 1)
        laplacian = torch.stack([sum(torch.autograd.grad(jacobian[:, c, i].sum(), physical_x, retain_graph=True)[0][:, i]
                                     for i in range(3)) for c in range(4)], 1)
        actual = physical_fields_and_derivatives(self.model, self.points, self.ps.std, self.vs.mean, self.vs.std)
        for a, b in zip(actual, (expected, jacobian, laplacian)):
            torch.testing.assert_close(a, b, rtol=1e-10, atol=2e-10)

    def test_scaled_residual_and_three_matched_adam_updates(self):
        models = (self.model, copy.deepcopy(self.model))
        optimizers = [torch.optim.Adam(m.parameters(), lr=3e-5) for m in models]
        options = dict(point_scaler=self.ps, val_scaler=self.vs, momentum_scale=.07, continuit_scale=.23)
        for step in range(3):
            results = []
            for model, optimizer, residual in zip(models, optimizers, (reverse_residual, forward_residual)):
                optimizer.zero_grad(set_to_none=True)
                p = (self.points.detach() + step / 17).requires_grad_()
                values = torch.stack(residual(model, p, **options))
                values.square().mean().backward()
                results.append((values.detach(), p.grad.clone(), [par.grad.clone() for par in model.parameters()]))
                optimizer.step()
            left, right = results
            for a, b in [(left[0], right[0]), (left[1], right[1]), *zip(left[2], right[2]),
                         *zip(models[0].parameters(), models[1].parameters())]:
                torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-10)


if __name__ == "__main__":
    unittest.main()
