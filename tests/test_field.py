"""CPU-only checks using a generated toy geometry. No external files required."""
import json
import unittest
from pathlib import Path

import torch

from shape_flow import field
from shape_flow.verify import derivatives


class FieldTest(unittest.TestCase):
    def test_coordinate_derivatives_and_weight_gradient(self):
        torch.manual_seed(13)
        torch.set_num_threads(2)
        cfg = json.loads(Path(field.__file__).with_name("recipe.json").read_text())
        net = field.Field(**cfg["architecture"]).double()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 88885)
        dtype = torch.float64
        payload = dict(
            origin=torch.zeros(3, dtype=dtype),
            spacing=.001,
            coeff=.0002 * torch.rand(10, 10, 10, dtype=dtype),
            wave=torch.tensor([[4.08, -.1], [4.10, -.2], [4.15, -.5], [4.20, -.7]], dtype=dtype),
            inertance=dict(centers=torch.zeros(2, 3, dtype=dtype),
                           widths=torch.tensor([.01, .02], dtype=dtype),
                           **{"8": torch.randn(6, dtype=dtype) * .001}),
        )
        geo = field.Saved(payload, "cpu")
        x = (.002 + .004 * torch.rand(6, 3, dtype=dtype))
        t = torch.linspace(4.1101, 4.1901, len(x), dtype=dtype)
        derivatives(net, geo, x, t)
        y, jac, lap = net(field.xt_at(x, t), geo, derivatives=True)
        loss = y.square().mean() + jac.square().mean() + lap.square().mean()
        loss.backward()
        for name, param in net.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)


if __name__ == "__main__":
    unittest.main()
