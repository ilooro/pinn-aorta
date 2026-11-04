import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from examples.navier_stokes_aorta.inlet_profile import ContinuousInletProfile, continuous_inlet_target
from examples.navier_stokes_aorta.continuous_inlet_trainer import ContinuousInletTrainer
from examples.navier_stokes_aorta.problem_norm_nn import AreaRandomTime
from examples.navier_stokes_aorta.utils import Scaler
from multipinn.trainer import Trainer


TABLE = """
area { area (4 0); }
us { us (2 0); }
profile { t_u ((0 0) (1 1) (2 0)); }
contour { phi_R ((-3.141592653589793 1) (0 2) (3.141592653589793 1)); }
"""


class ContinuousInletTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix=".inlet-test-", dir=Path(__file__).resolve().parent)
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "transportProperties"
        self.path.write_text(TABLE, encoding="utf-8")
        self.profile = ContinuousInletProfile(self.path, dtype=torch.float64)

    def test_velocity_and_time_derivative_have_physical_units(self):
        # At x=1,y=0 the radius is 2, so h=3/4; K=2 and U_table(.5)=.5.
        points = torch.tensor([[1., 0., 0., .5]], dtype=torch.float64, requires_grad=True)
        values = self.profile(points)
        self.assertTrue(torch.allclose(values, torch.tensor([[0., 0., .75]], dtype=torch.float64)))
        derivative = torch.autograd.grad(values[:, 2].sum(), points)[0][:, 3]
        self.assertTrue(torch.allclose(derivative, torch.tensor([1.5], dtype=torch.float64)))
        self.assertAlmostEqual(float(self.profile.coefficient(.5)), 1.)

    def test_targets_unscale_inputs_then_scale_three_velocity_components(self):
        point = Scaler(4, device="cpu")
        point.mean = torch.tensor([.1, -.2, .3, 1.], dtype=torch.float64)
        point.std = torch.tensor([2., 3., 4., .5], dtype=torch.float64)
        value = Scaler(4, device="cpu")
        value.mean = torch.tensor([.05, -.03, -.2, 1.], dtype=torch.float64)
        value.std = torch.tensor([.4, .5, 2., 3.], dtype=torch.float64)
        physical = torch.tensor([[1., 0., 0., .5]], dtype=torch.float64)
        scaled = point.transform(physical).requires_grad_()
        self.assertFalse(hasattr(scaled, "vals"))
        target = continuous_inlet_target(self.profile, scaled, point, value)
        expected = value.transform(torch.tensor([[0., 0., .75]], dtype=torch.float64))
        self.assertTrue(torch.allclose(target, expected))
        self.assertFalse(target.requires_grad)

    def test_random_time_sampling_is_continuous_and_refreshes(self):
        geometry = AreaRandomTime(torch.zeros((128, 3), device="cpu"), -1., 1.)
        first = geometry.random_points(64)
        second = geometry.random_points(64)
        self.assertEqual(first.shape, (64, 4))
        self.assertTrue(bool(((first[:, 3] >= -1) & (first[:, 3] <= 1)).all()))
        self.assertFalse(torch.equal(first[:, 3], second[:, 3]))
        self.assertGreater(first[:, 3].unique().numel(), 60)
        self.assertIsNone(first.vals)

    def test_inlet_refresh_happens_before_training_without_duplicate_global_refresh(self):
        trainer = object.__new__(ContinuousInletTrainer)
        update = Mock()
        trainer.pinn = SimpleNamespace(conditions=[SimpleNamespace(update_points=update)], model=object())
        trainer.inlet_resample_period, trainer.inlet_refresh_count = 1, 0
        trainer.update_grid_every = 3
        with patch.object(Trainer, "_train_epoch") as inherited:
            for epoch in [0, 1, 2, 3]:
                trainer.current_epoch = epoch
                trainer._train_epoch()
            self.assertEqual(inherited.call_count, 4)
        self.assertEqual(update.call_count, 2)
        self.assertEqual(trainer.inlet_refresh_count, 2)

    def test_interval_checks_and_origin_gradient(self):
        self.profile.validate_time_range(.1, 1.9)
        for lower, upper in [(-.1, 1), (0, 2), (1, .5)]:
            with self.assertRaises(ValueError):
                self.profile.validate_time_range(lower, upper)
        for t in [-.1, 2., float("nan")]:
            with self.assertRaises(ValueError):
                self.profile(torch.tensor([[0., 0., 0., t]], dtype=torch.float64))
        origin = torch.tensor([[0., 0., 0., .5]], dtype=torch.float64, requires_grad=True)
        derivative = torch.autograd.grad(self.profile(origin).sum(), origin)[0]
        self.assertTrue(bool(torch.isfinite(derivative).all()))


if __name__ == "__main__":
    unittest.main()
