import unittest
from unittest.mock import patch

import numpy as np
import torch

from examples.navier_stokes_aorta import interval_training as interval


def time_model(frames):
    table_t = np.arange(409, 422) / 100
    speeds = np.array([-.21, -.25, -.32, -.42, -.61, -.69, -.79,
                       -.88, -.92, -.93, -.95, -.95, -.93])
    base = dict(frames=frames, pressure="prescribed", bridge=True,
                table=torch.from_numpy(np.column_stack((table_t, speeds))),
                vertices=torch.zeros((3, 3)), faces=torch.tensor([3, 0, 1, 2]),
                shear_xyz=torch.zeros((16, 4)), shear=torch.zeros((16, len(frames), 3)),
                xyz_origin=torch.zeros(3), xyz_scale=torch.ones(3), spatial={})
    with patch.object(interval, "Wall"), patch.object(interval, "SparseAnchors"):
        return interval.IntervalFlow(base)


class IntervalProtocolTests(unittest.TestCase):
    def test_all_physics_times_and_stencil_arms_pass_float32_filter(self):
        for name in interval.FRAME_IDS:
            rng = np.random.default_rng(42)
            times = interval.safe_times(rng, 50_000, name, stencil=True)
            for arm in (times, times + interval.DT, times - interval.DT):
                self.assertGreaterEqual(arm.min(), np.float32(4.1))
                self.assertLessEqual(arm.max(), np.float32(4.2))
                for forbidden in interval.EXCLUDE[name]:
                    self.assertGreater(np.min(np.abs(forbidden - arm)), 5e-7)

    def test_anchor_pressure_cardinality_and_vanishing_integral(self):
        for frames in interval.FRAME_IDS.values():
            model = time_model(frames)
            t = torch.tensor(model.anchors, dtype=torch.float32)
            _, _, weights, _, integral = model.time_weights(t)
            torch.testing.assert_close(weights, torch.eye(len(t)), rtol=0., atol=1e-6)
            torch.testing.assert_close(integral, torch.zeros_like(integral), rtol=0., atol=3e-6)

    def test_signed_pressure_integral_derivative_at_interior_time(self):
        model = time_model(interval.FRAME_IDS["three"])
        t = torch.tensor([4.125], dtype=torch.float64)
        h = .0001
        derivative = (model.time_weights(t+h)[4] - model.time_weights(t-h)[4]) / (2*h)
        instantaneous = model.time_weights(t)[2]
        mean = (model.anchor_integrals[1] - model.anchor_integrals[0]).float()/.05
        torch.testing.assert_close(derivative[0], instantaneous[0] - mean, rtol=2e-4, atol=3e-5)

    def test_wall_limit_and_protected_anchor_are_independent_of_correction_weights(self):
        model = time_model(interval.FRAME_IDS["three"])
        model.base["anchor_preserving"] = True
        with torch.no_grad():
            model.correction[-1].bias.fill_(2.)
        fields = torch.tensor([[[.2, .3, -.1, .4], [.1, .4, -.2, .6], [.3, .2, -.4, .8]]])
        prop = torch.cat((torch.zeros(1, 3), torch.tensor([[.0003]]), fields.reshape(1, -1),
                          torch.zeros(1, 27)), dim=1)
        mid = model.fields(prop, torch.tensor([4.15]))
        torch.testing.assert_close(mid, fields[:, 1], rtol=0., atol=3e-6)
        prop[:, 3] = 0.
        wall = model.fields(prop, torch.tensor([4.134]))
        torch.testing.assert_close(wall[:, :3], torch.zeros(1, 3), rtol=0., atol=1e-8)
