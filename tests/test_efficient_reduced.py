import unittest

import numpy as np

from examples.navier_stokes_aorta.efficient_lift import shapes
from examples.navier_stokes_aorta.efficient_reduced import ANCHORS, Spatial, pressure_weights


class ReducedRegressionTests(unittest.TestCase):
    def test_pressure_uses_left_inlet_acceleration_at_float32_frame_times(self):
        t = np.arange(409, 422) / 100
        q = np.array([.20, .26, .32, .42, .61, .69, .79, .88, .92, .93, .95, .95, .93])
        table = np.column_stack((t, q))
        decoded = pressure_weights(ANCHORS.astype(np.float32).astype(float), table)
        reference = pressure_weights(ANCHORS, table)
        np.testing.assert_allclose(decoded @ np.linalg.inv(reference), np.eye(3), atol=1e-11)
        np.testing.assert_allclose(decoded[:, 2], np.diff(q)[[0, 5, 10]]/.01)


    def test_lift_vanishes_at_anchors_and_time_derivative_matches_difference(self):
        t = np.arange(409, 422) / 100
        table = np.column_stack((t, (t-4)**2))
        for half in range(2):
            anchors = ANCHORS[half:half+2]
            np.testing.assert_allclose(shapes(anchors, half, table)[0], 0., atol=1e-11)
            x = np.array([anchors[0]+.015])
            h = 1e-6
            numeric = (shapes(x+h, half, table)[0]-shapes(x-h, half, table)[0]) / (2*h)
            np.testing.assert_allclose(shapes(x, half, table)[1], numeric, rtol=1e-7, atol=1e-7)


    def test_local_partition_recovers_constant_and_exact_centre_values(self):
        rng = np.random.default_rng(42)
        points = rng.random((80, 3), dtype=np.float32)
        values = np.column_stack((np.ones(len(points))*2, points[:, 0]+2*points[:, 2]))
        model = Spatial.fit(points, values)
        np.testing.assert_allclose(model.eval(points), values, rtol=1e-6)
        np.testing.assert_allclose(model.eval(rng.random((10, 3)))[:, 0], 2., atol=1e-8)
