import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from examples.navier_stokes_aorta.efficient_pinn import (NU, SpatialPINN, TimeBasis,
                                                         Wall, physics)
from examples.navier_stokes_aorta.utils import known_frame_paths


class EfficientAortaTest(unittest.TestCase):
    def test_geometry_and_supervision_select_only_observed_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for t in (4.0, 4.10, 4.11, 4.12, 4.15, 4.20):
                (root/f"field_{t:g}.vtp").touch()
            paths = known_frame_paths(root/"field_*.vtp", [4.20, 4.10, 4.15], 1e-4)
            self.assertEqual([Path(p).name for p in paths],
                             ["field_4.1.vtp", "field_4.15.vtp", "field_4.2.vtp"])
            with self.assertRaises(ValueError):
                known_frame_paths(root/"field_*.vtp", [4.10, 4.10], 1e-4)

    def test_inlet_basis_reproduces_anchors_and_left_slope(self):
        speed = np.array([.20, .26, .32, .42, .61, .69, .79, .88, .92, .93, .95, .95, .93])
        basis = TimeBasis(speed)
        anchor = torch.tensor([4.10, 4.15, 4.20])
        u, p = basis(anchor)
        torch.testing.assert_close(u[:, :3], torch.eye(3), atol=3e-5, rtol=0)
        torch.testing.assert_close(u[:, 3:], torch.zeros(3, 3), atol=3e-5, rtol=0)
        torch.testing.assert_close(p, torch.eye(3), atol=3e-5, rtol=0)
        _, p_left = basis(torch.tensor([4.12]))
        _, p_right = basis(torch.tensor([4.12001]))
        assert not torch.allclose(p_left, p_right, atol=.05)


    def test_navier_stokes_stencil_on_quadratic_velocity(self):
        class Manufactured:
            def modes(self, x):
                a, b, c = x[..., :3].unbind(-1)
                u = torch.stack((a*a, 2*b, 3*c), -1)
                return u.unsqueeze(-2), (5*a + 7*b + c).unsqueeze(-1)

            def time(self, t):
                return t[:, None], torch.ones_like(t[:, None])

        x = torch.tensor([[.01, -.02, .03, .001, 1., 0., 0.]], dtype=torch.float64)
        t = torch.tensor([4.134], dtype=torch.float64)
        mom, div = physics(Manufactured(), x, t)
        a, b, c = x[0, :3]
        expected = torch.stack((a*a+2*t[0]**2*a**3+5-2*NU*t[0],
                                2*b+4*t[0]**2*b+7, 3*c+9*t[0]**2*c+1))
        torch.testing.assert_close(mom[0], expected)
        torch.testing.assert_close(div, t*(2*a+5))


    def test_velocity_vanishes_at_wall_vertex(self):
        wall = Wall(np.array([[0., 0., 0.]], np.float32), np.array([[1., 0., 0.]], np.float32))
        model = SpatialPINN(np.array([.20, .26, .32, .42, .61, .69, .79, .88, .92, .93, .95, .95, .93]), wall)
        u = model(torch.tensor([[0., 0., 0., 4.142]]))[0, :3]
        torch.testing.assert_close(u, torch.zeros_like(u))
