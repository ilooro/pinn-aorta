import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from examples.navier_stokes_aorta import wall_velocity_data as data
from examples.navier_stokes_aorta.utils import Scaler
from examples.navier_stokes_aorta.wall_velocity_training import LAYER_ALPHA, WallLayer, save_checkpoint, update


class WallVelocityTest(unittest.TestCase):
    def setUp(self):
        self.ps = Scaler(4, device="cpu")
        self.vs = Scaler(4, device="cpu")
        self.ps.mean = torch.tensor([1., 2., 3., 10.])
        self.ps.std = torch.tensor([0.5, 2., 3., 2.])
        self.vs.mean = torch.tensor([2., -5., 4., 3.])
        self.vs.std = torch.tensor([0.3, 0.7, 0.2, 10.])
        points = torch.arange(72).reshape(18, 4).float()
        points[:, 3] = torch.tensor([-1., 1., 0.]).repeat(6)
        self.source = {"points": points, "values": points * 0.5}
        self.native = {"points": torch.tensor([[3., 4., 5.], [8., 7., 9.]]),
                       "times": torch.tensor([8., 10., 12.]),
                       "U": torch.arange(18).reshape(3, 2, 3).float()}

    @patch.object(data, "FRAME_SIZE", 6)
    def test_supervised_coordinates_targets_and_batch_means(self):
        rng = torch.get_rng_state()
        u, p, rows = data.observations(self.source, self.native, self.ps, self.vs, "cpu")
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(rows.unique().numel(), 6)
        self.assertTrue(torch.equal(p.points, self.source["points"]))
        self.assertTrue(torch.equal(p.points.vals, self.source["values"][:, 3:4]))
        keep = torch.ones(len(u.points), dtype=torch.bool)
        keep[rows] = False
        self.assertTrue(torch.equal(u.points[keep], p.points[keep]))
        self.assertTrue(torch.equal(u.points.vals[keep], self.source["values"][keep, :3]))
        for i, slots in enumerate(rows):
            torch.testing.assert_close(self.ps.inverse_transform(u.points[slots])[:, :3], self.native["points"])
            torch.testing.assert_close(self.vs.inverse_transform(u.points.vals[slots]), self.native["U"][i])
            self.assertTrue(torch.equal(u.points[slots, 3], p.points[slots, 3]))

        model = torch.nn.Linear(4, 4)
        expected_u = (model(u.points)[:, :3] - u.points.vals).square().mean(0)
        expected_p = (model(self.source["points"])[:, 3] - self.source["values"][:, 3]).square().mean()
        means = []
        for condition in (u, p):
            condition.set_batching(3)
            batches = []
            for i in range(3):
                condition.select_batch(i)
                batches.append(torch.stack([r.square().mean() for r in condition.get_residual(model)]))
            means.extend(torch.stack(batches).mean(0).unbind())
        torch.testing.assert_close(torch.stack(means), torch.cat([expected_u, expected_p.reshape(1)]))

    @patch.object(data, "FRAME_SIZE", 6)
    def test_resume_rejects_changed_vertex_to_row_assignment(self):
        u, _, rows = data.observations(self.source, self.native, self.ps, self.vs, "cpu")
        resumed, _, _ = data.observations(self.source, self.native, self.ps, self.vs, "cpu", rows.clone())
        self.assertTrue(torch.equal(u.points, resumed.points))
        self.assertTrue(torch.equal(u.points.vals, resumed.points.vals))
        with self.assertRaisesRegex(ValueError, "replacement rows"):
            data.observations(self.source, self.native, self.ps, self.vs, "cpu", rows.flip(1))

    def test_layer_restore_and_stratified_refresh(self):
        pool = {"points": np.arange(60, dtype=np.float32).reshape(20, 3), "band": np.repeat(np.arange(5), 4)}
        indices = torch.arange(0, 20, 2)
        xyz = self.ps.transform(torch.from_numpy(pool["points"]))[indices]
        source = {"layer_indices": indices, "layer_points": torch.cat([xyz, torch.zeros(10, 1)], dim=1)}
        layer = WallLayer(pool, self.ps, SimpleNamespace(tmin=-1, tmax=1), source)
        self.assertTrue(torch.equal(layer.points, source["layer_points"]))
        layer.refresh()
        np.testing.assert_array_equal(np.bincount(pool["band"][layer.indices.numpy()]), [2] * 5)
        self.assertEqual(layer.indices.unique().numel(), 10)
        self.assertTrue((layer.points[:, 3].abs() <= 1).all())

    def test_layer_gradient_and_checkpoint(self):
        # Unequal last layer chunk must produce the same gradient as its full mean.
        model = torch.nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(0.1)
        points = torch.tensor([[1.], [2.], [3.]])
        indices = torch.arange(3)
        condition = SimpleNamespace(points=points, geometry=SimpleNamespace(_spatial_indices=indices),
                                    update_points=lambda _: None)
        pinn = SimpleNamespace(
            model=model, conditions=[condition] * 7, select_batch=lambda _: None,
            calculate_mean_losses=lambda: [model.weight.square().mean()] * 4,
            condition_mean_losses_on_points=lambda _, x: [model(x).square().mean()] * 4,
        )
        layer = SimpleNamespace(points=points, indices=indices)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9)
        weights = torch.tensor([0.1, 0.2, 0.3, 0.4])
        expected = model.weight.detach().clone()
        expected -= 0.1 * 2 * expected * (1 + LAYER_ALPHA * points.square().mean())
        update(pinn, layer, optimizer, weights, {"num_batches": 2, "layer_batch_size": 2, "refresh_period": 500}, 1)
        scheduler.step()
        torch.testing.assert_close(model.weight, expected)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "1.pth"
            save_checkpoint(path, pinn, layer, optimizer, scheduler, indices, 1)
            saved = torch.load(path, map_location="cpu", weights_only=True)
        self.assertEqual(len(saved["physics_state"]), 5)
        torch.testing.assert_close(saved["layer_points"], points)
        torch.testing.assert_close(saved["replacement_rows"], indices)
        torch.testing.assert_close(saved["model_state_dict"]["weight"], expected)
        self.assertEqual(saved["scheduler_state_dict"], scheduler.state_dict())


if __name__ == "__main__":
    unittest.main()
