import copy
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from omegaconf import OmegaConf

from multipinn.callbacks import KnownHiddenErrorCurve, PDEResidualByTimeCurve, GradientAlignmentCurve
from multipinn.callbacks.callbacks_organizer import CallbacksOrganizer
from multipinn.condition import Condition
from multipinn.regularization import ConstantLosses


class Polynomial(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))

    def forward(self, x):
        return self.theta * (x[:, 0]**2 + x[:, 3]**2)


def polynomial_residual(model, points):
    values = model(points)
    derivatives = torch.autograd.grad(values.sum(), points, create_graph=True)[0]
    second = torch.autograd.grad(derivatives[:, 0].sum(), points, create_graph=True)[0][:, 0]
    return [derivatives[:, 0], derivatives[:, 3], second, values]


class VectorModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = torch.nn.Parameter(torch.tensor([1., 2.], dtype=torch.float64))
        self.frozen = torch.nn.Parameter(torch.ones(()), requires_grad=False)
        self.unused = torch.nn.Parameter(torch.ones(()))
        self.register_buffer("counter", torch.zeros(()))


def make_condition(function, points, values=None, count=1):
    condition = Condition(function, geometry=None)
    condition.points = points.clone().detach().requires_grad_(True)
    condition.points.vals = values
    condition.output_len = count
    condition.batch_points = condition.points[:1]
    return condition


def trainer(model, conditions=(), weights=(), epoch=0):
    parameters = list(model.parameters())
    return SimpleNamespace(current_epoch=epoch, pinn=SimpleNamespace(model=model, conditions=conditions),
                           calc_loss=ConstantLosses(weights), optimizer=torch.optim.Adam(parameters) if parameters else None)


class TrainingDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix=".diagnostic-test-", dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)

    def pde(self):
        points = torch.tensor([[0., 0, 0, 0], [1., 0, 0, 0], [2., 0, 0, 0]], dtype=torch.float64)
        condition = make_condition(polynomial_residual, points, count=4)
        independent = torch.tensor([[3., 0, 0], [4., 0, 0], [5., 0, 0]], dtype=torch.float64)
        callback = PDEResidualByTimeCurve(self.temp.name, 2, condition, independent, [4.1, 4.2],
                                          model_times=[-1., 1.], n_points=3, batch_size=2)
        return condition, callback

    def alignment(self, stochastic=False):
        model = VectorModel()
        points = torch.ones((4, 4), dtype=torch.float64)

        def positive(m, p):
            if stochastic:
                m.counter.add_(1)
                noise = torch.rand((), dtype=p.dtype) + np.random.rand() + random.random()
            else:
                noise = 0
            return [m.theta[0] * p[:, 0] + noise]

        conditions = [make_condition(positive, points),
                      make_condition(lambda m, p: [m.theta[0] * p[:, 0] - 2], points),
                      make_condition(lambda m, p: [m.theta[1] * p[:, 0]], points)]
        groups = {"a": [(0, None)], "b": [(1, None)], "c": [(2, None)], "sum": [(0, None), (1, None)]}
        callback = GradientAlignmentCurve(self.temp.name, 2, groups, n_points=3)
        return model, conditions, callback

    def test_known_hidden_component_norms_and_interval(self):
        class Identity(torch.nn.Module):
            def forward(self, p):
                return p

        points = torch.ones((6, 4))
        values = torch.tensor([[1.]*4, [2.]*4, [3.]*4, [4.]*4, [100.]*4, [100.]*4])
        callback = KnownHiddenErrorCurve(self.temp.name, 2, points, values,
                                         [4.1, 4.15, 4.11, 4.12, 4., 5.], [4.1, 4.15])
        callback(trainer(Identity()))
        self.assertEqual((len(callback.known_data[0]), len(callback.hidden_data[0])), (2, 2))
        np.testing.assert_allclose(callback.metric_history[0][0], np.sqrt(1 / 5))
        np.testing.assert_allclose(callback.metric_history[0][1], np.sqrt(13 / 25))
        self.assertTrue((self.folder / "known_hidden_error_curve.html").exists())
        self.assertTrue((self.folder / "known_hidden_error_curve.csv").exists())
        with self.assertRaisesRegex(ValueError, "both known and hidden"):
            KnownHiddenErrorCurve(self.temp.name, 1, points[:2], values[:2], [4.1, 4.15], [4.1, 4.15])

    def test_pde_raw_statistics_coordinate_derivatives_and_time_scaling(self):
        condition, callback = self.pde()
        model = Polynomial()
        model.theta.grad = torch.tensor(19., dtype=torch.float64)
        t = trainer(model, [condition])
        with patch.object(callback, "save_fig") as save:
            with torch.no_grad():  # callback must explicitly re-enable derivatives
                callback(t)
            first = callback.metric_history[0]
            np.testing.assert_allclose(first["rms"][0, :, 0], np.sqrt(20 / 3))
            np.testing.assert_allclose(first["rms"][1, :, 0], np.sqrt(200 / 3))
            np.testing.assert_allclose(first["rms"][:, :, 1:3], 2.)
            np.testing.assert_allclose(first["p95"][0, :, 0], 3.8)
            snapshot_points = callback.train_points.clone()
            with torch.no_grad():
                model.theta.mul_(2)
            t.current_epoch = 1
            callback(t)
            self.assertEqual(len(callback.epochs), 1)
            t.current_epoch = 2
            callback(t)
            np.testing.assert_allclose(callback.metric_history[1]["rms"], 2 * first["rms"])
            torch.testing.assert_close(callback.train_points, snapshot_points)
            self.assertEqual(len(save.call_args_list[0].args[0].data), 16)
        self.assertEqual(model.theta.grad.item(), 19.)
        self.assertTrue(model.training)
        self.assertEqual(len(np.load(self.folder / "pde_residual_history.npz")["epochs"]), 2)

    def test_pde_requires_initialized_training_points_and_rejects_overlap(self):
        condition, callback = self.pde()
        callback.independent_points = condition.points[:, :3].detach().clone()
        with self.assertRaisesRegex(ValueError, "overlap"):
            callback(trainer(Polynomial(), [condition]))
        condition, callback = self.pde()
        callback.n_points = 1
        callback.independent_points = condition.points[1:2, :3].detach().clone()
        with self.assertRaisesRegex(ValueError, "overlap"):
            callback(trainer(Polynomial(), [condition]))
        condition, callback = self.pde()
        condition.points = None
        with self.assertRaisesRegex(RuntimeError, "Initialize"):
            callback(trainer(Polynomial(), [condition]))

    def test_group_gradients_are_summed_before_norms_and_cosines(self):
        model, conditions, callback = self.alignment()
        t = trainer(model, conditions, [2., 3., 1.])
        with patch.object(callback, "save_fig"):
            callback(t)
        data = callback.metric_history[0]
        np.testing.assert_allclose(data["raw_norms"], [2., 2., 4., 0.])
        np.testing.assert_allclose(data["weighted_norms"], [4., 6., 4., 2.])
        np.testing.assert_allclose(data["cosines"][:3, :3], [[1., -1., 0.], [-1., 1., 0.], [0., 0., 1.]])
        self.assertEqual(data["cosines"][0, 3], -1.)
        self.assertEqual(data["cosines"][1, 3], 1.)

    def test_gradient_observer_preserves_grads_rng_buffers_modes_and_training_points(self):
        model, conditions, callback = self.alignment(stochastic=True)
        t = trainer(model, conditions, [2., 3., 1.])
        model.theta.grad = torch.tensor([7., 11.], dtype=torch.float64)
        model.eval()
        point_objects = [(c.points, c.batch_points) for c in conditions]
        torch_state, np_state, py_state = torch.random.get_rng_state().clone(), np.random.get_state(), random.getstate()
        optimizer_state = copy.deepcopy(t.optimizer.state_dict())
        with patch.object(callback, "save_fig"):
            callback(t)
            t.current_epoch = 2
            callback(t)
        torch.testing.assert_close(model.theta.grad, torch.tensor([7., 11.], dtype=torch.float64))
        self.assertFalse(model.training)
        self.assertEqual(model.counter.item(), 0.)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), torch_state))
        np.testing.assert_array_equal(np.random.get_state()[1], np_state[1])
        self.assertEqual(random.getstate(), py_state)
        self.assertEqual(t.optimizer.state_dict(), optimizer_state)
        for c, (points, batch) in zip(conditions, point_objects):
            self.assertIs(c.points, points)
            self.assertIs(c.batch_points, batch)
        np.testing.assert_allclose(callback.metric_history[0]["weighted_norms"], callback.metric_history[1]["weighted_norms"])

    def test_alignment_uses_fixed_samples_with_corresponding_labels(self):
        model = VectorModel()
        points = torch.arange(24).reshape(6, 4).double()
        labels = torch.arange(6).double()
        condition = make_condition(lambda m, p: [m.theta[0] * p[:, 0] - p.vals], points, labels)
        callback = GradientAlignmentCurve(self.temp.name, 1, {"data": [(0, None)]}, n_points=3)
        with patch.object(callback, "save_fig"):
            callback(trainer(model, [condition], [1.]))
        sample, targets = callback.condition_data[0]
        torch.testing.assert_close(targets, sample[:, 0] / 4)

    def test_zero_group_gradient_is_not_reported_as_orthogonality(self):
        model, conditions, callback = self.alignment()
        with patch.object(callback, "save_fig"):
            callback(trainer(model, conditions, [1., 1., 1.]))
        self.assertTrue(np.isnan(callback.metric_history[0]["cosines"][3]).all())

    def test_unknown_weighting_is_rejected_and_restores_state(self):
        model, conditions, callback = self.alignment(stochastic=True)
        t = trainer(model, conditions)
        t.calc_loss = lambda t: None
        state = torch.random.get_rng_state().clone()
        with self.assertRaisesRegex(ValueError, "supports ConstantLosses"):
            callback(t)
        self.assertTrue(torch.equal(torch.random.get_rng_state(), state))
        self.assertTrue(model.training)
        self.assertEqual(model.counter.item(), 0.)

    def test_new_callbacks_are_classified_correctly_and_write_interactive_html(self):
        model, conditions, alignment = self.alignment()
        pde_condition, pde = self.pde()
        organizer = CallbacksOrganizer([alignment, pde])
        self.assertEqual(len(organizer.grad_callbacks), 2)
        self.assertFalse(organizer.base_callbacks)
        alignment(trainer(model, conditions, [2., 3., 1.]))
        pde(trainer(Polynomial(), [pde_condition]))
        for name in ("pde_residual_by_time", "pde_residual_history", "gradient_alignment", "gradient_group_norms"):
            self.assertIn("Plotly.newPlot", (self.folder / (name + ".html")).read_text(encoding="utf-8"))

    def test_aorta_factory_separates_spatial_and_temporal_test_coverage(self):
        from examples.navier_stokes_aorta.run_train import initialize_error_curves

        data = self.folder / "data_inner"
        data.mkdir()
        for time in (4.1, 4.11, 4.15, 4.2, 4.3):
            (data / f"field_{time}.vtp").touch()
        scalers = {"mean": torch.zeros(4), "std": torch.ones(4)}
        torch.save(scalers, self.folder / "scaler.pth")
        cfg = OmegaConf.create({
            "paths": {"data_path": str(self.folder), "save_dir": str(self.folder),
                      "path_pnt_sc": str(self.folder / "scaler.pth"), "path_val_sc": str(self.folder / "scaler.pth")},
            "problem": {"known_times": [4.1, 4.15, 4.2]}, "trainer": {"random_seed": 42},
            "visualization": {"save_period": 2, "save_mode": "html"}, "diagnostic_curves": {"enabled": False},
        })
        points = torch.zeros((4, 4))
        points[:, 3] = torch.tensor([4.1, 4.11, 4.15, 4.2])
        geometry = SimpleNamespace(points=points[[0, 2, 3]], values=torch.ones((3, 4)))
        condition = SimpleNamespace(geometry=geometry, points=None, batch_size=1)
        with patch("examples.navier_stokes_aorta.run_train.get_vtp_data", return_value=(points, torch.ones((4, 3)), torch.ones((4, 1)))) as load:
            callbacks = initialize_error_curves(cfg, [None, None, None, condition])
        self.assertEqual(load.call_args.kwargs["known_times"], [4.1, 4.11, 4.15, 4.2])
        self.assertIsNone(callbacks[0].train_data)
        self.assertIs(callbacks[0].train_condition, condition)
        condition.points = geometry.points[[0, 2]].clone()
        condition.points.vals = geometry.values[[0, 2]].clone()
        state = trainer(torch.nn.Linear(4, 4))
        state.num_batches = 2
        with patch.object(callbacks[0], "save_fig"):
            callbacks[0](state)
        self.assertEqual((len(callbacks[0].train_data[0]), len(callbacks[0].test_data[0])), (2, 3))
        torch.testing.assert_close(callbacks[0].train_data[0], condition.points)
        torch.testing.assert_close(callbacks[0].test_data[0], points[[0, 2, 3]])
        self.assertEqual(len(callbacks[1].points), 4)
        self.assertEqual((len(callbacks[2].known_data[0]), len(callbacks[2].hidden_data[0])), (3, 1))


if __name__ == "__main__":
    unittest.main()
