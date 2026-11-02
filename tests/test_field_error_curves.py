import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from multipinn.callbacks import TrainTestErrorCurve, TestErrorByTimeCurve
from multipinn.callbacks.callbacks_organizer import CallbacksOrganizer


class RecordingModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.tensor([.1, .2, .3, .4]))
        self.inputs = []

    def forward(self, points):
        self.inputs.append(points.detach().cpu().clone())
        return points + self.bias


def trainer(model, epoch):
    return SimpleNamespace(current_epoch=epoch, pinn=SimpleNamespace(model=model))


class FieldErrorCurvesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix=".field-error-test-", dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.model = RecordingModel()
        self.mean = torch.tensor([10., 20., 30., 40.])
        self.std = torch.tensor([2., 3., 5., 7.])

    def physical(self, values):
        return values * self.std + self.mean

    def test_matched_train_test_norms_period_and_sparse_epoch_axis(self):
        train = torch.arange(28).float().reshape(7, 4) / 10
        test = torch.arange(20).float().reshape(5, 4) / 5
        callback = TrainTestErrorCurve(self.temp.name, 4, train, self.physical(train),
                                      test, self.physical(test), self.physical, batch_size=3)
        with patch.object(callback, "save_fig") as save:
            callback(trainer(self.model, 0))
            calls = len(self.model.inputs)
            callback(trainer(self.model, 1))
            self.assertEqual(len(self.model.inputs), calls)
            with torch.no_grad():
                self.model.bias.mul_(2)
            callback(trainer(self.model, 4))
        self.assertEqual(callback.epochs, [0, 4])
        for split, points in enumerate((train, test)):
            expected = np.linalg.norm((self.physical(points + self.model.bias) - self.physical(points)).detach().numpy(), axis=0)
            expected /= np.linalg.norm(self.physical(points).numpy(), axis=0)
            np.testing.assert_allclose(callback.metric_history[-1][split], expected, rtol=1e-6)
        fig = save.call_args.args[0]
        self.assertEqual(len(fig.data), 8)
        self.assertEqual(list(fig.data[0].x), [0, 4])
        self.assertEqual(fig.data[0].line.color, fig.data[1].line.color)
        self.assertEqual((fig.data[0].line.dash, fig.data[1].line.dash), ("solid", "dash"))
        self.assertIsNone(fig.data[0].xaxis)  # all traces use the same axes
        self.assertTrue(self.model.training)
        self.assertIsNone(self.model.bias.grad)
        callback.reset()
        self.assertEqual(callback.metric_history, [])
        self.assertEqual(callback.epochs, [])

    def test_time_filter_group_norms_endpoints_and_epoch_slider(self):
        times = torch.tensor([4.3, 4.1, 4.05, 4.2, 4.15, 4.15, 4.1])
        points = torch.arange(28).float().reshape(7, 4) / 10
        callback = TestErrorByTimeCurve(
            self.temp.name, 2, points, self.physical(points), times, [4.2, 4.1],
            self.physical, batch_size=4,
        )
        with patch.object(callback, "save_fig") as save:
            callback(trainer(self.model, 0))
            calls = len(self.model.inputs)
            callback(trainer(self.model, 1))
            self.assertEqual(len(self.model.inputs), calls)
            callback(trainer(self.model, 2))
        self.assertEqual(len(callback.points), 5)
        np.testing.assert_allclose(callback.times, [4.1, 4.15, 4.2], atol=1e-6)
        for group in range(3):
            rows = callback.group_ids == group
            p = callback.points[rows]
            expected = np.linalg.norm((self.physical(p + self.model.bias) - self.physical(p)).detach().numpy(), axis=0)
            expected /= np.linalg.norm(self.physical(p).numpy(), axis=0)
            np.testing.assert_allclose(callback.metric_history[-1][group], expected, rtol=1e-6)
        seen = torch.cat(self.model.inputs[:calls])
        torch.testing.assert_close(seen, callback.points)
        fig = save.call_args.args[0]
        self.assertEqual(len(fig.data), 4)
        self.assertEqual(list(fig.layout.xaxis.range), [4.1, 4.2])
        self.assertEqual([frame.name for frame in fig.frames], ["0", "2"])
        self.assertEqual(fig.layout.sliders[0].active, 1)
        self.assertEqual(len(fig.layout.shapes), 2)
        self.assertTrue(self.model.training)
        with patch.object(fig, "write_html") as write:
            callback.save_fig(fig, callback.save_name)
            self.assertFalse(write.call_args.kwargs["auto_play"])

    def test_train_test_filters_known_physical_times_before_inference(self):
        train = torch.arange(12).float().reshape(3, 4) / 10
        test = torch.arange(28).float().reshape(7, 4) / 5 + 10
        # Model coordinates deliberately do not encode the physical timestamps.
        test[:, 3] = 0
        times = [4.05, 4.1 + 3e-7, 4.13, 4.15 - 2e-7, 4.2, 4.3, 4.14]
        values = self.physical(test)
        values[[0, 2, 5, 6]] = 1e6
        selected = torch.tensor([1, 3, 4])
        callback = TrainTestErrorCurve(
            self.temp.name, 2, train, self.physical(train), test, values,
            self.physical, batch_size=2, test_times=times, known_times=[4.1, 4.15, 4.2],
        )
        torch.testing.assert_close(callback.test_data[0], test[selected])
        torch.testing.assert_close(callback.test_data[1], values[selected])
        with patch.object(callback, "save_fig") as save:
            callback(trainer(self.model, 0))
        seen_test = torch.cat(self.model.inputs[2:])
        torch.testing.assert_close(seen_test, test[selected])
        predicted = self.physical(test[selected] + self.model.bias).detach().numpy()
        expected = np.linalg.norm(predicted - values[selected].numpy(), axis=0)
        expected /= np.linalg.norm(values[selected].numpy(), axis=0)
        np.testing.assert_allclose(callback.metric_history[-1][1], expected, rtol=1e-6)
        self.assertIn("known times", save.call_args.args[0].layout.title.text)

    def test_train_test_rejects_incomplete_or_empty_time_selection(self):
        points = torch.ones(3, 4)
        for metadata in ({"known_times": [4.1]}, {"test_times": [4.1] * 3}):
            with self.assertRaisesRegex(ValueError, "together"):
                TrainTestErrorCurve(self.temp.name, 1, points, points, points, points, **metadata)
        with self.assertRaisesRegex(ValueError, "No test points at known_times"):
            TrainTestErrorCurve(self.temp.name, 1, points, points, points, points,
                                test_times=[4.11, 4.12, 4.13], known_times=[4.1, 4.2])
        with self.assertRaisesRegex(ValueError, "one finite physical test time"):
            TrainTestErrorCurve(self.temp.name, 1, points, points, points, points,
                                test_times=[4.1], known_times=[4.1, 4.2])

    def test_actual_training_rows_use_all_batches_labels_and_refresh(self):
        points = torch.arange(24).float().reshape(6, 4) / 10
        points.vals = points.clone()
        condition = SimpleNamespace(points=points, batch_size=2, batch_points=points[:2])
        test = torch.ones((3, 4))
        callback = TrainTestErrorCurve(
            self.temp.name, 1, None, None, test, self.physical(test), self.physical,
            batch_size=3, train_condition=condition, train_values_transform=self.physical,
        )
        self.assertIsNone(callback.train_data)
        state = trainer(self.model, 0)
        state.num_batches = 2
        with patch.object(callback, "save_fig"):
            callback(state)
            torch.testing.assert_close(callback.train_data[0], points[:4])
            torch.testing.assert_close(callback.train_data[1], self.physical(points[:4]))
            expected = np.linalg.norm((self.physical(points[:4] + self.model.bias) - self.physical(points[:4])).detach().numpy(), axis=0)
            expected /= np.linalg.norm(self.physical(points[:4]).numpy(), axis=0)
            np.testing.assert_allclose(callback.metric_history[0][0], expected, rtol=1e-6)
            saved = torch.load(Path(self.temp.name) / "train_error_points_initial.pth", weights_only=True)
            torch.testing.assert_close(saved['points'], points[:4])
            torch.testing.assert_close(saved['values'], self.physical(points[:4]))
            replacement = points + 1
            replacement.vals = replacement.clone()
            condition.points = replacement
            state.current_epoch = 1
            callback(state)
        torch.testing.assert_close(callback.train_data[0], replacement[:4])
        self.assertIs(condition.points, replacement)
        self.assertIsNone(self.model.bias.grad)
        self.assertEqual(len((Path(self.temp.name) / "train_test_error_curve.csv").read_text().splitlines()), 17)

    def test_actual_training_rows_require_initialized_points_and_targets(self):
        points = torch.ones((3, 4))
        condition = SimpleNamespace(points=None, batch_size=3)
        callback = TrainTestErrorCurve(self.temp.name, 1, None, None, points, points,
                                      train_condition=condition)
        with self.assertRaisesRegex(RuntimeError, "Initialize supervised training points"):
            callback(trainer(self.model, 0))
        condition.points = points
        with self.assertRaisesRegex(ValueError, "provide .vals"):
            callback(trainer(self.model, 0))
        with self.assertRaisesRegex(ValueError, "not both"):
            TrainTestErrorCurve(self.temp.name, 1, points, points, points, points,
                                train_condition=condition)

    def test_html_files_are_self_contained_interactive_and_organized_without_grad(self):
        points = torch.ones(3, 4)
        first = TrainTestErrorCurve(self.temp.name, 1, points, points, points, points, batch_size=2)
        second = TestErrorByTimeCurve(self.temp.name, 1, points, points, [4.1, 4.15, 4.2], [4.1, 4.2])
        organizer = CallbacksOrganizer([first, second])
        self.assertEqual(len(organizer.base_callbacks), 2)
        self.assertEqual(len(organizer.grad_callbacks), 0)
        for callback in organizer.base_callbacks:
            callback(trainer(self.model, 0))
            html = (Path(self.temp.name) / f"{callback.save_name}.html").read_text(encoding="utf-8")
            self.assertIn("Plotly.newPlot", html)
            self.assertNotIn('src="https://cdn.plot.ly', html)
        self.assertIn("Plotly.addFrames", html)

    def test_zero_reference_components(self):
        points = torch.zeros(3, 4)
        callback = TrainTestErrorCurve(self.temp.name, 1, points, points, points, points)
        with torch.no_grad():
            self.model.bias.zero_()
        with patch.object(callback, "save_fig"):
            callback(trainer(self.model, 0))
            np.testing.assert_array_equal(callback.metric_history[-1], np.zeros((2, 4)))
            with torch.no_grad():
                self.model.bias.fill_(1)
            callback(trainer(self.model, 1))
            self.assertTrue(np.isnan(callback.metric_history[-1]).all())

    def test_validation_preserves_mixed_module_modes(self):
        model = torch.nn.Sequential(torch.nn.Dropout(), torch.nn.Linear(4, 4))
        model.train()
        model[0].eval()
        points = torch.ones(3, 4)
        callback = TrainTestErrorCurve(self.temp.name, 1, points, points, points, points)
        with patch.object(callback, "save_fig"):
            callback(trainer(model, 0))
        self.assertTrue(model.training)
        self.assertFalse(model[0].training)
        self.assertTrue(model[1].training)

    def test_reject_invalid_data_and_interval(self):
        points = torch.ones(3, 4)
        with self.assertRaisesRegex(ValueError, "positive"):
            TrainTestErrorCurve(self.temp.name, 0, points, points, points, points)
        with self.assertRaisesRegex(ValueError, "equal row counts"):
            TrainTestErrorCurve(self.temp.name, 1, points, points[:2], points, points)
        with self.assertRaisesRegex(ValueError, "No test frames"):
            TestErrorByTimeCurve(self.temp.name, 1, points, points, [3., 3., 3.], [4.1, 4.2])
        with self.assertRaisesRegex(ValueError, "known_times"):
            TestErrorByTimeCurve(self.temp.name, 1, points, points, [4.1, 4.15, 4.2], [])


if __name__ == "__main__":
    unittest.main()
