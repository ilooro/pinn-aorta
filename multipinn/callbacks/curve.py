import gc
from pathlib import Path
from typing import Callable, List, Literal, Sequence, Union

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import torch

from ..trainer import Trainer
from .base_callback import BaseCallback, BaseCallbackWithGrad
from .grid import Grid, GridWithGrad
from .save import BaseImageSave
from .diagnostics import (
    add_epoch_slider, append_csv, diagnostic_state, flat_gradient,
    frozen_condition_data, model_device, relative_time_masks, sample_rows,
)


class BasicCurve(BaseImageSave):
    """Base class for creating and saving training curves.

    Provides core functionality for drawing and saving various training metrics as curves.
    Supports multiple output formats and customizable styling.

    Attributes:
        curve_names (List[str]): Names of curves to be plotted
        save_name (str): Base name for saving the curve files
        metric_history (List): History of metric values to plot
        style (dict): Plotly figure styling options
    """

    def __init__(
        self,
        save_dir: str,
        period: int,
        save_name: str,
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        """Initialize the curve plotting class.

        Args:
            save_dir (str): Directory where curve plots will be saved
            period (int): How often to update the curve (in epochs)
            save_name (str): Base name for saving curve files
            save_mode (Literal["html", "png", "pt", "show"]): Output format for curves
            style (dict, optional): Plotly figure styling options. Defaults to {}.
        """
        super().__init__(period, save_dir, save_mode=save_mode)
        self.curve_names = []
        self.save_name = save_name
        self.metric_history = []
        self.style = style if style is not None else {}

    def draw(
        self,
        values: Sequence,
        v_names: List[str],
        coord: np.ndarray,
    ):
        """Draw curves using plotly.

        Args:
            values (Sequence): Values to plot for each curve
            v_names (List[str]): Names for each curve
            coord (np.ndarray): X-axis coordinates
        """
        fig = go.Figure()
        for val, name in zip(values, v_names):
            fig.add_trace(go.Scatter(x=coord, y=val, mode="lines", name=name))
        fig.update(**self.style)
        self.save_fig(fig, self.save_name)
        del fig
        gc.collect()

    @staticmethod
    def dict_data(fig):
        """Extract Y values from plotly figure data.

        Args:
            fig (go.Figure): Plotly figure object

        Returns:
            dict: Dictionary mapping curve names to Y values
        """
        data = {}
        for d in fig.data:
            data[d.name] = d.y
        return data

    def init_curve_names(self, conditions):
        """Initialize curve names based on conditions.

        Args:
            conditions: Training conditions defining curve labels
        """
        for counter, cond in enumerate(conditions):
            cond_name = cond.function.__name__
            for i in range(cond.output_len):
                self.curve_names.append(f"{cond_name}.{i}")
        self.curve_names.append("Total loss")

    def reset(self, new_save_dir: str = None):
        """Reset the curve's state and optionally change save directory.

        Args:
            new_save_dir (str, optional): New directory for saving curves
        """
        super().reset(new_save_dir)
        self.metric_history = []


class GridResidualCurve(BaseCallbackWithGrad, BasicCurve):
    """Callback for plotting residual values on a grid during training.

    Calculates and visualizes residuals at grid points for a specific condition.
    Requires gradient computation for accurate residual calculation.
    """

    def __init__(
        self,
        save_dir: str,
        period: int,
        grid: Union[Grid, GridWithGrad],
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        condition_index: int = 0,
        style: dict = None,
    ):
        """Initialize the grid residual curve plotter.

        Args:
            save_dir (str): Directory for saving plots
            period (int): Plot update frequency in epochs
            grid (Union[Grid, GridWithGrad]): Grid for residual calculation
            save_mode (Literal["html", "png", "pt", "show"]): Output format
            condition_index (int): Index of condition to plot residuals for
            style (dict, optional): Custom plotting style options
        """
        style = style if style is not None else {}
        default_style = {
            "layout_yaxis_type": "log",
            "layout_title": f"Grid Residual {condition_index}",
            "layout_xaxis_title": "Epoch",
            "layout_yaxis_title": "Residual",
        }
        BasicCurve.__init__(
            self,
            save_dir + "/grid_residual",
            period,
            f"grid_residual_condition_{condition_index}",
            save_mode=save_mode,
            style=default_style | style,
        )

        if isinstance(grid, GridWithGrad):
            self.grid = grid
        elif isinstance(grid, Grid):
            self.grid = GridWithGrad.from_Grid(grid)
        else:
            raise ValueError("Please provide an instance of Grid or GridWithGrad")
        self.condition_index = condition_index

    def __call__(self, trainer: Trainer) -> None:
        """Update and plot grid residuals during training.

        Args:
            trainer (Trainer): Current trainer instance
        """
        loss_arr = []
        cond = trainer.pinn.conditions[self.condition_index]
        loss_arr += trainer.pinn.condition_mean_losses_on_points(cond, self.grid.points)
        self.metric_history.append(torch.stack(loss_arr, dim=0).detach().cpu())

        if trainer.current_epoch == 0:
            for i in range(cond.output_len):
                self.curve_names.append(f"Condition {self.condition_index}.{i}")
        elif trainer.current_epoch % self.period == 0:
            loss_arr_tensor = torch.stack(self.metric_history, dim=1)
            BasicCurve.draw(
                self,
                loss_arr_tensor,
                self.curve_names,
                np.arange(trainer.current_epoch + 1),
            )


class LossCurve(BaseCallback, BasicCurve):
    """Callback for plotting training loss curves.

    Creates and updates plots showing the evolution of training losses over epochs.
    Supports multiple loss components and total loss visualization.
    """

    def __init__(
        self,
        save_dir: str,
        period: int,
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        """Initialize the loss curve plotter.

        Args:
            save_dir (str): Directory for saving plots
            period (int): Plot update frequency in epochs
            save_mode (Literal["html", "png", "pt", "show"]): Output format
            style (dict, optional): Custom plotting style options
        """
        style = style if style is not None else {}
        default_style = {
            "layout_yaxis_type": "log",
            "layout_title": "Loss curve",
            "layout_xaxis_title": "Epoch",
            "layout_yaxis_title": "Loss",
        }
        BasicCurve.__init__(
            self,
            save_dir,
            period,
            "loss_curve",
            save_mode=save_mode,
            style=default_style | style,
        )

    def __call__(self, trainer: Trainer) -> None:
        """Update and plot loss curves during training.

        Args:
            trainer (Trainer): Current trainer instance
        """
        self.metric_history.append(trainer.epoch_loss_detailed.detach().cpu())
        if trainer.current_epoch == 0:
            self.init_curve_names(trainer.pinn.conditions)
        elif trainer.current_epoch % self.period == 0:
            loss_arr_tensor = torch.stack(self.metric_history, dim=1)
            loss_arr_tensor = torch.cat(
                (loss_arr_tensor, torch.sum(loss_arr_tensor, dim=0, keepdim=True))
            )
            BasicCurve.draw(
                self,
                loss_arr_tensor,
                self.curve_names,
                np.arange(trainer.current_epoch + 1),
            )

def _field_error_data(points, values, field_names):
    """Keep validation reserves on CPU; inputs are model coordinates, targets physical."""
    points = torch.as_tensor(points, device="cpu").detach()
    values = torch.as_tensor(values, device="cpu").detach()
    if points.ndim != 2 or values.ndim != 2 or len(points) != len(values) or not len(points):
        raise ValueError("Expected nonempty points/values matrices with equal row counts")
    if values.shape[1] != len(field_names):
        raise ValueError("field_names must match the number of target components")
    if not torch.isfinite(points).all() or not torch.isfinite(values).all():
        raise ValueError("Field error data must contain finite coordinates and targets")
    return points, values


@torch.no_grad()
def _batched_field_relative_l2(model, points, values, batch_size, output_transform,
                               group_ids=None, n_groups=1):
    """Accumulate squared norms, never average per-batch relative errors.

    output_transform receives CPU predictions and returns physical values.
    An identically zero reference has error 0 for an exact prediction, NaN otherwise.
    """
    anchor = next(model.parameters(), None)
    if anchor is None:
        anchor = next(model.buffers(), None)
    device = anchor.device if anchor is not None else points.device
    numerator = torch.zeros((n_groups, values.shape[1]), dtype=torch.float64, device="cpu")
    denominator = torch.zeros_like(numerator)
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        for start in range(0, len(points), batch_size):
            stop = start + batch_size
            predicted = model(points[start:stop].to(device)).detach().cpu()
            if output_transform is not None:
                predicted = output_transform(predicted)
            reference = values[start:stop].double()
            if predicted.shape != reference.shape:
                raise ValueError("Model predictions must match the target field shape")
            squared_error = (predicted.double() - reference).square()
            squared_reference = reference.square()
            if group_ids is None:
                numerator[0] += squared_error.sum(0)
                denominator[0] += squared_reference.sum(0)
            else:
                numerator.index_add_(0, group_ids[start:stop], squared_error)
                denominator.index_add_(0, group_ids[start:stop], squared_reference)
    finally:
        for module, training in modes:
            module.training = training
    num, den = numerator.numpy(), denominator.numpy()
    ratio = np.divide(num, den, out=np.full_like(num, np.nan), where=den > 0)
    ratio[(num == 0) & (den == 0)] = 0
    return np.sqrt(ratio)


class TrainTestErrorCurve(BaseCallback, BasicCurve):
    """One Plotly figure: relative L2 of each physical field on train and test vs epoch.

    Points must already be in model input coordinates. Values must be in physical
    units. For standardized model outputs, pass a CPU scaler's inverse_transform.
    Metrics are evaluated only every ``period`` epochs, including epoch zero.
    For spatial generalization at known times, pass physical ``test_times`` and
    ``known_times`` together. Hidden and out-of-interval test rows are then removed
    once, before inference. Train rows must already contain the known-time slices.
    Without time metadata, the supplied datasets are evaluated as-is, allowing
    this callback to be used for problems without a time coordinate.

    To measure the rows actually used by supervised training, pass None for both
    train arrays and supply ``train_condition``. Its current ``points`` and
    ``points.vals`` are read after point generation, across all trainer batches.
    ``train_values_transform`` converts those labels to physical units if needed.
    """

    def __init__(self, save_dir, period, train_points, train_values, test_points, test_values,
                 output_transform=None, batch_size=8192, field_names=("u", "v", "w", "p"),
                 save_mode="html", style=None, *, test_times=None, known_times=None,
                 time_tolerance=1e-4, train_condition=None, train_values_transform=None):
        if period < 1 or batch_size < 1:
            raise ValueError("period and batch_size must be positive")
        self.field_names = tuple(field_names)
        self.split_names = ("train", "test")
        self.train_condition = train_condition
        self.train_values_transform = train_values_transform
        if train_condition is not None:
            if train_points is not None or train_values is not None:
                raise ValueError("Pass train arrays or train_condition, not both")
            self.train_data = None
        else:
            if train_values_transform is not None:
                raise ValueError("train_values_transform requires train_condition")
            self.train_data = _field_error_data(train_points, train_values, self.field_names)
        self.test_data = _field_error_data(test_points, test_values, self.field_names)
        if (test_times is None) != (known_times is None):
            raise ValueError("Pass test_times and known_times together")
        self.known_times = None
        if known_times is not None:
            known_mask, _ = relative_time_masks(test_times, known_times, len(self.test_data[0]), time_tolerance)
            if not known_mask.any():
                raise ValueError("No test points at known_times")
            self.test_data = tuple(data[known_mask] for data in self.test_data)
            self.known_times = np.unique(np.asarray(known_times, dtype=float))
        self.batch_size = batch_size
        self.output_transform = output_transform
        self.epochs = []
        BasicCurve.__init__(self, save_dir, period, "train_test_error_curve", save_mode, {
            "layout_title": ("Train / test field errors at known times" if self.known_times is not None
                             else "Train / test field errors"),
            "layout_xaxis_title": "Epoch",
            "layout_yaxis_title": "Relative L2 error (physical fields)",
            "layout_yaxis_type": "log",
            "layout_hovermode": "x unified",
        } | (style or {}))

    def _update_training_data(self, trainer):
        points = self.train_condition.points
        if points is None:
            raise RuntimeError("Initialize supervised training points before evaluating TrainTestErrorCurve")
        values = getattr(points, "vals", None)
        if values is None:
            raise ValueError("Supervised training points must provide .vals targets")
        count = len(points)
        batch_size = getattr(self.train_condition, "batch_size", None)
        if batch_size is not None:
            count = min(count, batch_size * getattr(trainer, "num_batches", 1))
        inputs = points[:count].detach().cpu().clone()
        targets = values[:count].detach().cpu().clone()
        if self.train_values_transform is not None:
            targets = self.train_values_transform(targets)
        self.train_data = _field_error_data(inputs, targets, self.field_names)
        if not self.epochs and self.save_mode != "show":
            torch.save({"epoch": int(trainer.current_epoch), "points": inputs, "values": targets,
                        "known_times": self.known_times.tolist() if self.known_times is not None else None},
                       self.path / "train_error_points_initial.pth")

    def __call__(self, trainer):
        if trainer.current_epoch % self.period:
            return
        if self.train_condition is not None:
            self._update_training_data(trainer)
        errors = [_batched_field_relative_l2(trainer.pinn.model, *data, self.batch_size,
                                             self.output_transform)[0]
                  for data in (self.train_data, self.test_data)]
        self.epochs.append(trainer.current_epoch)
        self.metric_history.append(np.stack(errors))
        history = np.stack(self.metric_history)
        colors = ("#636EFA", "#EF553B", "#00CC96", "#AB63FA")
        fig = go.Figure()
        for field, name in enumerate(self.field_names):
            for split, label in enumerate(self.split_names):
                fig.add_trace(go.Scatter(
                    x=self.epochs, y=history[:, split, field], name=f"{label}/{name}",
                    mode="lines+markers", legendgroup=name,
                    line={"color": colors[field % len(colors)], "dash": "solid" if split == 0 else "dash"},
                ))
        fig.update(**self.style)
        self.save_fig(fig, self.save_name)
        if self.train_condition is not None and self.save_mode != "show":
            rows = [[trainer.current_epoch, label, name, self.metric_history[-1][s, f]]
                    for s, label in enumerate(self.split_names) for f, name in enumerate(self.field_names)]
            append_csv(self.path / (self.save_name + ".csv"),
                       ["epoch", "split", "field", "relative_l2"], rows, len(self.epochs) == 1)

    def reset(self, new_save_dir=None):
        super().reset(new_save_dir)
        self.epochs = []


class KnownHiddenErrorCurve(TrainTestErrorCurve):
    """Test-only component relative L2, known vs hidden times, plotted against epoch.

    Both sets are taken from the same held-out spatial reserve. Hidden times are
    available reference frames inside [min(known_times), max(known_times)] that
    are not in known_times. Physical targets and CPU output_transform as above.
    """

    def __init__(self, save_dir, period, test_points, test_values, test_times, known_times,
                 output_transform=None, batch_size=8192, field_names=("u", "v", "w", "p"),
                 save_mode="html", style=None, time_tolerance=1e-4):
        points, values = _field_error_data(test_points, test_values, field_names)
        known, hidden = relative_time_masks(test_times, known_times, len(points), time_tolerance)
        if not known.any() or not hidden.any():
            raise ValueError("KnownHiddenErrorCurve needs both known and hidden reference times")
        super().__init__(save_dir, period, points[known], values[known], points[hidden], values[hidden],
                         output_transform, batch_size, field_names, save_mode,
                         {"layout_title": "Test field errors: known / hidden times"} | (style or {}))
        self.split_names = ("known", "hidden")
        self.save_name = "known_hidden_error_curve"
        self.path = Path(save_dir)
        self.known_data, self.hidden_data = self.train_data, self.test_data

    def __call__(self, trainer):
        if trainer.current_epoch % self.period:
            return
        super().__call__(trainer)
        rows = [[trainer.current_epoch, split, name, self.metric_history[-1][s, f]]
                for s, split in enumerate(self.split_names) for f, name in enumerate(self.field_names)]
        append_csv(self.path / (self.save_name + ".csv"),
                   ["epoch", "time_set", "field", "relative_l2"], rows, len(self.epochs) == 1)


class TestErrorByTimeCurve(BaseCallback, BasicCurve):
    """Test relative L2 vs physical time, with an epoch slider in a single HTML file.

    ``test_times`` is one physical timestamp per row, independent of standardized
    input coordinates. All available test slices inside the inclusive bounds of
    ``known_times`` are evaluated; outside slices are excluded before inference.
    Targets and output_transform follow TrainTestErrorCurve's physical-unit contract.
    """

    def __init__(self, save_dir, period, test_points, test_values, test_times, known_times,
                 output_transform=None, batch_size=8192, field_names=("u", "v", "w", "p"),
                 save_mode="html", style=None, time_tolerance=1e-4):
        if period < 1 or batch_size < 1 or time_tolerance < 0:
            raise ValueError("Invalid period, batch_size, or time_tolerance")
        self.field_names = tuple(field_names)
        points, values = _field_error_data(test_points, test_values, self.field_names)
        times = torch.as_tensor(test_times, device="cpu", dtype=torch.float64).detach().numpy().copy()
        known = np.asarray(known_times, dtype=float)
        if known.ndim != 1 or not len(known) or not np.isfinite(known).all():
            raise ValueError("known_times must be a nonempty finite sequence")
        if times.shape != (len(points),) or not np.isfinite(times).all():
            raise ValueError("test_times must contain one finite physical time per row")
        self.known_times = np.unique(known)
        self.tmin, self.tmax = float(known.min()), float(known.max())
        # Recover exact known times after float32 scaling / inverse scaling.
        for t in self.known_times:
            times[np.abs(times - t) <= time_tolerance] = t
        mask = (times >= self.tmin) & (times <= self.tmax)
        if not mask.any():
            raise ValueError("No test frames inside the known_times interval")
        self.times, groups = np.unique(times[mask], return_inverse=True)
        self.points, self.values = points[mask], values[mask]
        self.group_ids = torch.as_tensor(groups, device="cpu", dtype=torch.int64)
        self.batch_size = batch_size
        self.output_transform = output_transform
        self.epochs = []
        BasicCurve.__init__(self, save_dir, period, "test_error_by_time", save_mode, {
            "layout_title": "Test field errors by time",
            "layout_xaxis_title": "Physical time t",
            "layout_xaxis_range": [self.tmin, self.tmax],
            "layout_yaxis_title": "Relative L2 error (physical fields)",
            "layout_hovermode": "x unified",
        } | (style or {}))

    def _traces(self, errors):
        return [go.Scatter(x=self.times, y=errors[:, i], mode="lines+markers", name=name)
                for i, name in enumerate(self.field_names)]

    def __call__(self, trainer):
        if trainer.current_epoch % self.period:
            return
        errors = _batched_field_relative_l2(
            trainer.pinn.model, self.points, self.values, self.batch_size,
            self.output_transform, self.group_ids, len(self.times),
        )
        self.epochs.append(trainer.current_epoch)
        self.metric_history.append(errors)
        fig = go.Figure(data=self._traces(errors))
        fig.update(**self.style)
        title = fig.layout.title.text
        fig.update_layout(title=f"{title} — epoch {trainer.current_epoch}")
        for time in self.known_times:
            fig.add_vline(x=float(time), line_dash="dot", line_color="gray", opacity=0.5)
        fig.frames = [go.Frame(name=str(epoch), data=self._traces(snapshot),
                               layout={"title": f"{title} — epoch {epoch}"})
                      for epoch, snapshot in zip(self.epochs, self.metric_history)]
        fig.update_layout(sliders=[{
            "active": len(self.epochs) - 1, "currentvalue": {"prefix": "Epoch: "},
            "steps": [{"label": str(epoch), "method": "animate", "args": [[str(epoch)], {
                "mode": "immediate", "frame": {"duration": 0, "redraw": True},
                "transition": {"duration": 0},
            }]} for epoch in self.epochs],
        }])
        self.save_fig(fig, self.save_name)

    def save_fig(self, fig, file_name):
        if self.save_mode == "html":
            # Opening the file should retain the latest epoch selected by the slider.
            fig.write_html(self.path / (file_name + ".html"), auto_play=False)
        else:
            super().save_fig(fig, file_name)

    def reset(self, new_save_dir=None):
        super().reset(new_save_dir)
        self.epochs = []


class _DiagnosticSnapshotCurve(BasicCurve):
    def save_fig(self, fig, file_name):
        if self.save_mode == "html":
            fig.write_html(self.path / (file_name + ".html"), auto_play=False)
        else:
            super().save_fig(fig, file_name)

    def reset(self, new_save_dir=None):
        super().reset(new_save_dir)
        self.epochs = []


class PDEResidualByTimeCurve(BaseCallbackWithGrad, _DiagnosticSnapshotCurve):
    """Raw PDE RMS / p95 on training spatial sites vs independent sites.

    A subset of actual condition.points is frozen at the first call. Both spatial
    sets are evaluated on the SAME fixed physical time grid (model_times contains
    the corresponding model input times). Thus 'train' denotes seen spatial sites,
    not necessarily the original training space-time pairs. No labels are used.
    Prefer a physical, unweighted residual_fn; training lambda is never applied.
    Saves a time plot with an epoch slider, an epoch history plot, CSV and NPZ.
    """

    def __init__(self, save_dir, period, train_condition, independent_points, times,
                 residual_fn=None, model_times=None, n_points=512, batch_size=256, seed=42,
                 field_names=("momentum_x", "momentum_y", "momentum_z", "continuity"),
                 save_mode="html", style=None):
        if min(period, n_points, batch_size) < 1:
            raise ValueError("period, n_points and batch_size must be positive")
        self.condition = train_condition
        self.residual_fn = residual_fn or getattr(train_condition, "diagnostic_function", train_condition.function)
        independent = torch.as_tensor(independent_points, device="cpu").detach()
        self.times = np.asarray(times, dtype=float)
        if independent.ndim != 2 or not len(independent) or not torch.isfinite(independent).all():
            raise ValueError("Expected a nonempty finite independent spatial point matrix")
        if self.times.ndim != 1 or not len(self.times) or not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0):
            raise ValueError("times must be finite, nonempty and strictly increasing")
        self.model_times = torch.as_tensor(self.times if model_times is None else model_times, device="cpu").detach()
        if self.model_times.shape != (len(self.times),) or not torch.isfinite(self.model_times).all():
            raise ValueError("model_times must match times")
        self.independent_points = independent[sample_rows(independent, n_points, seed + 1)].clone()
        self.train_points = None
        self.n_points, self.batch_size, self.seed = n_points, batch_size, seed
        self.field_names = tuple(field_names)
        self.epochs = []
        BasicCurve.__init__(self, save_dir, period, "pde_residual_by_time", save_mode, style)
        self.path = Path(save_dir)

    def _freeze_points(self):
        if self.condition.points is None:
            raise RuntimeError("Initialize PDE training points before evaluating diagnostics")
        spatial = self.condition.points.detach().cpu()[:, :-1]
        if spatial.shape[1] != self.independent_points.shape[1]:
            raise ValueError("Training points must contain spatial coordinates followed by time")
        spatial = torch.from_numpy(np.unique(spatial.numpy(), axis=0))
        count = min(self.n_points, len(spatial), len(self.independent_points))
        self.train_points = spatial[sample_rows(spatial, count, self.seed)].clone()
        self.independent_points = self.independent_points[:count].to(dtype=spatial.dtype)
        train_rows = {tuple(row) for row in spatial.numpy()}
        if any(tuple(row) in train_rows for row in self.independent_points.numpy()):
            raise ValueError("PDE diagnostic train and independent spatial sites overlap")
        torch.save({"train": self.train_points, "independent": self.independent_points,
                    "times": torch.as_tensor(self.times, device="cpu"), "model_times": self.model_times,
                    "seed": self.seed}, self.path / "pde_diagnostic_points.pth")

    def _evaluate(self, model):
        result = {key: [] for key in ("rms", "p95", "global_rms", "global_p95")}
        device = model_device(model)
        for spatial in (self.train_points, self.independent_points):
            values_by_time = []
            for time in self.model_times:
                points = torch.cat((spatial, time.to(dtype=spatial.dtype).expand(len(spatial), 1)), dim=1)
                chunks = []
                for batch in points.split(self.batch_size):
                    inputs = batch.to(device).clone().detach().requires_grad_(True)
                    residuals = self.residual_fn(model, inputs)
                    if len(residuals) != len(self.field_names) or any(r.numel() != len(batch) for r in residuals):
                        raise ValueError("Expected one scalar PDE residual per point and field")
                    chunks.append(torch.stack([r.reshape(-1) for r in residuals], dim=1).detach().cpu().double().numpy())
                values_by_time.append(np.concatenate(chunks))
            values = np.stack(values_by_time)
            result["rms"].append(np.sqrt(np.mean(values**2, axis=1)))
            result["p95"].append(np.quantile(np.abs(values), .95, axis=1))
            result["global_rms"].append(np.sqrt(np.mean(values**2, axis=(0, 1))))
            result["global_p95"].append(np.quantile(np.abs(values).reshape(-1, values.shape[-1]), .95, axis=0))
        return {key: np.stack(value) for key, value in result.items()}

    def _time_traces(self, snapshot):
        traces = []
        for field in range(len(self.field_names)):
            for split, label in enumerate(("train sites", "independent")):
                for statistic in ("rms", "p95"):
                    traces.append(go.Scatter(
                        x=self.times, y=snapshot[statistic][split, :, field],
                        name=f"{label}/{statistic}", mode="lines+markers", legendgroup=f"{label}/{statistic}",
                        showlegend=field == 0, xaxis="x" if field == 0 else f"x{field + 1}",
                        yaxis="y" if field == 0 else f"y{field + 1}",
                        line={"color": "#636EFA" if split == 0 else "#EF553B",
                              "dash": "dash" if statistic == "rms" else "dot"},
                    ))
        return traces

    def _figure(self, traces, title, x_title):
        fig = make_subplots(rows=(len(self.field_names) + 1) // 2, cols=2, subplot_titles=self.field_names)
        for i, trace in enumerate(traces):
            field = i // 4
            fig.add_trace(trace, row=field // 2 + 1, col=field % 2 + 1)
        fig.update_layout(title=title, hovermode="x unified")
        fig.update_yaxes(type="log", title_text="Raw residual")
        fig.update_xaxes(title_text=x_title)
        fig.update(**self.style)
        return fig

    def __call__(self, trainer):
        if trainer.current_epoch % self.period:
            return
        if self.train_points is None:
            self._freeze_points()
        with diagnostic_state(trainer.pinn.model, self.seed):
            snapshot = self._evaluate(trainer.pinn.model)
        self.epochs.append(trainer.current_epoch)
        self.metric_history.append(snapshot)
        fig = self._figure(self._time_traces(snapshot), f"PDE residuals — epoch {trainer.current_epoch}", "Physical time t")
        fig.update_xaxes(range=[float(self.times[0]), float(self.times[-1])])
        add_epoch_slider(fig, [go.Frame(name=str(epoch), data=self._time_traces(data),
                                        layout={"title": f"PDE residuals — epoch {epoch}"})
                               for epoch, data in zip(self.epochs, self.metric_history)], self.epochs)
        self.save_fig(fig, self.save_name)
        history = []
        for field in range(len(self.field_names)):
            for split, label in enumerate(("train sites", "independent")):
                for statistic in ("rms", "p95"):
                    history.append(go.Scatter(x=self.epochs,
                        y=[data["global_" + statistic][split, field] for data in self.metric_history],
                        name=f"{label}/{statistic}", mode="lines+markers", showlegend=field == 0,
                        legendgroup=f"{label}/{statistic}",
                        line={"color": "#636EFA" if split == 0 else "#EF553B",
                              "dash": "solid" if statistic == "rms" else "dot"}))
        self.save_fig(self._figure(history, "PDE residual history (all diagnostic times)", "Epoch"), "pde_residual_history")
        rows = [[trainer.current_epoch, label, time, name, snapshot["rms"][s, t, f], snapshot["p95"][s, t, f]]
                for s, label in enumerate(("train_sites", "independent"))
                for t, time in enumerate(self.times) for f, name in enumerate(self.field_names)]
        append_csv(self.path / "pde_residual_by_time.csv", ["epoch", "spatial_set", "time", "field", "rms", "p95"], rows, len(self.epochs) == 1)
        np.savez_compressed(self.path / "pde_residual_history.npz", epochs=self.epochs, times=self.times,
                            fields=self.field_names, **{key: np.stack([data[key] for data in self.metric_history]) for key in snapshot})


class GradientAlignmentCurve(BaseCallbackWithGrad, _DiagnosticSnapshotCurve):
    """Cosines of weighted group gradients, plus raw/weighted norms and losses.

    groups maps names to [(condition_index, component_indices_or_None), ...].
    Gradient vectors are summed WITHIN a group before computing norms/cosines.
    Samples are frozen from actual training condition.points on the first call.
    ConstantLosses and sum-of-means objectives are supported; unknown weighting
    schemes raise rather than silently displaying incorrect weighted gradients.
    This is a fixed-sample local diagnostic after the optimizer step, not an
    attribution of Adam updates. It leaves model .grad and optimizer state alone.
    """

    def __init__(self, save_dir, period, groups, n_points=512, seed=42,
                 save_mode="html", style=None):
        if min(period, n_points) < 1 or not groups:
            raise ValueError("Expected positive period/n_points and nonempty groups")
        self.groups = {name: list(terms) for name, terms in groups.items()}
        if any(not terms for terms in self.groups.values()):
            raise ValueError("Gradient groups cannot be empty")
        self.n_points, self.seed = n_points, seed
        self.condition_data = {}
        self.epochs = []
        BasicCurve.__init__(self, save_dir, period, "gradient_alignment", save_mode, style)
        self.path = Path(save_dir)

    def _weights(self, trainer, counts):
        from ..regularization.constant import ConstantLosses

        if isinstance(trainer.calc_loss, ConstantLosses):
            weights = np.asarray([float(w) for w in trainer.calc_loss.lambdas])
        elif getattr(trainer.calc_loss, "__name__", "") == "sum_of_means_calc_loss":
            weights = np.ones(sum(counts))
        else:
            raise ValueError("GradientAlignmentCurve supports ConstantLosses or sum_of_means_calc_loss; "
                             "provide objective-specific weighting before using another regularizer")
        if weights.shape != (sum(counts),) or not np.isfinite(weights).all():
            raise ValueError("Loss weights must match the residual component count and be finite")
        return weights

    def _evaluate(self, trainer):
        model, conditions = trainer.pinn.model, trainer.pinn.conditions
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not parameters:
            raise ValueError("Gradient alignment needs trainable model parameters")
        device = model_device(model)
        resolved = {}
        for name, terms in self.groups.items():
            resolved[name] = []
            for index, components in terms:
                index = index if index >= 0 else len(conditions) + index
                if not 0 <= index < len(conditions):
                    raise ValueError("Gradient group condition index out of range")
                resolved[name].append((index, components))
        indices = sorted({index for terms in resolved.values() for index, _ in terms})
        residuals = {}
        for index in indices:
            condition = conditions[index]
            if index not in self.condition_data:
                self.condition_data[index] = frozen_condition_data(condition, self.n_points, self.seed + index)
            points, values = self.condition_data[index]
            inputs = points.to(device).clone().detach().requires_grad_(True)
            inputs.vals = values.to(device) if values is not None else None
            function = getattr(condition, "gradient_diagnostic_function", condition.function)
            residuals[index] = function(model, inputs)
        counts = [int(condition.output_len) for condition in conditions]
        if any(len(value) != counts[index] for index, value in residuals.items()):
            raise ValueError("Diagnostic and training residual component counts differ")
        weights = self._weights(trainer, counts)
        offsets = np.cumsum([0, *counts])
        raw_vectors, weighted_vectors, losses = [], [], []
        for name, terms in resolved.items():
            pieces, coefficients = [], []
            for index, components in terms:
                selected = range(counts[index]) if components is None else components
                for component in selected:
                    if not 0 <= component < counts[index]:
                        raise ValueError("Gradient group residual index out of range")
                    pieces.append(residuals[index][component].square().mean())
                    coefficients.append(weights[offsets[index] + component])
            if not pieces:
                raise ValueError(f"Gradient group {name} has no residual components")
            raw = torch.stack(pieces).sum()
            weighted = torch.stack([value * weight for value, weight in zip(pieces, coefficients)]).sum()
            vector = flat_gradient(raw, parameters)
            weighted_vector = (vector * coefficients[0] if len(set(coefficients)) == 1
                               else flat_gradient(weighted, parameters))
            raw_vectors.append(vector)
            weighted_vectors.append(weighted_vector)
            losses.append([raw.detach().item(), weighted.detach().item()])
        raw_vectors, weighted_vectors = np.stack(raw_vectors), np.stack(weighted_vectors)
        raw_norms = np.linalg.norm(raw_vectors, axis=1)
        weighted_norms = np.linalg.norm(weighted_vectors, axis=1)
        denominator = weighted_norms[:, None] * weighted_norms[None, :]
        cosines = np.divide(weighted_vectors @ weighted_vectors.T, denominator,
                            out=np.full_like(denominator, np.nan), where=denominator > 0)
        return {"cosines": np.clip(cosines, -1, 1), "raw_norms": raw_norms,
                "weighted_norms": weighted_norms, "losses": np.asarray(losses)}

    def _heatmap(self, snapshot):
        return go.Heatmap(z=snapshot["cosines"], x=list(self.groups), y=list(self.groups),
                         zmin=-1, zmax=1, colorscale="RdBu", colorbar={"title": "Cosine"},
                         hovertemplate="%{y} vs %{x}: %{z:.4f}<extra></extra>")

    def __call__(self, trainer):
        if trainer.current_epoch % self.period:
            return
        with diagnostic_state(trainer.pinn.model, self.seed):
            snapshot = self._evaluate(trainer)
        self.epochs.append(trainer.current_epoch)
        self.metric_history.append(snapshot)
        fig = go.Figure(data=[self._heatmap(snapshot)])
        fig.update_layout(title=f"Weighted gradient alignment — epoch {trainer.current_epoch}")
        fig.update(**self.style)
        add_epoch_slider(fig, [go.Frame(name=str(epoch), data=[self._heatmap(data)],
                                        layout={"title": f"Weighted gradient alignment — epoch {epoch}"})
                               for epoch, data in zip(self.epochs, self.metric_history)], self.epochs)
        self.save_fig(fig, self.save_name)
        norms = go.Figure()
        colors = ("#636EFA", "#EF553B", "#00CC96", "#AB63FA", "#FFA15A", "#19D3F3")
        for group, name in enumerate(self.groups):
            for key, dash in (("raw_norms", "solid"), ("weighted_norms", "dash")):
                norms.add_trace(go.Scatter(x=self.epochs, y=[data[key][group] for data in self.metric_history],
                    name=f"{name}/{key}", mode="lines+markers", legendgroup=name,
                    line={"color": colors[group % len(colors)], "dash": dash}))
        norms.update_layout(title="Gradient group norms on fixed diagnostic samples", xaxis_title="Epoch",
                            yaxis_title="Gradient L2 norm", yaxis_type="log", hovermode="x unified")
        self.save_fig(norms, "gradient_group_norms")
        rows = [[trainer.current_epoch, name, snapshot["raw_norms"][g], snapshot["weighted_norms"][g],
                 *snapshot["losses"][g]] for g, name in enumerate(self.groups)]
        append_csv(self.path / "gradient_group_norms.csv", ["epoch", "group", "raw_norm", "weighted_norm", "raw_loss", "weighted_loss"],
                   rows, len(self.epochs) == 1)
        np.savez_compressed(self.path / "gradient_alignment.npz", epochs=self.epochs, groups=list(self.groups),
                            **{key: np.stack([data[key] for data in self.metric_history]) for key in snapshot})
        if len(self.epochs) == 1:
            torch.save({index: {"points": points, "values": values} for index, (points, values) in self.condition_data.items()},
                       self.path / "gradient_diagnostic_points.pth")


class LossGradientCurve(BaseCallbackWithGrad, BasicCurve):
    """
    Callback для отрисовки L2-нормы градиентов для каждого слоя во время обучения.

    Этот callback вычисляет и визуализирует норму градиентов для всех обучаемых
    параметров модели, что помогает отслеживать проблемы исчезающих или
    взрывающихся градиентов.
    """

    def __init__(
        self,
        save_dir: str,
        period: int,
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        """
        Инициализирует класс для отрисовки кривых градиентов.

        Args:
            save_dir (str): Директория для сохранения графиков.
            period (int): Частота обновления графиков (в эпохах).
            save_mode (Literal["html", "png", "pt", "show"]): Формат для сохранения.
            style (dict, optional): Дополнительные опции для стилизации графиков.
        """
        style = style if style is not None else {}
        default_style = {
            "layout_yaxis_type": "log",
            "layout_title": "Gradient Norms per Layer",
            "layout_xaxis_title": "Epoch",
            "layout_yaxis_title": "Gradient L2 Norm",
        }
        BasicCurve.__init__(
            self,
            save_dir,
            period,
            "loss_grad_curve",
            save_mode=save_mode,
            style=default_style | style,
        )

    def __call__(self, trainer: Trainer, losses) -> None:
        """
        Вызывается в конце каждой эпохи для вычисления и сохранения норм градиентов.

        Args:
            trainer (Trainer): Экземпляр текущего тренера.
        """

        loss_grads = []
        for l in losses:
            grads = torch.autograd.grad(l, trainer.pinn.model.parameters(), retain_graph=True)
            total_norm = 0.0
            for grad in grads:
                if grad is not None:
                    total_norm += grad.norm().pow(2)
            loss_grads.append(torch.sqrt(total_norm).detach().item())
        self.metric_history.append(torch.tensor(loss_grads).cpu())

        if trainer.current_epoch == 0:
            self.init_curve_names(trainer.pinn.conditions)
        elif trainer.current_epoch % self.period == 0:
            loss_arr_tensor = torch.stack(self.metric_history, dim=1)
            loss_arr_tensor = torch.cat(
                (loss_arr_tensor, torch.sum(loss_arr_tensor, dim=0, keepdim=True))
            )
            BasicCurve.draw(
                self,
                loss_arr_tensor,
                self.curve_names,
                np.arange(trainer.current_epoch + 1),
            )


class GradientCurve(BaseCallbackWithGrad, BasicCurve):
    """
    Callback для отрисовки L2-нормы градиентов для каждого слоя во время обучения.

    Этот callback вычисляет и визуализирует норму градиентов для всех обучаемых
    параметров модели, что помогает отслеживать проблемы исчезающих или
    взрывающихся градиентов.
    """

    def __init__(
        self,
        save_dir: str,
        period: int,
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        """
        Инициализирует класс для отрисовки кривых градиентов.

        Args:
            save_dir (str): Директория для сохранения графиков.
            period (int): Частота обновления графиков (в эпохах).
            save_mode (Literal["html", "png", "pt", "show"]): Формат для сохранения.
            style (dict, optional): Дополнительные опции для стилизации графиков.
        """
        style = style if style is not None else {}
        default_style = {
            "layout_yaxis_type": "log",
            "layout_title": "Gradient Norms per Layer",
            "layout_xaxis_title": "Epoch",
            "layout_yaxis_title": "Gradient L2 Norm",
        }
        BasicCurve.__init__(
            self,
            save_dir,
            period,
            "gradient_curve",
            save_mode=save_mode,
            style=default_style | style,
        )

    def __call__(self, trainer: Trainer) -> None:
        """
        Вызывается в конце каждой эпохи для вычисления и сохранения норм градиентов.

        Args:
            trainer (Trainer): Экземпляр текущего тренера.
        """
        # На первой эпохе инициализируем имена кривых по именам параметров модели
        if trainer.current_epoch == 0:
            for name, param in trainer.pinn.model.named_parameters():
                if param.requires_grad:
                    self.curve_names.append(name)
        
        # Собираем нормы градиентов для каждого параметра
        grad_norms = []
        for param in trainer.pinn.model.parameters():
            if param.grad is not None:
                # Отсоединяем градиент от графа вычислений и вычисляем норму
                norm = param.grad.detach().norm()
                grad_norms.append(norm.cpu())
        
        if grad_norms:
            self.metric_history.append(torch.stack(grad_norms))

        # Отрисовываем график каждые `period` эпох
        if trainer.current_epoch % self.period == 0 and trainer.current_epoch != 0:
            # Преобразуем историю в тензор нужной формы [количество_кривых, количество_эпох]
            grad_tensor = torch.stack(self.metric_history, dim=1)
            BasicCurve.draw(
                self,
                grad_tensor,
                self.curve_names,
                np.arange(trainer.current_epoch + 1),
            )


class LearningRateCurve(BaseCallback, BasicCurve):
    """Callback for plotting learning rate changes during training.

    Visualizes the evolution of learning rate over epochs, useful for
    monitoring learning rate schedules and decay.
    """

    def __init__(
        self,
        save_dir: str,
        period: int,
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        """Initialize the learning rate curve plotter.

        Args:
            save_dir (str): Directory for saving plots
            period (int): Plot update frequency in epochs
            save_mode (Literal["html", "png", "pt", "show"]): Output format
            style (dict, optional): Custom plotting style options
        """
        style = style if style is not None else {}
        default_style = {
            "layout_yaxis_type": "log",
            "layout_title": "Learning rate",
            "layout_xaxis_title": "Epoch",
            "layout_yaxis_title": "Learning Rate",
        }
        BasicCurve.__init__(
            self,
            save_dir,
            period,
            "lr_curve",
            save_mode=save_mode,
            style=default_style | style,
        )

    def __call__(self, trainer: Trainer) -> None:
        """Update and plot learning rate curve during training.

        Args:
            trainer (Trainer): Current trainer instance
        """
        self.metric_history.append(trainer.current_lr)
        if trainer.current_epoch % self.period == 0 and trainer.current_epoch != 0:
            BasicCurve.draw(
                self,
                [self.metric_history],
                ["learning rate"],
                np.arange(trainer.current_epoch + 1),
            )


class ErrorCurve(BaseCallback, BasicCurve):
    """Callback for plotting error metrics during training.

    Creates and updates plots showing the evolution of error metrics comparing
    model predictions to known solutions across different outputs and conditions.

    Note:
        The provided solution function must return outputs for all components
        being predicted by the model.
    """

    def __init__(
        self,
        save_dir: str,
        period: int,
        full_solution: Callable[[torch.Tensor], torch.Tensor],
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        """Initialize the error curve plotter.

        Args:
            save_dir (str): Directory for saving plots
            period (int): Plot update frequency in epochs
            full_solution (Callable[[torch.Tensor], torch.Tensor]): Function providing ground truth
            save_mode (Literal["html", "png", "pt", "show"]): Output format
            style (dict, optional): Custom plotting style options
        """
        style = style if style is not None else {}
        default_style = {
            "layout_yaxis_type": "log",
            "layout_title": "Error",
            "layout_xaxis_title": "Epoch",
            "layout_yaxis_title": "Error",
        }
        BasicCurve.__init__(
            self,
            save_dir + "/error_curves",
            period,
            "error_curve",
            save_mode=save_mode,
            style=default_style | style,
        )
        self.solution = full_solution

    def __call__(self, trainer: Trainer):
        """Update and plot error curves during training.

        Args:
            trainer (Trainer): Current trainer instance
        """
        error = []
        for condition in trainer.pinn.conditions:
            points = condition.points
            predicted = trainer.pinn.model(points).detach().cpu()
            exact = self.solution(points).detach().cpu()
            error.append((predicted - exact).abs().mean(dim=0))
        error = torch.concat(error)
        self.metric_history.append(error)

        if trainer.current_epoch == 0:
            for cond in range(len(trainer.pinn.conditions)):
                for out in range(predicted.shape[1]):
                    self.curve_names.append(f"Output {out} on Condition {cond}")
        elif trainer.current_epoch % self.period == 0:
            error_tensor = torch.stack(self.metric_history, dim=1)
            BasicCurve.draw(
                self,
                error_tensor,
                self.curve_names,
                np.arange(trainer.current_epoch + 1),
            )


def norm_error_l2(true, pred):
    return torch.linalg.norm(true - pred, ord=2) / torch.linalg.norm(true, ord=2)


class ExactDataErrorCurve(BaseCallback, BasicCurve):
    """Callback for plotting error metrics during training.

    Creates and updates plots showing the evolution of error metrics comparing
    model predictions to known solutions across different outputs and conditions.

    Note:
        The provided solution function must return outputs for all components
        being predicted by the model.
    """

    def __init__(
        self,
        save_dir: str,
        period: int,
        points,
        exact_vals,
        val_scaler,
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        """Initialize the error curve plotter.

        Args:
            save_dir (str): Directory for saving plots
            period (int): Plot update frequency in epochs
            full_solution (Callable[[torch.Tensor], torch.Tensor]): Function providing ground truth
            save_mode (Literal["html", "png", "pt", "show"]): Output format
            style (dict, optional): Custom plotting style options
        """
        style = style if style is not None else {}
        default_style = {
            "layout_yaxis_type": "log",
            "layout_title": "Error",
            "layout_xaxis_title": "Epoch",
            "layout_yaxis_title": "Error",
        }
        BasicCurve.__init__(
            self,
            save_dir,
            period,
            "exact_error_curve",
            save_mode=save_mode,
            style=default_style | style,
        )
        self.points = points
        self.exact_vals = exact_vals.cpu()
        self.val_scaler = val_scaler
        self.epochs = []

    def __call__(self, trainer: Trainer):
        """Update and plot error curves during training.

        Args:
            trainer (Trainer): Current trainer instance
        """

        if trainer.current_epoch == 0:
            self.curve_names = ["u", "v", "w", "p"]
        
        if trainer.current_epoch % self.period == 0:
            error = []
            predicted = self.val_scaler.inverse_transform(trainer.pinn.model(self.points.cuda())).detach().cpu()
            # error = (predicted - self.exact_vals).abs().mean(dim=0)
            error = torch.tensor([
                norm_error_l2(self.exact_vals[:, 0], predicted[:, 0]),
                norm_error_l2(self.exact_vals[:, 1], predicted[:, 1]),
                norm_error_l2(self.exact_vals[:, 2], predicted[:, 2]),
                norm_error_l2(self.exact_vals[:, 3], predicted[:, 3]),
            ], device="cpu")
            self.metric_history.append(error)
            self.epochs.append(trainer.current_epoch + 1)

            error_tensor = torch.stack(self.metric_history, dim=1)
            BasicCurve.draw(
                self,
                error_tensor,
                self.curve_names,
                np.array(self.epochs),
            )



class MeshErrorCurve(BaseCallback, BasicCurve):
    """A callback that creates and plots error curves during training using predefined mesh points.

    This class calculates the absolute mean error between model predictions and ground truth values
    on a fixed set of mesh points, and visualizes the error progression over training epochs.

    Args:
        save_dir (str): Directory path where the error curve plots will be saved.
        period (int): Number of epochs between plot updates.
        points (torch.Tensor): Input mesh points of shape (num_points, input_dim).
        values (torch.Tensor): Ground truth values at mesh points of shape (num_points, output_dim).
        save_mode (Literal["html", "png", "pt", "show"]): Format for saving plots. Defaults to "html".
        style (dict, optional): Custom styling options for the plots. Defaults to None.

    Attributes:
        points (torch.Tensor): Stored mesh points for error calculation.
        values (torch.Tensor): Stored ground truth values for error calculation.
        curve_names (list): Names of the output components for plotting.
        metric_history (list): History of error values over epochs.
    """

    def __init__(
        self,
        save_dir: str,
        period: int,
        points: torch.Tensor,
        values: torch.Tensor,
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        style = style if style is not None else {}
        default_style = {
            "layout_yaxis_type": "log",
            "layout_title": "Mesh Error",
            "layout_xaxis_title": "Epoch",
            "layout_yaxis_title": "Error",
        }

        BasicCurve.__init__(
            self,
            save_dir + "/error_curves",
            period,
            "mesh_error_curve",
            save_mode,
            default_style | style,
        )
        assert points.shape[0] == values.shape[0]
        self.points = points
        self.values = values

    @classmethod
    def from_file(
        cls,
        save_dir: str,
        period: int,
        file_points: str,
        file_values,
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        """Creates a MeshErrorCurve instance by loading mesh points and values from files.

        Args:
            save_dir (str): Directory path where the error curve plots will be saved.
            period (int): Number of epochs between plot updates.
            file_points (str): Path to CSV file containing mesh points.
            file_values (str): Path to CSV file containing ground truth values.
            save_mode (Literal["html", "png", "pt", "show"]): Format for saving plots. Defaults to "html".
            style (dict, optional): Custom styling options for the plots. Defaults to None.

        Returns:
            MeshErrorCurve: A new instance initialized with the loaded data.
        """
        points = torch.Tensor(
            np.genfromtxt(file_points, delimiter=",", dtype="float32")
        )  # default device
        values = torch.from_numpy(
            np.genfromtxt(file_values, delimiter=",", dtype="float32")
        )  # always CPU
        return cls(save_dir, period, points, values, save_mode, style)

    def __call__(self, trainer: Trainer):
        predicted = trainer.pinn.model(self.points).detach().cpu()
        error = (predicted - self.values).abs().mean(dim=0)
        self.metric_history.append(error)

        if trainer.current_epoch == 0:
            for out in range(predicted.shape[1]):
                self.curve_names.append(f"Output {out}")
        elif trainer.current_epoch % self.period == 0:
            error_tensor = torch.stack(self.metric_history, dim=1)
            BasicCurve.draw(
                self,
                error_tensor,
                self.curve_names,
                np.arange(trainer.current_epoch + 1),
            )


class GridErrorCurve(MeshErrorCurve):
    """A specialized version of MeshErrorCurve that works with grid points and analytical solutions.

    This class extends MeshErrorCurve to work specifically with grid-based points and calculates
    errors using a provided analytical solution function instead of pre-computed values.

    Args:
        save_dir (str): Directory path where the error curve plots will be saved.
        period (int): Number of epochs between plot updates.
        grid (Grid): Grid object containing the evaluation points.
        full_solution (Callable[[torch.Tensor], torch.Tensor]): Function that computes analytical solution
            values for given grid points. Should take input of shape (num_points, input_dim) and return
            tensor of shape (num_points, output_dim).
        save_mode (Literal["html", "png", "pt", "show"]): Format for saving plots. Defaults to "html".
        style (dict, optional): Custom styling options for the plots. Defaults to None.

    Note:
        The analytical solution function must return values of shape (batch_size, output_dim)
        to maintain compatibility with the error calculation process.
    """

    def __init__(
        self,
        save_dir: str,
        period: int,
        grid: Grid,
        full_solution: Callable[[torch.Tensor], torch.Tensor],
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        style = style if style is not None else {}
        default_style = {
            "layout_yaxis_type": "log",
            "layout_title": "Grid Error",
            "layout_xaxis_title": "Epoch",
            "layout_yaxis_title": "Error",
        }

        points = grid.points
        values = full_solution(points).cpu()

        assert len(values.shape) == 2  # values.shape == (bs, output_dim,)
        MeshErrorCurve.__init__(
            self, save_dir, period, points, values, save_mode, default_style | style
        )
        self.save_name = "grid_error_curve"  # override



from multipinn.regularization.pointwise import PointwiseLosses

class GradientNormCurve(BaseCallbackWithGrad, BasicCurve):
    """
    Callback для визуализации нормы градиентов каждой компоненты лосса.
    Позволяет увидеть 'stiffness' (жесткость) различных условий задачи.
    Показывает, какой вклад в обновление весов реально вносит каждое условие.
    """

    def __init__(
        self,
        save_dir: str,
        period: int,
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        style = style if style is not None else {}
        default_style = {
            "layout_yaxis_type": "log",  # Градиенты часто различаются на порядки
            "layout_title": "Gradient Norms (Optimizer Priority)",
            "layout_xaxis_title": "Epoch",
            "layout_yaxis_title": "L2 Norm of Gradients",
        }
        BasicCurve.__init__(
            self,
            save_dir,
            period,
            "gradient_norms",
            save_mode=save_mode,
            style=default_style | style,
        )

    def __call__(self, trainer: Trainer) -> None:
        """
        Вычисляет норму градиентов для каждого условия отдельно.
        ВНИМАНИЕ: Это вычислительно дорогая операция, так как требует 
        несколько проходов backward().
        """
        # Выполняем только если наступил нужный период
        if trainer.current_epoch % self.period != 0:
            return

        # Нам нужны градиенты, поэтому включаем режим обучения
        trainer.pinn.model.train()
        
        # Сохраняем текущее состояние оптимизатора, чтобы не испортить реальный шаг
        trainer.optimizer.zero_grad()
        
        grad_norms = []

        trainable_params = [
            p for p in trainer.pinn.model.parameters() 
            if p.requires_grad
        ]
        
        # 1. Получаем доступ к условиям и модели
        # В PointwiseLosses логика сложная, поэтому мы будем использовать 
        # тот же механизм расчета, что и в pointwise.py, но по частям.
        
        # Если используется PointwiseLosses, нужно учитывать веса моделей
        use_pointwise = isinstance(trainer.calc_loss, PointwiseLosses)
        use_constant = type(trainer.calc_loss).__name__ == "ConstantLosses"
        
        if use_pointwise:
            # Обновляем маски/лямбды если нужно (хотя обычно это делается внутри step)
            # Здесь мы предполагаем, что веса уже обновлены в trainer._train_epoch
            loss_obj = trainer.calc_loss
            # Берем модели для текущего батча (предполагаем batch 0 для визуализации)
            if not loss_obj.models:
                return # Еще не инициализировано
            batch_models = loss_obj.models[0]
            ignored_mask = loss_obj.ignored_mask
        
        # Перебираем все условия
        idx_counter = 0
        current_names = []
        
        for cond_idx, condition in enumerate(trainer.pinn.conditions):
            # Получаем невязки (residuals)
            residuals = condition.get_residual(trainer.pinn.model)
            
            for res_idx, residual in enumerate(residuals):
                name = f"{condition.function.__name__}.{res_idx}"
                current_names.append(name)
                
                # Формируем лосс для ЭТОЙ конкретной компоненты
                loss_component = None
                
                if use_pointwise:
                    # Логика из pointwise.py: __calculate_losses_with_regularization
                    # Если компонент игнорируется - просто квадрат, иначе - через модель весов
                    if ignored_mask is not None and ignored_mask[idx_counter]:
                        loss_component = (residual**2).sum()
                    else:
                        # Используем обученную модель весов
                        w_model = batch_models[idx_counter]
                        # model(residual^2)[0] - как в pointwise.py
                        loss_component = w_model(residual**2)[0]
                else:
                    # Стандартный случай (MSE)
                    loss_component = (residual**2).mean()

                    if use_constant:
                        lambda_val = trainer.calc_loss.lambdas[idx_counter]
                        loss_component = loss_component * lambda_val

                # --- КЛЮЧЕВОЙ МОМЕНТ: Считаем градиент для этой компоненты ---
                # retain_graph=True нужен, так как мы будем делать backward много раз для одного forward
                # Мы берем производные по параметрам модели PINN
                grads = torch.autograd.grad(
                    loss_component, 
                    trainable_params, 
                    retain_graph=True, 
                    create_graph=False,
                    allow_unused=True
                )
                
                # Считаем L2 норму всех градиентов (как один длинный вектор)
                total_norm = 0.0
                for g in grads:
                    if g is not None:
                        total_norm += g.data.norm(2).item() ** 2
                total_norm = total_norm ** 0.5
                
                grad_norms.append(total_norm)
                idx_counter += 1

        # Очищаем графы вычислений
        trainer.optimizer.zero_grad()
        
        # Сохраняем в историю
        self.metric_history.append(torch.tensor(grad_norms))
        
        # Инициализация имен при первом проходе
        if not self.curve_names:
            self.curve_names = current_names

        # Рисуем
        norms_tensor = torch.stack(self.metric_history, dim=1).cpu()
        BasicCurve.draw(
            self,
            norms_tensor,
            self.curve_names,
            np.arange(0, trainer.current_epoch + 1, self.period), # X-axis разрежен
        )
