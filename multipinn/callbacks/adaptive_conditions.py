import gc
from typing import Callable, List, Literal, Sequence, Union

import numpy as np
import plotly.graph_objects as go
import torch

from ..trainer import Trainer
from .base_callback import BaseCallback, BaseCallbackWithGrad
from .curve import BasicCurve
from .grid import Grid, GridWithGrad
from .points import BaseColorScatter


class AdaptiveConditionsWeightCurve(BaseCallback, BasicCurve):
    def __init__(
        self,
        save_dir: str,
        period: int,
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        style = style if style is not None else {}
        default_style = {
            "layout_yaxis_type": "linear",
            "layout_title": "Conditions weights",
            "layout_xaxis_title": "Epoch",
            "layout_yaxis_title": "Weight",
        }
        BasicCurve.__init__(
            self,
            save_dir + "/adaptive_conditions_weight_curve",
            period,
            "adaptive_conditions_weight_curve",
            save_mode=save_mode,
            style=default_style | style,
        )

    def __call__(self, trainer: Trainer):
        """Update and plot error curves during training.

        Args:
            trainer (Trainer): Current trainer instance
        """
        self.metric_history.append(
            trainer.calc_loss.adaptive_cond.weight.detach().cpu()
        )

        if trainer.current_epoch == 0:
            for i in range(len(trainer.pinn.conditions)):
                for eq in range(trainer.pinn.conditions[i].output_len):
                    self.curve_names.append(f"Condition {i}.{eq}")
        elif trainer.current_epoch % self.period == 0:
            metric_tensor = torch.stack(self.metric_history, dim=1)
            BasicCurve.draw(
                self,
                metric_tensor.numpy(),
                self.curve_names,
                np.arange(trainer.current_epoch + 1),
            )


class SystemGradientWeightCurve(BaseCallback, BasicCurve):
    def __init__(
        self,
        save_dir: str,
        period: int,
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        style = style if style is not None else {}
        default_style = {
            "layout_yaxis_type": "linear",
            "layout_title": "Conditions weights",
            "layout_xaxis_title": "Epoch",
            "layout_yaxis_title": "Weight",
        }
        BasicCurve.__init__(
            self,
            save_dir,
            period,
            "system_gradient_weight_curve",
            save_mode=save_mode,
            style=default_style | style,
        )

    def __call__(self, trainer: Trainer):
        """Update and plot error curves during training.

        Args:
            trainer (Trainer): Current trainer instance
        """

        current_weights = trainer.calc_loss.lambda_regularization

        if current_weights is None:
            return
        
        all_weights = torch.cat([current_weights, torch.tensor([1.0], device=current_weights.device)]).detach().cpu()
        self.metric_history.append(all_weights)

        if trainer.current_epoch == 0:
            for i in range(len(trainer.pinn.conditions)):
                cond_name = trainer.pinn.conditions[i].function.__name__
                self.curve_names.append(f"Cond {i}: {cond_name}")

        elif trainer.current_epoch % self.period == 0:
            metric_tensor = torch.stack(self.metric_history, dim=1)
            BasicCurve.draw(
                self,
                metric_tensor.numpy(),
                self.curve_names,
                np.arange(trainer.current_epoch + 1),
            )


class AdaptivePointsImpactScatter(BaseColorScatter):
    def __init__(
        self,
        save_dir: str,
        period: int = 500,
        save_mode: Literal["html", "png", "pt", "show"] = "html",
        style: dict = None,
    ):
        super().__init__(
            save_dir + "/points_impact_plot",
            period,
            save_mode,
            style,
        )

    def __call__(self, trainer: Trainer):
        if trainer.current_epoch % self.period == 0:
            points = []
            impact = []
            index = 0
            for cond in trainer.pinn.conditions:
                cond_point_weight = []
                for eq in range(cond.output_len):
                    eq_weight = trainer.calc_loss.adaptive_cond.weight[index].detach()
                    eq_point_weight = trainer.calc_loss.adaptive_points[
                        index
                    ].weight.detach()
                    cond_point_weight.append(eq_weight * eq_point_weight)
                    index += 1
                impact.append(torch.sum(torch.stack(cond_point_weight), dim=0))
                points.append(cond.points)
            points = torch.concatenate(points)
            impact = torch.concatenate(impact)
            self.draw(
                points.detach().cpu().numpy(),
                impact.cpu().numpy(),
                "point impact",
                f"{trainer.current_epoch}_points_impact",
            )
