import torch
import torch.nn as nn

from .basic import BasicLosses


class AdaptiveWeightSum(nn.Module):
    def __init__(
        self,
        initial_weights,
        lr: float = 1e-3,
    ):
        super().__init__()
        self.lr = lr
        self.weight = torch.Tensor(initial_weights).detach()
        self.train_weight = torch.log(self.weight).requires_grad_()
        self.optimizer = torch.optim.Adam(
            params=(self.train_weight,), lr=self.lr, maximize=True, weight_decay=1e-6
        )

    def forward(self, x: torch.Tensor):
        self.__update_weight()
        return self.__weight_sum(x)

    def __weight_sum(self, x: torch.Tensor):
        self.weight = torch.softmax(self.train_weight, dim=0)
        return torch.sum(x * self.weight)

    def __update_weight(self):
        self.optimizer.step()
        self.optimizer.zero_grad()


class AdaptiveConditionsLosses(BasicLosses):
    """
    Implements adaptive loss weighting for multiple loss terms in PINN training.

    This class automatically adjusts the weights of different loss components during training
    using a gradient-based optimization approach. The weights are learned by maximizing
    the weighted sum of losses, encouraging balanced training across different conditions.

    Args:
        lr (float, optional): Learning rate for the weight optimizer. Defaults to 1e-3.

    Attributes:
        lr (float): Learning rate for the weight optimizer
        optimizer (torch.optim.Optimizer): Optimizer for training the weights
        adaptive_cond (AdaptiveWeightSum): Class that store train_weight and use them
    """

    def __init__(
        self,
        lr: float = 1e-3,
    ):
        super().__init__()
        self.lr = lr
        self.adaptive_cond = None

    def __call__(self, trainer: "Trainer"):
        if self.adaptive_cond is None:
            return self.__first_launch(trainer)
        return self.__calc_losses(trainer)

    def __calc_losses(self, trainer: "Trainer"):
        mean_losses = trainer.pinn.calculate_mean_losses()
        return self.weight_sum(mean_losses)

    def __first_launch(self, trainer: "Trainer"):
        mean_losses, counts = trainer.pinn.calculate_mean_losses_and_counts()
        self.adaptive_cond = AdaptiveWeightSum(counts, self.lr)
        return self.weight_sum(mean_losses)

    def weight_sum(self, mean_losses):
        total_loss = self.adaptive_cond(torch.stack(mean_losses))
        return total_loss, torch.stack(mean_losses).detach()


class AdaptiveConditionsAndPointsLosses(AdaptiveConditionsLosses):
    def __init__(
        self,
        lr: float = 1e-3,
    ):
        super().__init__(lr)
        self.adaptive_points = tuple()

    def __call__(self, trainer: "Trainer"):
        if trainer.current_epoch % trainer.update_grid_every == 0:
            return self.__first_launch(trainer)
        return self.__calc_losses(trainer)

    def __calc_losses(self, trainer: "Trainer"):
        losses = trainer.pinn.all_losses()
        return self.__weight_points(losses)

    def __first_launch(self, trainer: "Trainer"):
        losses = trainer.pinn.all_losses()
        self.adaptive_points = tuple(
            AdaptiveWeightSum(torch.ones_like(c), self.lr) for c in losses
        )
        if self.adaptive_cond is None:
            counts = trainer.pinn.count_loss(losses)
            self.adaptive_cond = AdaptiveWeightSum(counts, self.lr)
        return self.__weight_points(losses)

    def __weight_points(self, losses):
        mean_losses = [self.adaptive_points[i](loss) for i, loss in enumerate(losses)]
        return self.weight_sum(mean_losses)
