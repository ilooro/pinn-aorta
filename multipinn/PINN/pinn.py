from typing import List

import torch

from multipinn.condition.condition import Condition


class PINN:
    def __init__(
        self,
        model: torch.nn.Module,
        conditions: List[Condition],
    ) -> None:
        """Initialize a Physics-Informed Neural Network (PINN).

        Args:
            model (torch.nn.Module): Neural network model to be used as the function approximator
            conditions (List[Condition]): List of physical conditions (equations, boundary conditions, etc.)
                that the network needs to satisfy

        The PINN class manages the interaction between the neural network and the physical conditions,
        handling loss calculations and data updates during training.
        """
        self.model = model
        self.conditions = conditions

        self.model.eval()
        for cond in self.conditions:
            cond.init_output_len(self.model)

    def update_points(self) -> None:
        """Update training points for all conditions.

        Generates new training points for each condition and updates their values.
        This is typically called periodically during training to sample new points
        from the domain.
        """
        for cond in self.conditions:
            cond.update_points(model=self.model)

    def select_batch(self, i) -> None:
        """Select the i-th batch of points for all conditions.

        Args:
            i (int): Batch index to select
        """
        for cond in self.conditions:
            cond.select_batch(i)

    def condition_loss(self, cond: Condition) -> List[torch.Tensor]:
        """Calculate squared residuals for a given condition.

        Args:
            cond (Condition): Physical condition to evaluate

        Returns:
            List[torch.Tensor]: List of squared residuals for each component of the condition
        """
        return [r**2 for r in cond.get_residual(self.model)]

    def condition_mean_losses_on_points(
        self, cond: Condition, points: torch.Tensor
    ) -> List[torch.Tensor]:
        """Calculate mean squared residuals on given points for a given condition.

        Args:
            cond (Condition): Physical condition to evaluate
            points (torch.Tensor): Points at which to evaluate the residuals

        Returns:
            List[torch.Tensor]: Mean squared residuals for each component of the condition
        """
        residual_fn = cond.get_residual_fn(self.model)
        list_of_residuals = residual_fn(points)
        losses = [torch.mean(r**2) for r in list_of_residuals]
        return losses

    def all_losses(self) -> List[torch.Tensor]:
        """Calculate mean squared residuals for all conditions.

        Returns:
            List[torch.Tensor]: Mean squared residuals for all conditions
        """
        losses = []
        for cond in self.conditions:
            losses += self.condition_loss(cond)
        return losses

    @staticmethod
    def count_loss(losses: List[torch.Tensor]):
        return [len(x) for x in losses]

    @staticmethod
    def sum_loss(losses: List[torch.Tensor]):
        return [torch.sum(x) for x in losses]

    @staticmethod
    def mean_loss(losses: List[torch.Tensor]):
        return [torch.mean(x) for x in losses]

    @staticmethod
    def mean_loss_div(sum_losses, counts):
        return [s / c for s, c in zip(sum_losses, counts)]

    def calculate_sums_and_counts(self):
        """Calculate sums and counts of losses for all conditions.

        Returns:
            Tuple[List[torch.Tensor], List[int]]: Sums and counts of losses for all conditions
        """
        losses = self.all_losses()
        sum_losses = self.sum_loss(losses)
        counts = self.count_loss(losses)
        return sum_losses, counts

    def calculate_total_mean_loss_and_mean_losses(self):
        """Calculate total mean loss and mean losses for each condition.

        Returns:
            Tuple[torch.Tensor, List[torch.Tensor]]: Total mean loss and mean losses for each condition
        """
        sum_losses, counts = self.calculate_sums_and_counts()
        total_mean = torch.sum(torch.stack(sum_losses)) / sum(counts)
        mean_losses = self.mean_loss_div(sum_losses, counts)
        return total_mean, mean_losses

    def calculate_mean_losses_and_counts(self):
        """Calculate mean losses and counts for each condition.

        Returns:
            Tuple[List[torch.Tensor], List[int]]: Mean losses for each condition and counts for each condition
        """
        losses = self.all_losses()
        mean_losses = self.mean_loss(losses)
        counts = self.count_loss(losses)
        return mean_losses, counts

    def calculate_mean_losses(self) -> List[torch.Tensor]:
        """Calculate mean losses for each condition.

        Returns:
            List[torch.Tensor]: Mean losses for each condition
        """
        losses = self.all_losses()
        mean_losses = self.mean_loss(losses)
        return mean_losses
