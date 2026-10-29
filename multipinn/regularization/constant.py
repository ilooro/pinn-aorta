from typing import List

import torch

from .basic import BasicLosses


class ConstantLosses(BasicLosses):
    """
    Class with regularization with constant lambdas.

    Args:
        lambdas (List[float]): constant lambdas.
    """

    def __init__(self, lambdas=List[float]):
        super().__init__()
        self.lambdas = lambdas

    """
    Multiply losses on constant lambdas and return new losses.
    Requirement: First loss must relate to inner area.
    """

    def __call__(self, trainer):
        losses = trainer.pinn.calculate_mean_losses()
        losses_true = losses.copy()
        if len(losses) != len(self.lambdas):
            raise Exception(
                f"The number of lambdas(number = {len(self.lambdas)}) does not match the number of losses(number = {len(losses)})"
            )
        for ind, los in enumerate(losses):
            losses[ind] = los * self.lambdas[ind]
        
        # data_coef = 0.01
        # if trainer.current_epoch > 1_000:
        #     data_coef = max(0.0001, data_coef - (data_coef - 0.0001) / trainer.num_epochs * trainer.current_epoch)
        # # data_coef = 0.5 * (1 + math.cos(math.pi * trainer.current_epoch / 30000))
        # # data_coef = torch.exp(torch.tensor(-0.0001 * trainer.current_epoch)).item()
        # losses[-5] *= data_coef
        # losses[-6] *= data_coef
        # losses[-7] *= data_coef
        # losses[-8] *= data_coef
        # print(f"{trainer.current_epoch}: data_coef {data_coef}")

        # pde_coef = min(1, trainer.current_epoch / trainer.warmup_iters)
        # losses[-1] *= pde_coef
        # losses[-2] *= pde_coef
        # losses[-3] *= pde_coef
        # losses[-4] *= pde_coef
        # print(f"{trainer.current_epoch}: pde_coef {pde_coef}")


        losses = torch.stack(losses)
        total_loss = torch.sum(losses)
        return total_loss, torch.stack(losses_true)
