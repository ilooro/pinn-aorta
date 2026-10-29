import torch

from .basic import BasicLosses


class GradientLosses(BasicLosses):
    """
    Class with regularization UNDERSTANDING AND MITIGATING GRADIENT FLOW PATHOLOGIES IN PHYSICS-INFORMED NEURAL NETWORKS
    github authors https://github.com/PredictiveIntelligenceLab/GradientPathologiesPINNs/tree/master

    Args:
        alpha (float): hyperparametr, authors recommended value = 0.9.
    """

    def __init__(self, alpha: float = 0.9):
        super().__init__()
        self.lambda_regularization = None
        self.alpha = alpha

    """
    Calculate regularization param and return losses multiply on it.
    Requirement: First loss must relate to inner area.
    """

    def __call__(self, trainer):
        losses = trainer.pinn.calculate_mean_losses()
        losses_true = losses.copy()
        if len(trainer.pinn.conditions) != len(losses):
            raise Exception("Regularization does not supported system ODE")

        if self.lambda_regularization is None:
            self.lambda_regularization = torch.ones((len(losses) - 1))
        losses[0].backward(retain_graph=True)
        grad_of_params = []
        for parameter in trainer.pinn.model.parameters():
            if parameter.grad is not None:
                grad_of_params.append(torch.max(torch.abs(parameter.grad)))
        max_f = max(grad_of_params)
        trainer.optimizer.zero_grad()

        for ind, los in enumerate(losses[1:]):
            los.backward(retain_graph=True)
            grad_of_params = []
            for parameter in trainer.pinn.model.parameters():
                if parameter.grad is not None:
                    grad_of_params.append(torch.abs(parameter.grad).mean())
            regularization = max_f / torch.tensor(grad_of_params).mean()
            trainer.optimizer.zero_grad()
            regularization = (1 - self.alpha) * self.lambda_regularization[
                ind
            ] + self.alpha * regularization
            losses[ind + 1] = los * regularization
            self.lambda_regularization[ind] = regularization
        return (
            torch.sum(torch.stack(losses, dim=0)),
            torch.stack(losses_true, dim=0).detach(),
        )

class SystemGradientLosses(BasicLosses):
    """
    Class with regularization from "UNDERSTANDING AND MITIGATING GRADIENT FLOW PATHOLOGIES
    IN PHYSICS-INFORMED NEURAL NETWORKS"
    (https://github.com/PredictiveIntelligenceLab/GradientPathologiesPINNs)

    This version is modified to support systems of differential equations and
    includes multiple numerical stability fixes.

    Args:
        alpha (float): Hyperparameter for the exponential moving average.
                       Authors recommended value = 0.9.
        epsilon (float): Small value for numerical stability to prevent division by zero.
        max_f_clip (float): Maximum value to clip the PDE gradient statistic (max_f).
                            Prevents 'inf' if PDE loss is 'inf'.
        lambda_max_clip (float): Maximum value to clip the final regularization weight.
                                 Prevents weights from exploding to e.g., 1e20.
    """

    def __init__(
        self,
        alpha: float = 0.9,
        epsilon: float = 1e-10,
        max_f_clip: float = 1e3,
        lambda_max_clip: float = 1e3,
    ):
        super().__init__()
        self.lambda_regularization = None
        self.alpha = alpha
        self.epsilon = epsilon
        self.max_f_clip = max_f_clip
        self.lambda_max_clip = lambda_max_clip

    def __call__(self, trainer):
        """
        Calculates and applies adaptive weights to balance loss gradients.

        **CRITICAL REQUIREMENT:**
        The PDE/Inner Area condition MUST be the last in your list (conditions[-1]).
        """
        conditions = trainer.pinn.conditions
        model = trainer.pinn.model

        last_layer_params = list(model.parameters())[-2:]

        # --- 1. Calculate all mean losses, grouped by condition ---
        all_losses_grouped = []
        for cond in conditions:
            residuals = cond.get_residual_fn(model)(cond.batch_points)
            # Check for nan/inf in residuals
            if not all(torch.isfinite(r).all() for r in residuals):
                print(f"WARNING: Non-finite values (nan/inf) detected in residuals from condition {cond.function.__name__}.")
                # Return a nan loss to propagate the error, but log it.
                nan_loss = torch.tensor(
                    float("nan"), device=model.parameters().__next__().device
                )
                nan_losses_flat = torch.tensor([float("nan")], device=nan_loss.device)
                return nan_loss, nan_losses_flat

            losses = [torch.mean(r**2) for r in residuals]
            all_losses_grouped.append(losses)

        losses_true_flat = torch.stack(
            [l.detach() for group in all_losses_grouped for l in group]
        )
        if self.lambda_regularization is None:
            self.lambda_regularization = torch.ones(
                len(conditions) - 1, device=model.parameters().__next__().device
            ).requires_grad_(False)
        if trainer.current_batch == 0:
            # --- 2. Get PDE loss (ASSUMES condition[-1] is PDE) ---
            pde_losses = all_losses_grouped[-1]
            pde_total_loss = torch.sum(torch.stack(pde_losses))

            # --- 3. Get max gradient statistic from the total PDE loss ---
            pde_grads = torch.autograd.grad(
                pde_total_loss, last_layer_params, 
                retain_graph=True, allow_unused=True
            )
            
            grad_of_params_pde = [torch.max(torch.abs(g)) for g in pde_grads if g is not None]

            if not grad_of_params_pde:
                max_f = torch.tensor(1.0, device=pde_total_loss.device)
            else:
                max_f = torch.max(torch.stack(grad_of_params_pde))

            # --- STABILITY FIX 1 ---
            # Clip max_f to prevent it from being inf (if pde_total_loss was inf)
            max_f = torch.clamp(max_f, max=self.max_f_clip)
            max_f = torch.clamp(max_f, min=1e-3)
            if not torch.isfinite(max_f):
                max_f = torch.tensor(1.0, device=pde_total_loss.device) # Fallback

            # --- 4. Initialize lambdas for other conditions ---
            other_conditions_losses = all_losses_grouped[:-1]

            # --- 5. Loop over other conditions, calculate weights, and apply ---
            final_loss_components = pde_losses.copy()
            new_lambdas = [] # Создаем пустой список для новых весов

            for ind, cond_losses in enumerate(other_conditions_losses):
                cond_total_loss = torch.sum(torch.stack(cond_losses))

                cond_grads = torch.autograd.grad(
                    cond_total_loss, last_layer_params, 
                    retain_graph=True, allow_unused=True
                )
                grad_of_params_cond = [torch.abs(g).mean() for g in cond_grads if g is not None]

                if not grad_of_params_cond:
                    mean_g = torch.tensor(0.0, device=cond_total_loss.device)
                else:
                    mean_g = torch.mean(torch.stack(grad_of_params_cond))
                    if not torch.isfinite(mean_g):
                        mean_g = torch.tensor(0.0, device=cond_total_loss.device) # Fallback

                # --- STABILITY FIX 2 (from v2) ---
                # Add epsilon to the denominator
                regularization = max_f / (mean_g + self.epsilon)
                
                # Apply exponential moving average
                regularization = (
                    self.alpha * self.lambda_regularization[ind]
                    + (1 - self.alpha) * regularization
                )

                # --- STABILITY FIX 3 ---
                # Clip the final lambda to prevent it from exploding
                new_lambda = torch.clamp(regularization, max=self.lambda_max_clip).detach()
                new_lambdas.append(new_lambda)

            self.lambda_regularization = torch.stack(new_lambdas).requires_grad_(False)


        final_loss_components = all_losses_grouped[-1].copy() # PDE losses без веса
        for ind, cond_losses in enumerate(all_losses_grouped[:-1]):
            for los in cond_losses:
                final_loss_components.append(los * self.lambda_regularization[ind])


        # --- 6. Sum final weighted losses for the optimizer ---
        total_loss = torch.sum(torch.stack(final_loss_components))
        
        if not torch.isfinite(total_loss):
             print(f"WARNING: Total loss is {total_loss} at epoch {trainer.current_epoch}. Returning nan to stop.")
             # This is a last resort. The problem is likely exploding weights.
             nan_loss = torch.tensor(
                 float("nan"), device=total_loss.device
             )
             return nan_loss, losses_true_flat


        return total_loss, losses_true_flat