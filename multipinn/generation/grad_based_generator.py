from .generator import Condition, Generator


class GradBasedGenerator(Generator):
    """Move points alongside the gradient, to increase loss.
    Do not use it for Shells!

    This generator uses gradient information to move points in the direction that increases
    the loss function. It periodically resets points using the parent Generator class to
    prevent points from getting stuck in local maxima.

    Args:
        n_points (int): Number of points to generate
        sampler (str, optional): Type of sampling method. Defaults to "pseudo"
        reset_every_n_updates (int, optional): Number of updates before resetting points. Defaults to 100
        anti_lr (float, optional): Learning rate for gradient-based movement. Defaults to 1
    """

    def __init__(
        self, n_points, sampler="pseudo", reset_every_n_updates=100, anti_lr=1
    ):
        """Initialize the GradBasedGenerator.

        Args:
            n_points (int): Number of points to generate
            sampler (str, optional): Type of sampling method. Defaults to "pseudo"
            reset_every_n_updates (int, optional): Number of updates before resetting points. Defaults to 100
            anti_lr (float, optional): Learning rate for gradient-based movement. Defaults to 1

        Raises:
            ValueError: If reset_every_n_updates is less than 2
        """
        assert reset_every_n_updates >= 2, ValueError("Use normal Generator instead")
        super().__init__(n_points, sampler)
        self.reset_every_n_updates = reset_every_n_updates
        self.counter = 0
        self.anti_lr = anti_lr

    def generate(self, condition: Condition, model):
        """Generate points using gradient information.

        This method either generates new points using the parent Generator class or
        moves existing points in the direction of their gradients to increase the loss.

        Args:
            condition (Condition): The condition object containing points and geometry
            model: The model used for generating points

        Returns:
            torch.Tensor: Generated points with gradients enabled
        """
        self.counter -= 1
        if self.counter < 0:
            self.counter = self.reset_every_n_updates - 1
            return super().generate(condition, model)
        else:
            new_points = (
                condition.points + condition.points.grad * self.anti_lr
            ).detach()
            outside = ~condition.geometry.inside(new_points.cpu().numpy())
            new_points[outside] = condition.points[outside].detach()
            return new_points.requires_grad_()
