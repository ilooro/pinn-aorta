from typing import Callable, List, Sequence, Union

import torch

from .graph import InsufficientPointsError


class Condition:
    """Base class for representing Physics-Informed Neural Network (PINN) conditions.

    Handles boundary conditions, initial conditions, and governing equations in PINN models.
    Manages point generation, batching, and residual computation for training.

    Attributes:
        function (Callable): Function that computes residuals
        geometry (Geometry): Geometric domain for the condition
        generator (Generator): Point generator for sampling domain
        points (torch.Tensor): Current set of evaluation points
        batch_size (int): Size of batches for training
        batch_points (torch.Tensor): Current batch of points
        output_len (int): Length of function output

    Example:
        >>> def boundary_condition(model, x):
        ...     return model(x) - exact_solution(x)
        >>> condition = Condition(boundary_condition, domain)
    """

    def __init__(self, function: Callable, geometry: "Geometry") -> None:
        """Initialize a condition.

        Args:
            function (Callable): Function computing residuals, with signature:
                function(model: torch.nn.Module, arg: torch.Tensor) -> List[torch.Tensor]
            geometry (Geometry): Geometric domain where condition applies
        """
        self.function = function
        self.geometry = geometry
        self.generator = None

        # Runtime attributes
        self.points = None
        self.batch_size = None
        self.batch_points = None
        self.output_len = None

    def update_points(self, model=None) -> None:
        """Update evaluation points using the generator.

        Args:
            model (torch.nn.Module, optional): Current model state for adaptive sampling
        """
        self.points = self.generator.generate(self, model)

    def select_batch(self, i: int) -> None:
        """Select batch i from current points.

        Args:
            i (int): Batch index
        """
        first_element = i * self.batch_size
        self.batch_points = self.points[first_element : first_element + self.batch_size].clone().detach().requires_grad_()
        if hasattr(self.points, 'vals') and self.points.vals is not None:
            self.batch_points.vals = self.points.vals[first_element : first_element + self.batch_size].clone().detach()

    def get_residual(self, model) -> List[torch.Tensor]:
        """Compute residuals for current batch.

        Args:
            model (torch.nn.Module): Current model state

        Returns:
            List[torch.Tensor]: List of residual tensors
        """
        return self.function(model, self.batch_points)

    def get_residual_fn(self, model) -> Callable:
        """Create a residual function for arbitrary points.

        Args:
            model (torch.nn.Module): Current model state

        Returns:
            Callable: Function that computes residuals for given points
        """

        def residual(arg):
            return self.function(model, arg)

        return residual

    def set_batching(self, num_batches: int) -> None:
        """Configure batch size based on number of batches.

        Args:
            num_batches (int): Number of batches to create

        Raises:
            AssertionError: If points cannot be evenly divided into batches
        """
        assert (
            self.generator.n_points % num_batches == 0
        ), "Points must divide evenly into batches"
        self.batch_size = self.generator.n_points // num_batches

    def init_output_len(self, model) -> None:
        """Initialize output length by evaluating function at domain center.
           For graph_diff one point is not enough. In this case we generate more different points.
        Args:
            model (torch.nn.Module): Current model state
        """
        try:
            arg_point = (
                torch.tensor(self.geometry.bbox[0] + self.geometry.bbox[1]) * 0.5
            )
            arg_point = arg_point.reshape(1, -1).requires_grad_()
            arg_point.vals = torch.zeros((arg_point.shape[0], 4)).requires_grad_()
            self.output_len = len(self.get_residual_fn(model)(arg_point))

            # arg_point = self.geometry.points[0].clone().detach().reshape(1, -1).requires_grad_()
            # if self.geometry.values is not None:
            #     arg_point.vals = self.geometry.values[0].clone().detach().reshape(1, -1).requires_grad_()
            # self.output_len = len(self.get_residual_fn(model)(arg_point))
        except InsufficientPointsError as e:
            arg_point = torch.tensor(
                self.geometry.random_points(e.minimum), requires_grad=True
            )
            self.output_len = len(self.get_residual_fn(model)(arg_point))




class ConditionExtra(Condition):
    def __init__(
        self,
        function: Callable,
        geometry: "Geometry",
        extra_fns: List[Union[str, Callable]],
    ):
        """
        function.__call__(arg: torch.Tensor, data: tuple, model: torch.Model)
        """
        super().__init__(function, geometry)
        if "normals" in extra_fns:  # the only exception where type is str
            assert hasattr(geometry, "boundary_normal")
            extra_fns[
                extra_fns.index("normals")
            ] = ConditionExtra.generator_for_normals(geometry)

        self.data_gen = lambda points: tuple(fn(points) for fn in extra_fns)
        self.data = None
        self.batch_data = None

    @staticmethod
    def generator_for_normals(geometry):
        return lambda points: torch.tensor(
            geometry.boundary_normal(points.detach().cpu().numpy())
        )

    def update_points(self, model=None) -> None:
        self.points = self.generator.generate(self, model)
        self.data = self.data_gen(self.points)

    def select_batch(self, i: int) -> None:
        first_element = i * self.batch_size
        self.batch_points = self.points[first_element : first_element + self.batch_size]
        self.batch_data = self.data[first_element : first_element + self.batch_size]

    def get_residual(self, model):
        return self.function(model, self.batch_points, self.batch_data)

    def get_residual_fn(self, model):
        def residual(arg):
            return self.function(model, arg, self.data_gen(arg))

        return residual


class ConditionStatic(Condition):
    """
    other possible names: ConditionFixed, ConditionWithKnownData
    """

    def __init__(
        self,
        function: Callable,
        points: torch.Tensor,
        values: torch.Tensor,
    ):
        from ..geometry import Hypercube

        geometry = Hypercube(
            torch.min(points, dim=0).values.detach().cpu().numpy(),
            torch.max(points, dim=0).values.detach().cpu().numpy(),
        )
        super().__init__(function, geometry)

        self.points = points
        self.values = values
        self.batch_values = None

    def update_points(self, model=None) -> None:
        n = len(self.points)
        p = torch.randperm(n)
        self.points = self.points[p]
        self.values = self.values[p]

    def select_batch(self, i: int) -> None:
        first_element = i * self.batch_size
        self.batch_points = self.points[first_element : first_element + self.batch_size].clone().detach().requires_grad_(True)
        self.batch_values = self.values[first_element : first_element + self.batch_size].clone().detach()

    def get_residual(self, model) -> List[torch.Tensor]:
        return self.function(model, self.batch_points, self.batch_values)

    def get_residual_fn(self, model) -> Callable:
        raise NotImplementedError(
            "get_residual_fn is not applicable for ConditionStatic as it works with a fixed set of points."
        )

    def set_batching(self, num_batches: int) -> None:
        self.batch_size = len(self.points) // num_batches

    def init_output_len(self, model) -> None:
        """Initialize output length by evaluating function at point[0].

        Args:
            model (torch.nn.Module): Current model state
        """
        arg_point = self.points[0].detach()
        arg_point = arg_point.reshape(1, -1).requires_grad_()
        value = self.values[0:1].detach()
        self.output_len = len(self.function(model, arg_point, value))
