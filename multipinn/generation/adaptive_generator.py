import numpy as np
import torch

from .generator import Condition, Generator


class AdaptiveGenerator(Generator):
    def __init__(self, n_points, chose_fn, sampler="pseudo", density_num=None):
        super().__init__(n_points, sampler)
        self.chose_fn = chose_fn
        density_num = density_num if density_num is not None else n_points * 8
        self.density_generator = Generator(density_num, sampler)

    def generate(self, condition: Condition, model):
        if condition.points is None:
            return super().generate(condition, model)
        return self.generate_chosen_points(
            condition, model, self.n_points
        ).requires_grad_()

    def generate_chosen_points(self, condition, model, n):
        density_points = self.density_generator.generate(condition, model)
        error = calc_error_field(density_points, condition, model)
        chosen_points_id = self.chose_fn(error, n)
        chosen_points = density_points[chosen_points_id]
        return chosen_points.detach()


class RAD(AdaptiveGenerator):
    """Samples points according error probability. Fullly updates training set."""

    def __init__(
        self, n_points, sampler="pseudo", density_num=None, power_coeff=3, add_coeff=1
    ):
        def chose_fn(errors, points_num):
            return sample_from_density(errors, points_num, power_coeff, add_coeff)

        super().__init__(n_points, chose_fn, sampler, density_num)


class RAG(AdaptiveGenerator):
    """Samples points with the biggest error during every update step. Fullly updates training set."""

    def __init__(self, n_points, sampler="pseudo", density_num=None):
        super().__init__(n_points, sample_max_error, sampler, density_num)


class RAR(AdaptiveGenerator):
    def __init__(
        self, n_points, chose_fn, sampler="pseudo", density_num=None, roll_points=None
    ):
        density_num = density_num if density_num is not None else n_points
        super().__init__(n_points, chose_fn, sampler, density_num)
        self.roll_points = roll_points if roll_points is not None else n_points // 32

    def generate(self, condition: Condition, model):
        if condition.points is None:
            return Generator.generate(self, condition, model)
        chosen_points = self.generate_chosen_points(condition, model, self.roll_points)
        points = torch.cat(
            [condition.points[self.roll_points :], chosen_points], dim=0
        ).detach()
        return points.requires_grad_()


class RAR_D(RAR):
    """Samples points uniformly at the begining, then adds some points
    according to the error probability during every update step.
    """

    def __init__(
        self,
        n_points,
        sampler="pseudo",
        density_num=None,
        roll_points=None,
        power_coeff=3,
        add_coeff=1,
    ):
        def chose_fn(errors, points_num):
            return sample_from_density(errors, points_num, power_coeff, add_coeff)

        super().__init__(n_points, chose_fn, sampler, density_num, roll_points)


class RAR_G(RAR):
    """Samples points uniformly at the begining, then adds some points
    with the biggest error during every update step.
    """

    def __init__(self, n_points, sampler="pseudo", density_num=None, roll_points=None):
        super().__init__(n_points, sample_max_error, sampler, density_num, roll_points)


def calc_error_field(points, condition, model):
    residuals = condition.get_residual_fn(model)(points)
    residual = torch.stack(residuals, dim=1).abs().sum(dim=1)
    return residual.cpu().detach().numpy()


def sample_from_density(errors, points_num, power_coeff, add_coeff):
    err_eq = (
        np.power(errors, power_coeff) / np.mean(np.power(errors, power_coeff))
        + add_coeff
    )
    err_eq_norm = err_eq / np.sum(err_eq)
    return np.random.choice(
        a=err_eq_norm.shape[0], size=points_num, replace=False, p=err_eq_norm
    )


def sample_max_error(error, points_num):
    return np.argpartition(error, -points_num)[-points_num:]
