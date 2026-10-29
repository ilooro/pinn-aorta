from typing import Callable, List, Sequence, Union

import torch

from multipinn.condition import Condition, ConditionStatic


def model_params_count(model: torch.nn.Module, trainable_only: bool = False) -> int:
    return sum(
        p.numel() for p in model.parameters() if p.requires_grad or not trainable_only
    )


def total_number_of_points_in_conditions(conditions: List[Condition]):
    count = 0
    for cond in conditions:
        if isinstance(cond, ConditionStatic):
            count += len(cond.points)
        else:
            assert cond.generator is not None, "Generator is not assigned"
            count += cond.generator.n_points
    return count
