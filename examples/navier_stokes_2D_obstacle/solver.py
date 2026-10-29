import numpy as np
import torch
from torch.optim.lr_scheduler import CyclicLR

from examples.navier_stokes_2D_obstacle.problem import (
    navier_stokes_equation_with_obstacle,
)
from multipinn import *

set_device_and_seed(42)

conditions, input_dim, output_dim = navier_stokes_equation_with_obstacle()
model = FNN(input_dim, output_dim, [64, 128, 256, 128, 64])

n_points = 1024 * 16
num_epochs = 1000 * 20
Generator(n_points // 8, "Hammersley").use_for(conditions)
Generator(n_points, "Hammersley").use_for(conditions[0])

pinn = PINN(model=model, conditions=conditions)
optimizer = torch.optim.Adam(model.parameters())
scheduler = CyclicLR(
    optimizer,
    base_lr=1e-6,
    max_lr=1e-3,
    step_size_up=500,
    step_size_down=None,
    mode="exp_range",
    cycle_momentum=False,
    gamma=0.9998,
)
# scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.9999)

save_dir = "my_output"
grid_big = Grid.from_pinn(pinn, 80001)
grid = Grid.from_pinn(pinn, 1001)
font_style = {"layout_font": dict(family="Times new roman", size=24)}
curve_style = {"layout_xaxis_range": [0, num_epochs]} | font_style
heatmap_style = {
    "data_0_zmin": None,
    "data_0_zmax": None,
    "data_0_colorscale": "Jet",
} | font_style
gen_range_style = lambda cond: {
    "layout_xaxis_range": [cond.geometry.bbox[0][0], cond.geometry.bbox[1][0]],
    "layout_yaxis_range": [cond.geometry.bbox[0][1], cond.geometry.bbox[1][1]],
}
point_style = {
    "data_0_marker_cmin": -0.25,
    "data_0_marker_cmax": 1.25,
    "data_0_marker_size": 6,
} | font_style

callbacks = [
    TqdmBar("Epoch {epoch} lr={lr:.2e} Loss={loss_eq} Total={total_loss:.2e}"),
    LearningRateCurve(save_dir, 1000, style={"layout_yaxis_type": "linear"}),
    LossCurve(save_dir, 1000, save_mode="html", style=curve_style),
    GridResidualCurve(save_dir, 1000, grid, save_mode="html", style=curve_style),
    LiveScatterPrediction(
        save_dir, 1000, style=gen_range_style(conditions[0]) | point_style
    ),
    # ErrorCurve(save_dir, 100, full_solution=full_solution),
    # GridErrorCurve(save_dir, 100, grid=grid, full_solution=full_solution),
    # HeatmapError(save_dir, 500, grid=grid, solution=solution0),
    # SaveModel(save_dir, period=1000),
    # GridResidualCurve(save_dir, 500, GridWithGrad.from_condition(pinn.conditions[1], 51), condition_index=1),
    AdaptiveConditionsWeightCurve(save_dir, 500, style=curve_style),
    AdaptivePointsImpactScatter(save_dir, 500, style={"data_0_marker_cmin": 0}),
]
callbacks += [
    heatmap.HeatmapPrediction(
        save_dir, 500, grid_big, save_mode="html", output_index=i, style=heatmap_style
    )
    for i in range(3)
]

# PlotHeatmapSolution(save_dir, grid=grid, solution=solution0)

trainer = TrainerOneBatch(
    pinn=pinn,
    optimizer=optimizer,
    scheduler=scheduler,
    num_epochs=num_epochs,
    # num_batches=1,
    update_grid_every=None,
    callbacks_organizer=CallbacksOrganizer(callbacks),
    calc_loss=AdaptiveConditionsAndPointsLosses(),
)
trainer.train()

# def errors(args): # final error heatmap
#     return exact_solution(args) - model(args)[:, 0].detach().cpu()
# src.callbacks.heatmap.PlotHeatmapSolution(save_dir, grid, solution=errors)
