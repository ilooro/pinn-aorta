import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CyclicLR

from examples.navier_stokes_4D.problem import problem
from multipinn import *
from multipinn.utils import set_device_and_seed


@torch.jit.script
def add_h(input_tensor: torch.Tensor):
    h = torch.min(input_tensor[:, 2], input_tensor[:, 3]).unsqueeze(1)
    input_h = torch.concatenate((input_tensor, torch.sqrt(10 * h)), dim=1)
    return input_h


class MyModelDistance(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_layers, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model = FNN(input_dim + 1, output_dim, hidden_layers)

    def forward(self, input_tensor: torch.Tensor):
        return self.model(add_h(input_tensor))


def reader(path: str):
    import numpy as np

    table = torch.Tensor(
        np.genfromtxt(path, delimiter="\t", skip_header=1, dtype="float32")
    )
    condition = (table[:, 1] >= 0) & (table[:, 2] >= 1) & (table[:, 3] >= 1)
    table = table[condition]
    t = table[:, 1:2]
    xyz = table[:, 2:5] / 1000
    # xyz_fit = table[:, 5:8] / 1000
    values = table[:, 8:11]
    points = torch.concatenate((t, xyz), dim=1)
    # points = torch.concatenate((t, xyz_fit), dim=1)
    return points, values


set_device_and_seed(42)

conditions, input_dim, output_dim = problem(*reader("DA_CASE01_TR_ppp_0_001_0.21.dat"))
# model = FNN(input_dim, output_dim, [64, 128, 256, 128, 64])
model = MyModelDistance(input_dim, output_dim, [64, 128, 256, 128, 64])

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
    "data_0_marker_cmax": 2.25,
    "data_0_marker_size": 6,
} | font_style

callbacks = [
    TqdmBar("Epoch {epoch} lr={lr:.2e} Loss={loss_eq} Total={total_loss:.2e}"),
    LearningRateCurve(save_dir, 1000, style={"layout_yaxis_type": "linear"}),
    LossCurve(save_dir, 1000, save_mode="html", style=curve_style),
    GridResidualCurve(save_dir, 1000, grid, save_mode="html", style=curve_style),
    # LiveScatterPrediction(
    #     save_dir, 1000, style=gen_range_style(conditions[0]) | point_style
    # ),
    # ErrorCurve(save_dir, 100, full_solution=full_solution),
    # GridErrorCurve(save_dir, 100, grid=grid, full_solution=full_solution),
    # HeatmapError(save_dir, 500, grid=grid, solution=solution0),
    # SaveModel(save_dir, period=1000),
    # GridResidualCurve(save_dir, 500, GridWithGrad.from_condition(pinn.conditions[1], 51), condition_index=1),
    AdaptiveConditionsWeightCurve(save_dir, 500, style=curve_style),
    # AdaptivePointsImpactScatter(save_dir, 500, style={"data_0_marker_cmin": 0}),
    SaveModel(save_dir, period=1000),
]
# callbacks += [
#     heatmap.HeatmapPrediction(
#         save_dir, 500, grid_big, save_mode="html", output_index=i, style=heatmap_style
#     )
#     for i in range(3)
# ]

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

grid_save = Grid.from_pinn(pinn, 50_000)
values = model(grid_save.points).detach()
table = torch.concatenate((grid_save.points, values), dim=1)
np.savetxt(
    "output.txt",
    table.cpu().numpy(),
    fmt="%.6e",
    delimiter="\t",
    header="t[s]\tX[m]\tY[m]\tZ[m]\tVX[m/s]\tVY[m/s]\tVZ[m/s]\tP[m^2/s^2]",
)

# def errors(args): # final error heatmap
#     return exact_solution(args) - model(args)[:, 0].detach().cpu()
# PlotHeatmapSolution(save_dir, grid, solution=errors)
