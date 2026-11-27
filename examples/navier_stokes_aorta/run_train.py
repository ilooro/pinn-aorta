import os
import sys
import math
import hashlib
import json
import shutil
from functools import partial
from pathlib import Path

# Support both `python path/to/run_train.py` and `python -m examples...`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

from examples.navier_stokes_aorta.problem_norm_nn import problem
from multipinn import *
from multipinn.utils import (
    initialize_regularization,
    save_config,
    set_device_and_seed,
)
from examples.wall_distance.integration import initialize_aorta_model
from examples.navier_stokes_aorta.utils import Scaler, get_vtp_data
from examples.navier_stokes_aorta.dataset_indices import frame_time
from multipinn.utils.device import set_seed
from examples.navier_stokes_aorta.continuous_inlet_trainer import ContinuousInletTrainer


def prepare_paths(cfg):
    """Resolve relative training paths from the aorta workspace, independent of cwd."""
    root = Path(__file__).resolve().parents[3]
    if not cfg.paths.get("save_dir"):
        raise ValueError("Set paths.save_dir in the selected training config")
    for name in ("data_path", "index_dir", "path_pnt_sc", "path_val_sc",
                 "wall_distance_checkpoint", "pretrain", "save_dir", "inlet_transport_properties"):
        value = cfg.paths.get(name)
        if value:
            path = Path(value).expanduser()
            cfg.paths[name] = str(path if path.is_absolute() else root / path)
    for name in ("data_path", "index_dir", "path_pnt_sc", "path_val_sc",
                 "wall_distance_checkpoint", "pretrain", "inlet_transport_properties"):
        value = cfg.paths.get(name)
        if value and not Path(value).exists():
            raise FileNotFoundError(f"paths.{name} does not exist: {value}")


def inlet_options(cfg):
    options = cfg.get("inlet", {})
    mode = options.get("mode", "discrete")
    if mode not in ("discrete", "continuous"):
        raise ValueError("inlet.mode must be discrete or continuous")
    if mode == "continuous" and not cfg.paths.get("inlet_transport_properties"):
        raise ValueError("Continuous inlet requires paths.inlet_transport_properties")
    period = options.get("resample_period", 1)
    if mode == "continuous" and (int(period) != period or period < 1):
        raise ValueError("inlet.resample_period must be a positive integer")
    return mode, period


def initialize_error_curves(cfg, conditions):
    """Compare train/test at known times and keep all frames for temporal curves."""
    options = cfg.get("error_curves", {})
    diagnostic = cfg.get("diagnostic_curves", {})
    fields_enabled = options.get("enabled", True)
    if not fields_enabled and not diagnostic.get("enabled", True):
        return []
    known_times = [float(t) for t in cfg.problem.known_times]
    tmin, tmax = min(known_times), max(known_times)
    data_dir = Path(cfg.paths.data_path) / "data_inner"
    times = sorted(frame_time(path) for path in data_dir.glob("field_*.vtp")
                   if tmin - 1e-4 <= frame_time(path) <= tmax + 1e-4)
    test_points, velocity, pressure = get_vtp_data(
        str(data_dir / "field_*"), ("U", "p"), known_times=times, split="test",
        index_dir=cfg.paths.get("index_dir", None), device="cpu",
    )
    physical_times = test_points[:, 3]
    known_mask = torch.zeros(len(test_points), dtype=torch.bool, device="cpu")
    for time in known_times:
        known_mask |= (physical_times - time).abs() < 1e-4
    point_scaler = Scaler(4, device="cpu").load(cfg.paths.path_pnt_sc)
    value_scaler = Scaler(4, device="cpu").load(cfg.paths.path_val_sc)
    test_inputs = point_scaler.transform(test_points)
    test_values = torch.hstack((velocity, pressure))
    common = {
        "output_transform": value_scaler.inverse_transform,
        "batch_size": options.get("batch_size", 8192),
        "save_mode": cfg.visualization.get("save_mode", "html"),
    }
    period = options.get("period", cfg.visualization.save_period)
    callbacks = []
    if fields_enabled:
        callbacks.append(TrainTestErrorCurve(
            cfg.paths.save_dir, period,
            None, None,
            test_inputs, test_values, test_times=physical_times, known_times=known_times, **common,
            train_condition=conditions[3], train_values_transform=value_scaler.inverse_transform,
        ))
        callbacks.append(TestErrorByTimeCurve(
            cfg.paths.save_dir, options.get("time_period", period),
            test_inputs, test_values, physical_times, known_times, **common,
        ))
        if (~known_mask).any():
            callbacks.append(KnownHiddenErrorCurve(
                cfg.paths.save_dir, options.get("known_hidden_period", period),
                test_inputs, test_values, physical_times, known_times, **common,
            ))
    if diagnostic.get("enabled", True):
        seed = diagnostic.get("seed", cfg.trainer.random_seed)
        mode = cfg.visualization.get("save_mode", "html")
        pde_options = diagnostic.get("pde", {})
        if pde_options.get("enabled", True):
            grid = torch.linspace(tmin, tmax, pde_options.get("n_times", 21), device="cpu", dtype=torch.float64).unique(sorted=True)
            # CFD rows repeat across frames; use the first test frame's spatial reserve.
            independent = test_inputs[physical_times == physical_times[0], :3]
            callbacks.append(PDEResidualByTimeCurve(
                cfg.paths.save_dir, pde_options.get("period", 5000), conditions[-1], independent, grid,
                model_times=(grid - point_scaler.mean[3]) / point_scaler.std[3],
                n_points=pde_options.get("n_points", 512), batch_size=pde_options.get("batch_size", 256),
                seed=seed, save_mode=mode,
            ))
        gradient_options = diagnostic.get("gradient_alignment", {})
        if gradient_options.get("enabled", True):
            conditions[4].gradient_diagnostic_function = partial(
                conditions[4].function, n_pts=gradient_options.get("mass_points", 256),
                n_times=gradient_options.get("mass_times", 4),
            )
            callbacks.append(GradientAlignmentCurve(
                cfg.paths.save_dir, gradient_options.get("period", 10000),
                {"data": [(3, None)], "momentum": [(-1, (0, 1, 2))],
                 "continuity": [(-1, (3,))], "boundary": [(0, None), (1, None), (2, None)],
                 "mass": [(4, None)]},
                n_points=gradient_options.get("n_points", 512), seed=seed, save_mode=mode,
            ))
    return callbacks


def initialize_problem(cfg, inlet_mode):
    backend = cfg.problem.get("derivative_backend")
    if backend == "forward_laplacian" and (
        cfg.model.type != "FFNN" or cfg.paths.get("wall_distance_checkpoint")
        or cfg.get("temporal_basis", {}).get("enabled", False)
    ):
        raise ValueError("forward_laplacian supports the plain four-input FFNN")
    return problem(
        cfg.paths.data_path,
        cfg.problem.tmin,
        cfg.problem.tmax,
        known_times=cfg.problem.known_times,
        path_pnt_sc=cfg.paths.path_pnt_sc,
        path_val_sc=cfg.paths.path_val_sc,
        is_num_diff=cfg.problem.is_num_diff,
        noise_level=cfg.problem.noise_level,
        momentum_scale=cfg.scalers.momentum_scale,
        continuit_scale=cfg.scalers.continuit_scale,
        inlet_scale=cfg.scalers.inlet_scale,
        diff_step_1=cfg.problem.diff_step_1,
        diff_step_2=cfg.problem.diff_step_2,
        index_dir=cfg.paths.get("index_dir", None),
        inlet_profile_path=cfg.paths.get("inlet_transport_properties") if inlet_mode == "continuous" else None,
        mass_n_points=cfg.problem.get("mass_n_points", 3000),
        mass_n_times=cfg.problem.get("mass_n_times", 4),
        derivative_backend=backend,
    )


@hydra.main(config_path="configs", config_name="config_long", version_base=None)
def train(cfg: DictConfig):
    inlet_mode, inlet_resample_period = inlet_options(cfg)
    prepare_paths(cfg)
    config_save_path = os.path.join(cfg.paths.save_dir, "used_config.yaml")
    save_config(cfg, config_save_path)
    if inlet_mode == "continuous":
        source = Path(cfg.paths.inlet_transport_properties)
        shutil.copy2(source, Path(cfg.paths.save_dir) / "inlet_transportProperties")
        provenance = {"mode": inlet_mode, "source": str(source),
                      "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                      "resample_period_epochs": int(inlet_resample_period)}
        (Path(cfg.paths.save_dir) / "inlet_source.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    set_device_and_seed(cfg.trainer.random_seed)

    conditions, input_dim, output_dim = initialize_problem(cfg, inlet_mode)
    model = initialize_aorta_model(cfg, input_dim, output_dim)
    calc_loss = initialize_regularization(cfg)

    generator_inlet = Generator(n_points=cfg.generator.inlet_points, sampler=cfg.generator.sampler)
    generator_wall = Generator(n_points=cfg.generator.wall_points, sampler=cfg.generator.sampler)
    generator_outlet = Generator(n_points=cfg.generator.outlet_points, sampler=cfg.generator.sampler)
    # Keep equal time counts and full trainer batches within the reserved pools.
    quantum = math.lcm(len(conditions[3].geometry.time_rows), cfg.trainer.num_batches)
    fem_points = min(cfg.generator.fem_points, len(conditions[3].geometry.points)) // quantum * quantum
    domain_points = min(cfg.generator.domain_points, len(conditions[-1].geometry.points))
    domain_points = domain_points // cfg.trainer.num_batches * cfg.trainer.num_batches
    if fem_points == 0 or domain_points == 0:
        raise ValueError("Generator budgets are too small for the time slices and trainer batches")
    print(f"Reserved data: {len(conditions[3].geometry.points)}, selected: {fem_points}; "
          f"reserved PDE: {len(conditions[-1].geometry.points)}, selected: {domain_points}")
    generator_fem = Generator(n_points=fem_points, sampler=cfg.generator.sampler)
    generator_domain = Generator(n_points=domain_points, sampler=cfg.generator.sampler)

    generator_inlet.use_for(conditions[0])
    generator_wall.use_for(conditions[1])
    generator_outlet.use_for(conditions[2])
    generator_fem.use_for(conditions[3])
    
    generator_outlet.use_for(conditions[4])

    generator_domain.use_for(conditions[-1])


    pinn = PINN(model=model, conditions=conditions)

    # Keep optimizer checkpoint metadata native (e.g. Adam betas), rather than
    # serializing OmegaConf containers that weights_only=True cannot reload.
    optimizer = instantiate(cfg.optimizer, params=(p for p in model.parameters() if p.requires_grad), _convert_="all")
    scheduler = instantiate(cfg.scheduler, optimizer=optimizer)

    if cfg.paths.pretrain is not None:
        print("Pretrained model")
        # Older own checkpoints contain OmegaConf optimizer metadata.
        checkpoint = torch.load(cfg.paths.pretrain, map_location=next(model.parameters()).device, weights_only=False)
        model.load_state_dict(checkpoint['model_state_dict'])
        # optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    callbacks = [
        progress.TqdmBar("Epoch {epoch} lr={lr:.2e} Loss={loss_eq} Total={total_loss:.2e}"),
        curve.LossCurve(cfg.paths.save_dir, cfg.visualization.save_period),
        curve.LearningRateCurve(cfg.paths.save_dir, cfg.visualization.save_period),
        save.SaveModel(cfg.paths.save_dir, period=cfg.visualization.save_period),
    ]
    callbacks.extend(initialize_error_curves(cfg, conditions))

    trainer_class = ContinuousInletTrainer if inlet_mode == "continuous" else Trainer
    trainer_options = {"inlet_resample_period": inlet_resample_period} if inlet_mode == "continuous" else {}
    trainer = trainer_class(
        pinn=pinn,
        optimizer=optimizer,
        scheduler=scheduler,
        num_epochs=cfg.trainer.num_epochs,
        num_batches=cfg.trainer.num_batches,
        update_grid_every=cfg.trainer.grid_update,
        update_t_every=cfg.trainer.update_t,
        calc_loss=calc_loss,
        callbacks_organizer=CallbacksOrganizer(callbacks),
        warmup=cfg.trainer.warmup,
        **trainer_options,
    )

    # Model construction (including frozen geometry) consumes different amounts
    # of RNG. Start sampling from the same state for matched-seed comparisons.
    set_seed(cfg.trainer.random_seed)
    trainer.train()
    summary = {"last_epoch": trainer.current_epoch, "optimizer_steps": trainer.current_epoch + 1,
               "inlet_mode": inlet_mode, "weighted_final_loss": float(trainer.total_loss),
               "all_model_parameters_finite": all(bool(torch.isfinite(p).all()) for p in model.parameters())}
    if inlet_mode == "continuous":
        scaler = Scaler(4).load(cfg.paths.path_pnt_sc)
        times = scaler.inverse_transform(conditions[0].points.detach())[:, 3]
        summary.update({"inlet_extra_refreshes": trainer.inlet_refresh_count,
                        "inlet_sample_count": len(times), "inlet_unique_times": int(times.unique().numel()),
                        "inlet_time_min_s": float(times.min()), "inlet_time_max_s": float(times.max())})
    (Path(cfg.paths.save_dir) / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    train()
