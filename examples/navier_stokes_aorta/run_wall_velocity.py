"""Continue C/30000 with a fixed per-frame replacement of near-wall velocity labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from examples.navier_stokes_aorta.run_train import initialize_problem, prepare_paths
from examples.navier_stokes_aorta.utils import Scaler
from examples.navier_stokes_aorta.wall_velocity_data import (
    FRAME_SIZE,
    LABEL_FILE,
    LABEL_SHA256,
    REPLACEMENT_SEED,
    SOURCE_SHA256,
    load_native_labels,
    observations,
    verify_file,
)
from examples.navier_stokes_aorta.wall_velocity_training import (
    LAYER_ALPHA, WallLayer, restore_rng, save_checkpoint, score_layer, training_pinn, update,
)
from examples.wall_distance.integration import initialize_aorta_model
from multipinn.utils import set_device_and_seed


ROOT = Path(__file__).resolve().parents[3]
SOURCE_DIR = ROOT / "results/grey/FFNN_Constant_continuous_inlet_AD_near_wall_C"
DATA_DIR = ROOT / "data/Aorta_ryzhov_01_refined"
OUTPUT_DIR = ROOT / "aorta_res/FFNN_Constant_C_alpha001_wall_velocity"


def load_inputs(args):
    checkpoint = args.source_dir / "checkpoints/30000.pth"
    verify_file(checkpoint, SOURCE_SHA256)
    source = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = OmegaConf.load(args.source_dir / "used_config.yaml")
    if cfg.problem.is_num_diff or cfg.inlet.mode != "continuous" or cfg.inlet.resample_period != 1:
        raise ValueError("Expected the C autodiff and continuous inlet configuration")
    cfg.paths.data_path = str(args.data_dir.resolve())
    cfg.paths.index_dir = str(args.data_dir.resolve() / "index")
    for field in ("path_pnt_sc", "path_val_sc"):
        cfg.paths[field] = str(args.data_dir.resolve() / "scalers" / Path(cfg.paths[field]).name)
    cfg.paths.inlet_transport_properties = str(args.data_dir.resolve() / "inlet/cont_param/transportProperties")
    cfg.paths.save_dir = str(args.output_dir.resolve())
    if args.forward_laplacian:
        cfg.problem.derivative_backend = "forward_laplacian"
    prepare_paths(cfg)

    pool_dir = args.data_dir / "near_wall_c"
    signature = source["training_signature"]
    verify_file(cfg.paths.path_pnt_sc, "673ad7729430c1589b16c155b17b30b2bb8ad4acb3366fe7653382761e3af74e")
    for name, expected in signature["pool_files"].items():
        if args.no_field_validation and name == "validation_fields.npz":
            continue
        verify_file(pool_dir / name, expected)
    manifest = json.loads((pool_dir / "manifest.json").read_text(encoding="utf-8"))
    verify_file(args.data_dir / "index/pde_indices_n600k.pth", manifest["pde_indices_sha256"])
    native = load_native_labels(pool_dir / LABEL_FILE)
    point_scaler = Scaler(4, device="cpu").load(cfg.paths.path_pnt_sc)
    value_scaler = Scaler(4, device="cpu").load(cfg.paths.path_val_sc)
    # This second export stores physical fields. Verify order and normalization independently.
    original = torch.load(args.source_dir / "train_error_points_initial.pth", map_location="cpu", weights_only=True)
    data = source["sampling_state"][3]
    if not (torch.equal(original["points"], data["points"])
            and torch.equal(value_scaler.transform(original["values"]), data["values"])):
        raise ValueError("Saved C observations do not match the source export and scaler")
    return cfg, source, native, point_scaler, value_scaler


def restore_model(cfg, checkpoint):
    model = initialize_aorta_model(cfg)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer = instantiate(cfg.optimizer, params=model.parameters(), _convert_="all")
    scheduler = instantiate(cfg.scheduler, optimizer=optimizer)
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    return model, optimizer, scheduler


@torch.no_grad()
def check_batches(model, velocity, pressure, source, num_batches):
    # Use the very same Condition.select_batch and residual functions as training.
    for condition in (velocity, pressure):
        condition.set_batching(num_batches)
    for batch in range(num_batches):
        velocity.select_batch(batch)
        pressure.select_batch(batch)
        rows = slice(batch * pressure.batch_size, (batch + 1) * pressure.batch_size)
        if not (torch.equal(pressure.batch_points, source["points"][rows])
                and torch.equal(pressure.batch_points.vals[:, 0], source["values"][rows, 3])):
            raise ValueError("Pressure observations changed in a training batch")
        for condition in (velocity, pressure):
            if not all(torch.isfinite(r).all() for r in condition.get_residual(model)):
                raise ValueError("Non-finite supervised residual")


def check_velocity(velocity, source, native, rows, ps, vs):
    keep = torch.ones(len(velocity.points), dtype=torch.bool)
    keep[rows] = False
    if not (torch.equal(velocity.points[keep], source["points"][keep])
            and torch.equal(velocity.points.vals[keep], source["values"][keep, :3])
            and torch.equal(velocity.points[:, 3], source["points"][:, 3])):
        raise ValueError("Retained velocity rows or frame times changed")
    for frame, slots in enumerate(rows):
        xyz = ps.inverse_transform(velocity.points[slots])[:, :3]
        u = vs.inverse_transform(velocity.points.vals[slots])
        torch.testing.assert_close(xyz, native["points"].to(xyz), rtol=1e-6, atol=1e-8)
        torch.testing.assert_close(u, native["U"][frame].to(u), rtol=1e-6, atol=1e-7)


def run(args):
    cfg, source, native, ps, vs = load_inputs(args)
    signature = source["training_signature"]
    checkpoint = source
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=True)
        if (checkpoint.get("source_sha256"), checkpoint.get("labels_sha256"), checkpoint.get("alpha")) != (
                SOURCE_SHA256, LABEL_SHA256, LAYER_ALPHA):
            raise ValueError("Resume checkpoint belongs to a different experiment")

    device = "cpu" if args.check_data else "cuda"
    data = source["sampling_state"][3]
    velocity, pressure, rows = observations(data, native, ps, vs, device, checkpoint.get("replacement_rows"))
    print(f"U/frame: {FRAME_SIZE - rows.shape[1]} original + {rows.shape[1]} native; "
          f"p/frame: {FRAME_SIZE} original; t = {native['times'].tolist()}", flush=True)
    if args.check_data:
        model, optimizer, scheduler = restore_model(cfg, checkpoint)
        check_velocity(velocity, data, native, rows, ps, vs)
        check_batches(model.eval(), velocity, pressure, data, signature["num_batches"])
        if args.forward_laplacian:
            from examples.navier_stokes_aorta.efficient_derivatives import forward_residual
            from examples.navier_stokes_aorta.problem_norm_nn import reverse_residual
            points = source["sampling_state"][-1]["points"][:16].double().requires_grad_()
            model.double()
            for scaler in (ps, vs):
                scaler.mean, scaler.std = scaler.mean.double(), scaler.std.double()
            ref = torch.stack(reverse_residual(model, points, point_scaler=ps, val_scaler=vs))
            fast = torch.stack(forward_residual(model, points, point_scaler=ps, val_scaler=vs))
            torch.testing.assert_close(fast, ref, rtol=1e-8, atol=1e-8)
            print("Forward Laplacian agrees with nested AD on 16 restored PDE points (float64).")
        adam_steps = {int(state["step"].item()) for state in optimizer.state.values()}
        print(f"All {signature['num_batches']} supervised batches verified. Adam steps {sorted(adam_steps)}, "
              f"LR {scheduler.get_last_lr()[0]:.12g}, absolute epoch {checkpoint['absolute_epoch']}. Optimizer updates: 0.")
        return

    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new --output-dir: {args.output_dir}")
    set_device_and_seed(cfg.trainer.random_seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    conditions, _, _ = initialize_problem(cfg, "continuous")
    model, optimizer, scheduler = restore_model(cfg, checkpoint)
    pool_dir = args.data_dir / "near_wall_c"
    if args.resume:
        physics = checkpoint["physics_state"]
    else:
        inlet, wall, outlet, _, mass, domain = source["sampling_state"]
        physics = [inlet, wall, outlet, mass, domain]
    with np.load(pool_dir / "global_valid_mask.npz") as mask:
        pinn = training_pinn(model, conditions, velocity, pressure, physics, mask["valid"], signature)
    ps = Scaler(4, device=device).load(cfg.paths.path_pnt_sc)
    vs = Scaler(4, device=device).load(cfg.paths.path_val_sc)
    with np.load(pool_dir / "train_pool.npz") as pool:
        layer = WallLayer(pool, ps, conditions[-1].geometry, checkpoint)
    weights = torch.as_tensor(signature["lambdas"], dtype=torch.float32, device=device)
    restore_rng(checkpoint["rng_state"], args.cuda_seed)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    snapshots = args.output_dir / "checkpoints"
    snapshots.mkdir()
    cfg.trainer.num_epochs = args.steps
    cfg.optimizer.lr = optimizer.param_groups[0]["lr"]
    OmegaConf.save(cfg, args.output_dir / "used_config.yaml")
    start = int(checkpoint["absolute_epoch"])
    provenance = {
        "source": str(args.source_dir.resolve()), "source_sha256": SOURCE_SHA256, "labels_sha256": LABEL_SHA256,
        "replacement_seed": REPLACEMENT_SEED, "alpha": LAYER_ALPHA, "gradient_penalty": False,
        "resume": str(args.resume.resolve()) if args.resume else None, "cuda_seed_override": args.cuda_seed,
        "derivative_backend": cfg.problem.get("derivative_backend") or "nested_ad",
        "field_validation": not args.no_field_validation,
        "start_epoch": start, "updates": args.steps, "initial_lr": optimizer.param_groups[0]["lr"],
    }
    (args.output_dir / "experiment.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    np.savez_compressed(args.output_dir / "velocity_rows.npz", times=native["times"].numpy(),
                        source_rows=rows.numpy(), native_vertex_ids=native["vertex_ids"].numpy())
    if not args.no_field_validation:
        with np.load(pool_dir / "validation_fields.npz") as archive:
            fields = dict(archive)
        metrics = args.output_dir / "near_wall_velocity.csv"
        score_layer(metrics, start, model, fields, ps, vs, cfg.problem.known_times)
    for step in range(1, args.steps + 1):
        epoch = start + step
        loss = update(pinn, layer, optimizer, weights, signature, epoch)
        scheduler.step()
        if step == 1 or step % 100 == 0:
            print(f"Epoch {epoch}, loss {loss:.6g}, LR {scheduler.get_last_lr()[0]:.6g}", flush=True)
        if step % cfg.visualization.save_period == 0 or step == args.steps:
            save_checkpoint(snapshots / f"{epoch}.pth", pinn, layer, optimizer, scheduler, rows, epoch)
            if not args.no_field_validation:
                score_layer(metrics, epoch, model, fields, ps, vs, cfg.problem.known_times)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--steps", type=int, default=30000, help="Additional Adam updates")
    parser.add_argument("--resume", type=Path, help="Continue this experiment into a new output directory")
    parser.add_argument("--check-data", action="store_true", help="Verify all supervised batches on CPU and exit")
    parser.add_argument("--cuda-seed", type=int, help="Explicitly start a new CUDA random stream")
    parser.add_argument("--forward-laplacian", action="store_true", help="Use exact forward FFNN coordinate derivatives")
    parser.add_argument("--no-field-validation", action="store_true", help="Skip reading and scoring held-out fields")
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    run(args)


if __name__ == "__main__":
    main()
