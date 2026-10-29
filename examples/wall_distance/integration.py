"""Small adapters for the existing aorta training script and test notebook.

Only model.py and PyTorch are needed for the distance branch itself.
No geometric meshes, distance training dataset, or VTK queries are loaded here.
"""
from pathlib import Path

import torch

from .model import DistanceFeatureWrapper, load_distance_model


def initialize_aorta_model(cfg, input_dim=4, output_dim=4):
    """Optional geometry branch and spatial coefficients for a temporal basis.

    Outer dimensions remain 4 -> 4. Geometry adds one static internal feature;
    temporal_basis.enabled selects a coefficient network that excludes time.
    Saved scaler statistics convert standardized PINN coordinates back to meters.
    """
    from multipinn.utils import initialize_model

    checkpoint = cfg.paths.get("wall_distance_checkpoint", None)
    basis_cfg = cfg.get("temporal_basis", {})
    use_basis = bool(basis_cfg.get("enabled", False))
    if not checkpoint and not use_basis:
        return initialize_model(cfg, input_dim, output_dim)
    if input_dim != 4 or output_dim != 4:
        raise ValueError("Aorta wrapper requires external input_dim=4, output_dim=4")
    if checkpoint:
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Wall distance checkpoint not found: {checkpoint}")
    # Explicit CPU mapping also works when the main script set the default device
    # to CUDA. The final wrapper is then moved to the flow network's device.
    scaler = torch.load(cfg.paths.path_pnt_sc, map_location="cpu", weights_only=True)
    mean = torch.as_tensor(scaler["mean"], device="cpu", dtype=torch.float32)
    std = torch.as_tensor(scaler["std"], device="cpu", dtype=torch.float32)
    if mean.numel() != 4 or std.numel() != 4:
        raise ValueError("Expected a four-coordinate point scaler (x,y,z,t)")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError("Invalid point scaler")
    # Construct the trainable flow model first so loading the frozen branch does
    # not alter its random initialization sequence.
    internal_dim = input_dim+int(bool(checkpoint))
    if use_basis:
        from .temporal_basis import TemporalBasisNetwork
        if cfg.model.type != "FFNN":
            raise ValueError("Temporal coefficient network currently supports model.type=FFNN")
        params = dict(cfg.model.params)
        params.pop("input_dim", None)
        params.pop("output_dim", None)
        flow = TemporalBasisNetwork(
            input_dim=internal_dim, output_dim=output_dim,
            time_mean=float(mean[3]), time_std=float(std[3]),
            tmin=float(cfg.problem.tmin), tmax=float(cfg.problem.tmax),
            degree=basis_cfg.get("degree", 3), **params)
    else:
        flow = initialize_model(cfg, internal_dim, output_dim)
    device = next(flow.parameters()).device
    if not checkpoint:
        return flow.to(device)
    distance, _ = load_distance_model(checkpoint, device="cpu", freeze=True)
    model = DistanceFeatureWrapper(flow, distance, mean, std).to(device)
    assert all(not p.requires_grad for p in model.distance_model.parameters())
    return model


def load_aorta_model(checkpoint_path, cfg=None, device="cpu"):
    """Load the FULL blood-flow model for inference.

    The current SaveModel pickles nn.Module; some server variants save a dict
    with model_state_dict. Both are supported. Full objects must be one's own
    trusted checkpoints because they are loaded with weights_only=False.
    The checkpoint of the distance-only model is NOT a blood-flow checkpoint.
    """
    saved = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if isinstance(saved, torch.nn.Module):
        model = saved
    elif isinstance(saved, dict) and "model_state_dict" in saved:
        if cfg is None:
            raise ValueError("Supply the training config to reconstruct a state_dict checkpoint")
        if "model_spec" in saved:
            raise ValueError("This appears to be a distance-only checkpoint, not an aorta flow checkpoint")
        model = initialize_aorta_model(cfg)
        # Strict loading catches old four-input flow checkpoints and mismatches.
        model.load_state_dict(saved["model_state_dict"], strict=True)
    else:
        raise ValueError("Unsupported checkpoint: expected nn.Module or model_state_dict")
    if isinstance(model, DistanceFeatureWrapper):
        model.distance_model.requires_grad_(False)
    return model.to(device).eval()
