"""Preflight for the server: real FFNN, FD + AD derivatives, frozen weights, IO.

Run from the outer multipinn/ directory as:
python -m examples.wall_distance.check_pinn_integration \
  --distance-checkpoint /userspace/vya/wall_distance/best.pt \
  --point-scaler '/userspace/vya/Aorta_ryzhov_01_refined/scalers/pts_scaler_[4.1, 4.2].pth'
"""
import argparse
import tempfile
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from .integration import initialize_aorta_model, load_aorta_model
from .model import DistanceFeatureWrapper


def check(distance_checkpoint, point_scaler, device="cuda", config_name="config_wall_distance", degree=None):
    from multipinn.condition import grad, num_diff, num_diff_second_same
    from multipinn.utils import set_device_and_seed

    set_device_and_seed(42, accelerator=device)
    config_dir = Path(__file__).resolve().parent.parent / "navier_stokes_aorta" / "configs"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name=config_name)
    if degree is not None:
        cfg.temporal_basis.degree = degree
    cfg.paths.wall_distance_checkpoint = str(Path(distance_checkpoint).resolve())
    cfg.paths.path_pnt_sc = str(Path(point_scaler).resolve())
    model = initialize_aorta_model(cfg).to(device)
    if not isinstance(model, DistanceFeatureWrapper):
        raise AssertionError("Geometry branch is disabled")
    from .temporal_basis import TemporalBasisNetwork
    flow = model.flow_model
    if isinstance(flow, TemporalBasisNetwork):
        assert flow.input_dim == 5
        assert flow.coefficient_network.fourier_encoding.input_dim == 4
    else:
        assert flow.fourier_encoding.input_dim == 5
    assert all(not p.requires_grad for p in model.distance_model.parameters())
    # Real locations, in meters, centered near this aorta's proximal lumen.
    xyz = torch.tensor([[0., 0., -.003], [.001, .001, -.02], [-.005, -.005, -.06],
                        [-.025, .006, -.11]], device=device)
    xt = torch.zeros((len(xyz), 4), device=device)
    xt[:, :3] = (xyz-model.point_mean)/model.point_std
    xt.requires_grad_(True)
    snapshot = {k: v.detach().clone() for k, v in model.distance_model.state_dict().items()}
    pred = model(xt)
    assert pred.shape == (len(xyz), 4)
    assert torch.isfinite(pred).all()
    # The distance must change at displaced coordinates, even though its weights
    # are frozen. The FD operators receive FOUR-coordinate directions.
    plus = xt.detach().clone()
    plus[:, 0] += .01
    d0 = model.distance_model(xyz)
    d1 = model.distance_model(plus[:, :3]*model.point_std + model.point_mean)
    assert not torch.allclose(d0, d1)
    direction = torch.tensor([[1., 0., 0., 0.]], device=device)
    first_fd = num_diff(model, xt, pred, direction, 1e-3)
    second_fd = num_diff_second_same(model, xt, pred, direction, 3e-3)
    first_ad = grad(pred[:, 0], xt)
    second_ad = grad(first_ad[:, 0], xt)
    # Directly verify chain rule of the frozen distance branch as well.
    G = model.distance_model(xt[:, :3]*model.point_std+model.point_mean)
    Gx = grad(G.squeeze(-1), xt)
    Gxx = grad(Gx[:, 0], xt)
    assert torch.isfinite(Gx).all() and torch.isfinite(Gxx).all()
    assert Gx[:, :3].abs().max() > 0 and (Gx[:, 3] == 0).all()
    for a in (first_fd, second_fd, first_ad, second_ad):
        assert torch.isfinite(a).all()
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=1e-4)
    loss = pred.square().mean()+1e-3*first_fd.square().mean()+1e-6*second_fd.square().mean()
    loss = loss + 1e-3*first_ad.square().mean()+1e-6*second_ad.square().mean()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.flow_model.parameters())
    assert all(p.grad is None for p in model.distance_model.parameters())
    optimizer.step()
    assert all(torch.equal(snapshot[k], v) for k, v in model.distance_model.state_dict().items())
    # Save/load both formats used by the aorta training code and notebook.
    model.eval()
    with torch.no_grad():
        expected = model(xt.detach())
    with tempfile.TemporaryDirectory(prefix="wall_distance_integration_") as directory:
        for kind in ("full_model", "state_dict"):
            path = Path(directory) / f"{kind}.pth"
            torch.save(model if kind == "full_model" else {"model_state_dict": model.state_dict()}, path)
            restored = load_aorta_model(path, cfg=cfg, device=device)
            with torch.no_grad():
                torch.testing.assert_close(restored(xt.detach()), expected)
    print(OmegaConf.to_yaml(cfg.model), flush=True)
    kind = f"Chebyshev degree {flow.degree}" if isinstance(flow, TemporalBasisNetwork) else "standard FFNN"
    print(f"PASS ({device}, {kind}): external 4 -> internal 5 -> output 4; FD/AD; frozen distance; both checkpoint formats", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--distance-checkpoint", type=Path, required=True)
    p.add_argument("--point-scaler", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--config-name", default="config_long")
    p.add_argument("--degree", type=int)
    a = p.parse_args()
    check(a.distance_checkpoint, a.point_scaler, a.device, a.config_name, a.degree)
