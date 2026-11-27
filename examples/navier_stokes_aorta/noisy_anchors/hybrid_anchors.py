"""Combine frozen coarse pressure with divergence-regularized anchor velocities."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ..neural10_data import sha, read_json, write_json
from ..neural10_model import load_model


def frozen(path):
    freeze = read_json(path.parent/"freeze.json")
    if sha(path) != freeze["model_sha256"] or not freeze.get("noisy_manifest_sha256"):
        raise ValueError("Expected frozen noisy anchors")
    return freeze, load_model(path, "cpu")


def compose(velocity, pressure, out):
    out.mkdir(exist_ok=False, parents=True)
    origin, model = frozen(velocity)
    source, smooth = frozen(pressure)
    if origin["noisy_manifest_sha256"] != source["noisy_manifest_sha256"]:
        raise ValueError("Incompatible datasets")
    coeff = model.coefficients
    for key, val in model.state_dict().items():
        if key != "coefficients" and not torch.equal(val, smooth.state_dict()[key]):
            raise ValueError(f"Frozen geometries disagree at {key}")
    if coeff.shape != smooth.coefficients.shape or model.grid.spacing != smooth.grid.spacing:
        raise ValueError("Spline banks disagree")
    with torch.no_grad():
        old_u = coeff[:,:,:,:3].numpy().copy()
        coeff[:,:,:,3].copy_(smooth.coefficients[:,:,:,3])
        assert np.array_equal(old_u, coeff[:,:,:,:3].numpy())
        assert torch.equal(coeff[:,:,:,3], smooth.coefficients[:,:,:,3])
    model.config.update(pressure_anchor_spacing=smooth.config["pressure_anchor_spacing"],
                        pressure_anchor_fit=smooth.config["pressure_anchor_fit"])
    config = dict(velocity=str(velocity.resolve()), pressure=str(pressure.resolve()),
                  velocity_sha256=origin["model_sha256"],pressure_sha256=source["model_sha256"],
                  source_sha256=sha(Path(__file__)),hypothesis="Isolate coarse pressure and divergence-regularized anchor velocities")
    write_json(out/"config.json",config)
    model.save(out/"anchors.pt")
    write_json(out/"freeze.json",dict(model_sha256=sha(out/"anchors.pt"),config_sha256=sha(out/"config.json"),
                                     noisy_manifest_sha256=origin["noisy_manifest_sha256"],
                                     velocity_unchanged=True,pressure_unchanged=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("velocity", type=Path)
    parser.add_argument("pressure", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    compose(args.velocity,args.pressure,args.out)
