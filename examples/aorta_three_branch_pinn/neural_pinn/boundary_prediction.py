"""Compare the checkpoint with prescribed surface conditions on field-free geometry."""
import argparse
import importlib
from pathlib import Path

import numpy as np
import torch

from examples.navier_stokes_aorta.inlet_profile import ContinuousInletProfile
from ..neural10_data import ROOT, sha, write_json
from examples.navier_stokes_aorta.three_frame_prepare import NATIVE, read_mesh
from .field import load_model


def geometry_audit(cfg):
    """Exercise the gate at every vertex, every face centroid and a transition."""
    from .cap_gate import OutletGate
    gate = OutletGate(cfg)
    vertices = gate.vertices
    centroids = vertices.double()[gate.faces].mean(1).float()
    with torch.no_grad():
        vmax = max(float(gate(x).abs().max()) for x in vertices.split(128))
        cmax = max(float(gate(x).abs().max()) for x in centroids.split(128))
        far = gate(vertices.max(0).values[None] + 2 * cfg["width_m"])
    probe = (vertices[0] + .44*cfg["width_m"]*torch.tensor(cfg["patches"][0]["plane_normal"])).requires_grad_()
    value = gate(probe[None]).sum()
    grad, = torch.autograd.grad(value, probe)
    if vmax != 0 or cmax > 1e-10 or float(far) != 1 or not (0 < float(value.detach()) < 1
            and torch.isfinite(grad).all() and grad.norm() > 0):
        raise ValueError("The cap constraint failed its geometry or gradient check")
    return dict(patches=cfg["patches"], nearest_outlet_vertex_separation_m=cfg["nearest_outlet_vertex_separation_m"],
                width_m=cfg["width_m"], max_gate_all_vertices=vmax,
                max_gate_all_float32_face_centroids=cmax, distant_gate=float(far),
                transition_gate=float(value.detach()), transition_gradient_per_m=grad.tolist())


def check(checkpoint, device, out, loader=load_model):
    digest = sha(checkpoint)
    torch.set_num_threads(2)
    net = loader(checkpoint, device)
    profile = ContinuousInletProfile(ROOT / "data/Aorta_ryzhov_01_refined/inlet/cont_param/transportProperties")
    frames = tuple(range(410, 421))
    report = {"checkpoint_sha256": digest, "coordinate_source_time_s": 4.10, "fields_read": [],
              "seed": 20261123, "units": {"U": "m/s", "p": "m2/s2"}, "by_patch": {}}
    if net.config.get("outlet_gate"):
        report["cap_geometry"] = geometry_audit(net.config["outlet_gate"])
    rng = np.random.default_rng(20261123)
    for patch in ("aortaWall", "inlet", "outlet1", "outlet2"):
        mesh = read_mesh(NATIVE / patch / "source_4.10.vtp", fields=())
        xyz = mesh.points.copy()
        if patch == "aortaWall":
            xyz = xyz[rng.choice(len(xyz), 8192, replace=False)]
        totals = {f: np.zeros(4, np.float64) for f in frames}
        with torch.inference_mode():
            for start in range(0, len(xyz), 512):
                x = torch.as_tensor(xyz[start:start+512], device=device)
                feat = net.encode(x)
                for f in frames:
                    t = torch.full((len(x),), f/100, dtype=x.dtype, device=x.device)
                    prediction = net.decode(feat, t).cpu().numpy().astype(np.float64)
                    if patch.startswith("outlet"):
                        est = prediction[:, 3:]
                        target = np.zeros_like(est)
                    else:
                        est = prediction[:, :3]
                        if patch == "inlet":
                            target = profile.velocity_np(xyz[start:start+512, 0], xyz[start:start+512, 1], f/100)
                        else:
                            target = np.zeros_like(est)
                    errors = np.linalg.norm(est - target, axis=1)
                    if not np.isfinite(errors).all():
                        raise ValueError(f"Invalid predictions at {patch}, {f}")
                    r = totals[f]
                    r[0] += np.sum(errors**2)
                    r[1] += np.sum(target**2)
                    r[2] = max(r[2], errors.max())
                    r[3] += np.sum(est - target) if est.shape[1] == 1 else 0
        data = {}
        for f, (error, reference, maximum, bias) in totals.items():
            row = {"rms_error": float(np.sqrt(error/len(xyz))), "max_error": float(maximum)}
            if patch == "inlet":
                row["U_relative_pct"] = 100 * np.sqrt(error/reference)
            if patch.startswith("outlet"):
                row["mean_pressure_bias"] = bias/len(xyz)
            data[str(f)] = row
        report["by_patch"][patch] = {"sites": len(xyz), "frames": data}
    if sha(checkpoint) != digest:
        raise ValueError("Checkpoint changed during boundary verification")
    write_json(out, report)
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--loader", help="Optional MODULE:callable for a different frozen coordinate model")
    args = parser.parse_args()
    loader = load_model
    if args.loader:
        module, name = args.loader.split(":")
        loader = getattr(importlib.import_module(module), name)
    check(args.checkpoint, args.device, args.out, loader)
