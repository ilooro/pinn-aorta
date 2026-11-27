"""Common physical-unit, label-free diagnostics for frozen aorta predictors."""
import argparse
import importlib
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.spatial import cKDTree
import torch

from .efficient_evaluate import C_RUN, PhysicalC, REPO, predict, registered_models, write_rows
from .inlet_profile import ContinuousInletProfile

NU = .0035 / 1040
MIDPOINTS = (np.arange(410, 420) + .5) / 100


def quadrature(path, count, rng):
    mesh = pv.read(path).triangulate()
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    tri = mesh.points[faces]
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    area = np.linalg.norm(cross, axis=1).astype(float)*.5
    ids = rng.choice(len(area), size=count, replace=True, p=area/area.sum())
    uv = rng.random((count, 2))
    u = np.sqrt(uv[:, :1])
    xyz = ((1-u)*tri[ids, 0] + u*(1-uv[:, 1:])*tri[ids, 1] + u*uv[:, 1:]*tri[ids, 2])
    if "Normals" in mesh.cell_data:
        normal = mesh.cell_data["Normals"][ids]
    else:
        normal = cross[ids]/(2*area[ids, None])
    return xyz, normal, area.sum()


def rms(x):
    return np.sqrt(np.mean(np.square(x)))


def diagnostics(models, root, geometry, out, device):
    data = root / "data/Aorta_ryzhov_01_refined"
    rng = np.random.default_rng(8191461)
    profile = ContinuousInletProfile(data / "inlet/cont_param/transportProperties")
    with np.load(geometry) as g:
        lumen = g["sites"]
    with np.load(data / "near_wall_c/validation_geometry.npz") as g:
        ids = np.concatenate([rng.choice(np.flatnonzero(g["band"] == k), 64, replace=False)
                              for k in range(5)])
        near, depth = g["points"][ids], g["distance_m"][ids]
    wall_path = root/"data/Aorta_ryzhov_01_refined_raw/aortaWall/aortaWall_4.15.vtk"
    wall_xyz = quadrature(wall_path, 2048, rng)[0]
    surface = pv.read(wall_path).extract_surface().triangulate()
    tri_distance = np.abs(pv.PolyData(lumen).compute_implicit_distance(surface)["implicit_distance"])
    caps = [("inlet", data/"inlet/inlet_mesh.vtp")] + [
        (f"outlet{i}", data/f"outlet/outlet{i}_mesh.vtp") for i in (1, 2)]
    patches = {name: quadrature(path, 8192, rng) for name, path in caps + [
        (f"slice{i}", data/f"slices/slice{i}_mesh.vtp") for i in range(1, 5)]}
    # Keep the central-difference stencil inside the evaluated open domain.
    inner = tri_distance > .0003
    near_keep = np.ones(len(near), dtype=bool)
    for _, path in caps:
        cap_vertices = pv.read(path).points
        tree = cKDTree(cap_vertices)
        inner &= tree.query(lumen)[0] > .0008
        near_keep &= tree.query(near)[0] > .0008
    ids = rng.choice(np.flatnonzero(inner), 512, replace=False)
    sets = {"lumen": (lumen[ids], np.full(len(ids), .00008)),
            "wall_layer": (near[near_keep], np.minimum(depth[near_keep]/4, .00004))}
    out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(out/"physics_sites.npz", times=MIDPOINTS, **{
        key: xyz for key, (xyz, _) in sets.items()}, wall=wall_xyz,
        **{key: val[0] for key, val in patches.items()})
    rows, boundary, flux = [], [], []
    for name, model in models.items():
        def field(xyz, t):
            return predict(model, xyz, t, device, 4096)
        for region, (xyz, step) in sets.items():
            for ratio in (1., .5):
                h = step * ratio
                offsets = h[:, None, None]*np.eye(3)[None]
                stencil = np.concatenate((xyz, (xyz[:, None]+offsets).reshape(-1, 3),
                                          (xyz[:, None]-offsets).reshape(-1, 3)))
                for t in MIDPOINTS:
                    f = field(stencil, t)
                    y = f[:len(xyz)]
                    plus, minus = f[len(xyz):].reshape(2, len(xyz), 3, 4)
                    deriv = (plus - minus)/(2*h[:, None, None])
                    lap = (plus[:, :, :3] + minus[:, :, :3] - 2*y[:, None, :3]).sum(1) / h[:, None]**2
                    dt = .0001*ratio
                    ut = (field(xyz, t+dt)[:, :3] - field(xyz, t-dt)[:, :3])/(2*dt)
                    mom = ut + (deriv[:, :, :3]*y[:, :3, None]).sum(1) + deriv[:, :, 3] - NU*lap
                    div = np.trace(deriv[:, :, :3], axis1=1, axis2=2)
                    rows.append(dict(model=name, region=region, time_s=t, n=len(xyz),
                                     stencil_ratio=ratio, momentum_rms=np.sqrt((mom*mom).sum(1).mean()),
                                     divergence_rms=rms(div)))
        for t in MIDPOINTS:
            errors = {"wall_U": (field(wall_xyz, t)[:, :3]**2).sum(1)}
            flows = {}
            for patch, (xyz, normal, area) in patches.items():
                y = field(xyz, t)
                flows[patch] = (y[:, :3]*normal).sum(1).mean()*area
                if patch == "inlet":
                    target = profile.velocity_np(xyz[:, 0], xyz[:, 1], t)
                    errors["inlet_U"] = ((y[:, :3]-target)**2).sum(1)
                if patch.startswith("outlet"):
                    errors[patch+"_p"] = y[:, 3]**2
            boundary.extend(dict(model=name, condition=key, time_s=t, rms=np.sqrt(val.mean()))
                            for key, val in errors.items())
            reference = float(profile.flow(t))
            flux.append(dict(model=name, time_s=t, prescribed_m3_s=reference, **flows,
                             imbalance_outlet_m3_s=flows["inlet"]-flows["outlet1"]-flows["outlet2"],
                             **{f"imbalance_slice{i}_m3_s": flows["inlet"]-flows[f"slice{i}"]
                                for i in range(1, 5)}))
        print(f"Scored equation and boundary residuals for {name}", flush=True)
    write_rows(out/"physics_by_time.csv", rows)
    write_rows(out/"boundary_by_time.csv", boundary)
    write_rows(out/"flux_by_time.csv", flux)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs=3, action="append", default=[])
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=REPO.parent)
    parser.add_argument("--geometry", type=Path, default=REPO/"artifacts/efficient_geometry/sobol.npz")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.protocol:
        args.model += registered_models(args.protocol)
    if not args.model:
        parser.error("Specify --protocol or --model")
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    c_path = args.root/"results/grey"/C_RUN/"checkpoints/30000.pth"
    models = {"C": PhysicalC(c_path, args.root/"data/Aorta_ryzhov_01_refined", args.device).eval()}
    for name, loader, filename in args.model:
        mod, fn = loader.split(":")
        models[name] = getattr(importlib.import_module(mod), fn)(Path(filename), args.device)
    diagnostics(models, args.root, args.geometry, args.output, args.device)
