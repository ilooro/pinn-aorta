"""Independent field-free SI checks of a frozen PINN, including individual outlet boundary conditions."""
import argparse
import importlib
import json
from pathlib import Path
import re

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from .efficient_evaluate import REPO, PhysicalC, digest, predict, write_rows
from .inlet_profile import ContinuousInletProfile
from .three_frame_prepare import read_mesh
from .target_evaluate import DATA, path_for


PROBES = REPO / "artifacts/target10/final/physics/sites.npz"
PROBES_SHA = "97f86e9122b94b1079066196c0235b3838b3c387ab8959500b7ae917bc4cb8ee"
DT = .00016


def rms(z):
    return float(np.sqrt(np.mean(z*z if z.ndim == 1 else np.sum(z*z,axis=1))))


@torch.inference_mode()
def probe_residuals(model, device, n, nu):
    if digest(PROBES) != PROBES_SHA:
        raise ValueError("Historical independent physics probe coordinates changed")
    result = {"sites_sha256":PROBES_SHA, "sites":str(PROBES.relative_to(REPO)),
              "samples_per_region":n, "nu_m2_s":nu, "temporal_arm_s":DT}
    def fields(x,t):
        xyzt = torch.as_tensor(np.column_stack((x,t)), device=device, dtype=torch.float32)
        y = model(xyzt).detach().cpu().double().numpy()
        if not np.isfinite(y).all() or y.shape != (len(x),4):
            raise ValueError("Invalid predictions on independent PDE stencil")
        return y
    with np.load(PROBES) as data:
        for tag in ("volume","layer"):
            x,t,h = [data[tag+"_"+key][:n] for key in ("xyz","times","h")]
            y = fields(x,t)
            offset = np.eye(3)[None]*h[:,None,None]
            plus = fields((x[:,None]+offset).reshape(-1,3), t.repeat(3)).reshape(n,3,4)
            minus = fields((x[:,None]-offset).reshape(-1,3), t.repeat(3)).reshape(n,3,4)
            gradient = (plus-minus)/(2*h[:,None,None])
            diff = nu*((plus[:,:,:3]-y[:,None,:3])+(minus[:,:,:3]-y[:,None,:3])).sum(1)/h[:,None]**2
            ut = (fields(x,t+DT)[:,:3]-fields(x,t-DT)[:,:3])/((t+DT)-(t-DT))[:,None]
            adv = (y[:,:3,None]*gradient[:,:,:3]).sum(1)
            gradp = gradient[:,:,3]
            mom = ut+adv+gradp-diff
            div = np.trace(gradient[:,:,:3],axis1=1,axis2=2)
            normalization = sum(rms(z)**2 for z in (ut,adv,gradp,diff))**.5
            result[tag] = {"momentum_rms_m_s2":rms(mom),"divergence_rms_per_s":rms(div),
                           "acceleration_rms_m_s2":rms(ut),"advection_rms_m_s2":rms(adv),
                           "pressure_gradient_rms_m_s2":rms(gradp),"diffusion_rms_m_s2":rms(diff),
                           "momentum_rms_over_quadrature_rms_of_terms":rms(mom)/normalization if normalization else None}
    return result


def uniform_surface(part, n, rng):
    # The reader disables all PointData/CellData. Only the first allowed mesh
    # supplies triangle coordinates and topology. Each draw is area weighted.
    path = REPO.parent / f"plots/source_dense_4.10_4.20/{part}/source_4.10.vtp"
    mesh = read_mesh(path).triangulate()
    tri = mesh.points[mesh.faces.reshape(-1,4)[:,1:]].astype(float)
    measure = np.linalg.norm(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]), axis=1)
    ids = rng.choice(len(tri), n, p=measure/measure.sum())
    radial = np.sqrt(rng.random((n,1)))
    angle = rng.random((n,1))
    weights = np.column_stack((1-radial,radial*(1-angle),radial*angle))
    xyz = (weights[:,:,None]*tri[ids]).sum(1).astype("f4")
    return xyz, ids, weights


def audit(args):
    freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
    for entry in (freeze["config"], *freeze["dependencies"]):
        path_for(entry)
    args.output.mkdir(parents=True,exist_ok=False)
    checkpoint = path_for(freeze["checkpoint"])
    if freeze["model"] == "C" and freeze["loader"] == "PhysicalC":
        model = PhysicalC(checkpoint, DATA, args.device)
    else:
        module, fn = freeze["loader"].split(":")
        model = getattr(importlib.import_module(module),fn)(checkpoint,args.device)
    if hasattr(model,"eval"):
        model.eval()
    geom = REPO.parent / "data/Aorta_ryzhov_01_refined/inlet/cont_param/transportProperties"
    inlet = ContinuousInletProfile(geom)
    viscosity = float(re.search(r"\bnu\s+\[[^\]]+\]\s+([^;]+);", geom.read_text()).group(1))
    physics = probe_residuals(model,args.device,args.n,viscosity)
    physics["freeze_sha256"] = digest(args.freeze)
    (args.output/"metrics.json").write_text(json.dumps(physics,indent=2,allow_nan=False),encoding="utf-8")
    rng = np.random.default_rng(202611201)
    rows, sites = [], {}
    n = args.n
    for part in ("aortaWall", "inlet", "outlet1", "outlet2"):
        xyz, ids, weights = uniform_surface(part, n, rng)
        sites[part+"_xyz"], sites[part+"_tri"], sites[part+"_weights"] = xyz, ids, weights
        for frame in range(410,421):
            t = frame/100
            y = predict(model,xyz,t,args.device,2048)
            row = dict(patch=part,frame_id=frame,time_s=t,n=n,U_error_rms_m_s=None,U_relative_pct=None,
                       max_U_error_m_s=None,p_rms_m2_s2=None,max_abs_p_m2_s2=None)
            if part.startswith("outlet"):
                p = y[:,3]
                row.update(p_rms_m2_s2=float(np.sqrt(np.mean(p*p))), max_abs_p_m2_s2=float(abs(p).max()))
            else:
                u = y[:,:3]
                ref = inlet.velocity_np(xyz[:,0],xyz[:,1],t) if part=="inlet" else np.zeros_like(u)
                err = np.linalg.norm(u-ref,axis=1)
                row.update(U_error_rms_m_s=float(np.sqrt(np.mean(err*err))), max_U_error_m_s=float(err.max()))
                if part=="inlet":
                    row["U_relative_pct"] = float(100*np.linalg.norm(u-ref)/np.linalg.norm(ref))
            rows.append(row)
    np.savez_compressed(args.output/"boundary_sites.npz",**sites)
    write_rows(args.output/"boundary_by_frame.csv",rows)
    summary = {"seed":202611201, "frames":list(range(410,421)), "n_area_weighted_samples_per_patch":n,
               "inlet_law_sha256":digest(geom), "sites_sha256":digest(args.output/"boundary_sites.npz"),
               "source_geometry_frame":410,
               "wall_max_speed_m_s": max(r["max_U_error_m_s"] for r in rows if r["patch"]=="aortaWall"),
               "inlet_worst_relative_pct": max(r["U_relative_pct"] for r in rows if r["patch"]=="inlet"),
               "max_outlet_rms_m2_s2": {part:max(r["p_rms_m2_s2"] for r in rows if r["patch"]==part)
                                        for part in ("outlet1","outlet2")}}
    (args.output/"boundary_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(summary,indent=2), flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", type=Path, required=True, help="A neural10_eval candidate freeze.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--n", type=int, default=384, help="Number of independent sites per zone and boundary patch")
    a=p.parse_args()
    if not 1 <= a.n <= 384:
        p.error("--n must be in [1,384]")
    torch.set_num_threads(2)
    with threadpool_limits(2):
        audit(a)
