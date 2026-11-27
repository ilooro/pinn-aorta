"""Combine inter-grid and viscous PINN corrections on the same native trajectory."""
import argparse
from collections import OrderedDict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .target_hybrid_pinn import REPO, check_components, digest, load_model as load_hybrid, repo_path
from .target_neural_viscous import DirectionalCorrection


class CombinedVelocity(torch.nn.Module):
    def __init__(self, hybrid, archives, network, fraction):
        super().__init__()
        self.hybrid = hybrid
        self.corrections = [DirectionalCorrection(REPO/path, network) for path in archives]
        self.fraction = fraction
        self.cache = OrderedDict()

    @property
    def base(self):
        return self.hybrid.base

    @torch.inference_mode()
    def forward(self, xyzt):
        interpolated = self.hybrid(xyzt)
        query = xyzt.detach().cpu().numpy()
        xyz = np.ascontiguousarray(query[:, :3])
        t = query[:, 3].astype(float)
        raw = self.base.fields(xyz, t)[:, :3]
        # Algebraically this is raw + fraction*(hybrid - raw) + delta_visc.
        xkey = (len(xyz), hashlib.blake2b(xyz, digest_size=16).digest())
        if xkey not in self.cache:
            d = self.base.anchor.wall.depths(xyz)
            self.cache[xkey] = d, [c.slope.spatial(xyz, d) for c in self.corrections]
            if len(self.cache) > 48:
                self.cache.popitem(last=False)
        self.cache.move_to_end(xkey)
        d, vectors = self.cache[xkey]
        tt = np.where(abs(t-np.round(t, 2)) < 3e-7, np.round(t, 2), t)
        interval = np.clip(np.searchsorted(self.base.ts, tt, side="right")-1, 0, len(vectors)-1)
        viscous = np.zeros_like(raw)
        for j, (network, vectors_j) in enumerate(zip(self.corrections, vectors)):
            select = np.where(interval == j)[0]
            if len(select):
                s = np.clip((tt[select]-self.base.ts[j])/np.diff(self.base.ts)[j], 0, 1)
                args = [torch.as_tensor(w, dtype=torch.float32) for w in (xyz[select], d[select], s)]
                scale = network.net(*args).numpy()*(4*s*(1-s))[:, None]
                viscous[select] = vectors_j[select]*scale
        base = torch.as_tensor(raw, dtype=xyzt.dtype, device=xyzt.device)
        return torch.lerp(base, interpolated, self.fraction)+torch.as_tensor(viscous, device=xyzt.device)


def load_model(checkpoint, device="cpu"):
    spec = json.loads(Path(checkpoint).read_text(encoding="utf-8-sig"))
    check_components(dict(components=spec["dependencies"]))
    model = load_hybrid(REPO/spec["hybrid"], device)
    model.velocity = CombinedVelocity(model.velocity, spec["archives"], REPO/spec["viscous"], spec["fraction"])
    return model.eval()


def pack(hybrid, viscous, fraction, out):
    cfg = torch.load(hybrid, map_location="cpu", weights_only=True)["config"]
    vis_cfg = viscous.parent/"config.json"
    visc = json.loads(vis_cfg.read_text(encoding="utf-8-sig"))
    if visc["frames"] != cfg["frames"] or not 0 < fraction <= 1:
        raise ValueError("Combined models need identical observed frames and a positive physical relaxation")
    spec = json.loads((REPO/cfg["velocity"]).read_text(encoding="utf-8-sig"))
    if [part["run"] for part in visc["segments"]] != spec["runs"]:
        raise ValueError("Both corrections must refer to the same base trajectory")
    archives = [part["archive"] for part in visc["segments"]]
    dependencies = dict(cfg["components"])
    for path in [hybrid, viscous, vis_cfg, Path(__file__), *(REPO/p for p in archives),
                 *(Path(__file__).with_name(f) for f in ("target_hybrid_pinn.py", "target_neural_native_slopes.py",
                                                         "target_neural_viscous.py", "target_wall_shift.py"))]:
        dependencies[repo_path(path)] = digest(path)
    check_components(dict(components=dependencies))
    with out.open("x", encoding="utf-8") as stream:
        json.dump(dict(hybrid=repo_path(hybrid), viscous=repo_path(viscous), fraction=fraction, archives=archives,
                       dependencies=dependencies), stream, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hybrid", type=Path, required=True)
    p.add_argument("--viscous", type=Path, required=True)
    p.add_argument("--fraction", type=float, default=.5)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    pack(args.hybrid, args.viscous, args.fraction, args.output)
