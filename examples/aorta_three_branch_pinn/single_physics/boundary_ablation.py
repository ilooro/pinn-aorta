"""Measure each geometric boundary multiplier with the trained weights fixed."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ..neural10_data import sha, write_json
from ..neural_mlp_jet import NeuralJet
from ..simplified.field import load_model


@torch.no_grad()
def measure(checkpoint, geometry, out):
    torch.set_num_threads(2)
    net = load_model(checkpoint)
    vertices = net.cap.vertices.numpy()
    centroids = vertices[net.cap.faces.numpy()].astype("f8").mean(1).astype("f4")
    with np.load(geometry) as surface:
        wall = surface["wall_xyz"][:4096]
    result = {}
    for name, points in (("wall_U_m_s", wall), ("outlet_p_m2_s2", np.vstack((vertices, centroids)))):
        sums = np.zeros((11, 2))
        for start in range(0, len(points), 256):
            xyz = torch.from_numpy(points[start:start+256]).float()
            features = net.encode(xyz)
            for i, frame in enumerate(range(410, 421)):
                t = torch.full((len(xyz),), frame / 100, dtype=torch.float64)
                ungated_p = NeuralJet.decode(net, features, t)
                if name == "wall_U_m_s":
                    gated = ungated_p[:, :3]
                    bare = gated / torch.tanh(features["depth"] / .00045)[:, None]
                else:
                    bare = ungated_p[:, 3]
                    gated = bare * features["pressure_gate"]
                sums[i] += [v.double().square().sum().item() for v in (bare, gated)]
        rms = np.sqrt(sums / len(points))
        result[name] = dict(n=len(points), without_multiplier_rms=rms[:, 0].tolist(),
                            with_multiplier_rms=rms[:, 1].tolist())
    write_json(out, dict(model_sha256=sha(checkpoint), frames=list(range(410, 421)), results=result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint", "geometry", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    measure(a.checkpoint, a.geometry, a.out)
