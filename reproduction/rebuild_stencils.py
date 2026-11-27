"""Rebuild the two registered noisy-training stencil archives from geometry alone."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import numpy as np
import torch

from examples.navier_stokes_aorta.neural10_data import REPO, SOURCE, read_json, verify
from examples.navier_stokes_aorta.neural10_model import CubicGrid, LocalFlow
from examples.navier_stokes_aorta.neural10_stencil import validate_stencils


JET_SHA = "ac1a673b7b2dbb94dc5f2637b6fca7eb9a04dde320999ff8b49dfe489dfa9952"
SLOPE_SHA = "a1097b7f928a1e25404b4485cb6285ae71bc929e617ed1060f1e074afa552f3f"
LAYOUT_SHA = "b4a7f4c236ef14a48b2b5859bfd31d85d573735dffe2f6cc481d37e5de4c074c"


def write_checked(path, expected, arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        verify(path, expected)
        return
    with NamedTemporaryFile(dir=path.parent, prefix=path.stem+"_", suffix=".npz", delete=False) as target:
        temp = Path(target.name)
    try:
        np.savez_compressed(temp, **arrays)
        verify(temp, expected)
        try:
            temp.rename(path)
        except FileExistsError:
            verify(path, expected)
    finally:
        temp.unlink(missing_ok=True)


def depths(wall, xyz, chunks, device):
    with torch.no_grad():
        distances = [LocalFlow.depth(wall, torch.as_tensor(s, dtype=torch.float32, device=device))
                     for s in np.array_split(xyz, chunks)]
        return torch.cat(distances).cpu().numpy()


def jet_active(grid, xyz, h, outlet, lo, hi, device):
    """Union of nonzero stencil basis columns plus the outlet pressure operator."""
    active = np.zeros(grid.size, dtype=bool)

    def mark(points, outlet_operator=False):
        for start in range(0, len(points), 1024):
            x = torch.as_tensor(points[start:start + 1024], dtype=torch.float32, device=device)
            ids, weights = grid(x)
            if not outlet_operator:
                z = x[:, 2]
                window = ((z-lo)/.008).clamp(0, 1)*((hi-z)/.008).clamp(0, 1)
                weights *= (window.square()*(3-2*window))[:, None]
                ids = ids[weights != 0]
            active[ids.cpu().numpy()] = True

    mark(xyz)
    for axis in range(3):
        off = np.zeros_like(xyz)
        off[:, axis] = h
        mark(xyz+off)
        mark(xyz-off)
    # Original unmodified CSR outlet pressure rows retain all 64 column IDs,
    # including explicit zeros outside the jet. Inlet velocity is zero there.
    mark(outlet, outlet_operator=True)
    return np.flatnonzero(active).astype(np.int32)


def rebuild(out, layout, device):
    verify(layout, LAYOUT_SHA)
    layout_target = out/"jet_verified/config.json"
    layout_target.parent.mkdir(parents=True, exist_ok=True)
    if not layout_target.exists():
        with layout_target.open("xb") as target:
            target.write(layout.read_bytes())
    verify(layout_target, LAYOUT_SHA)
    cfg = read_json(layout)["model"]
    if cfg["frames"] != [410, 415, 420]:
        raise ValueError("Unexpected layout")
    torch.set_num_threads(2)
    with np.load(SOURCE/"data/geometry.npz", allow_pickle=False) as g:
        faces = g["wall_faces"]
        if faces.ndim == 1 or faces.shape[1] == 4:
            faces = faces.reshape(-1, 4)
            if not (faces[:, 0] == 3).all():
                raise ValueError("Expected a triangulated wall")
            faces = faces[:, 1:]
        wall = SimpleNamespace(
            _wall_tree=None,
            wall_vertices=torch.as_tensor(g["wall_vertices"], dtype=torch.float32, device=device),
            wall_faces=torch.as_tensor(faces, dtype=torch.int32, device=device),
        )
        bulk, layer, inlet, outlet = (g[key] for key in ("bulk_xyz", "layer_xyz", "inlet_xyz", "outlet_xyz"))
    with np.load(SOURCE/"dense/spatial_ids.npz", allow_pickle=False) as g:
        native = g["xyz"]

    rng = np.random.default_rng(201145)
    x = np.vstack((native[rng.choice(len(native), 24000, replace=False)], bulk))
    d = depths(wall, x, len(x)//1024+1, device)
    cap = np.minimum(abs(x[:, 2]-inlet[:, 2].mean()), np.maximum(2e-6, x[:, 2]+.1323))
    h = np.clip(.4*np.minimum(d, cap), 2e-7, .0006)
    valid, h, _ = validate_stencils(x, h)
    write_checked(out/"slopes_verified/collocation.npz", SLOPE_SHA,
                  dict(xyz=x[valid], h=h[valid], known_times=np.asarray(cfg["frames"], dtype=float)/100))

    rng = np.random.default_rng(201135)
    lo, hi = cfg["zlo"], cfg["zhi"]

    def sample(points, count):
        available = points[(points[:, 2] > lo) & (points[:, 2] < hi)]
        return available[rng.choice(len(available), min(len(available), count), replace=False)]

    x = np.vstack((sample(bulk, 14000), sample(native, 38000), sample(layer, 2000)))
    ix = inlet[rng.choice(len(inlet), 1024, replace=False)]
    ox = outlet[rng.choice(len(outlet), 1024, replace=False)]
    d = depths(wall, x, max(1, len(x)//1024), device)
    cap = np.minimum(abs(x[:, 2]+.0005), np.maximum(.000005, x[:, 2]+.1323))
    h = np.clip(.4*np.minimum(d, cap), 2e-7, .00055).astype("f4")
    valid, h, _ = validate_stencils(x, h)
    x, h = x[valid], h[valid]
    grid = CubicGrid(cfg["coarse_origin"], cfg["coarse_shape"], cfg["coarse_spacing"]).to(device)
    active = jet_active(grid, x, h, ox, lo, hi, device)
    write_checked(out/"jet_verified/collocation.npz", JET_SHA,
                  dict(xyz=x, h=h, inlet=ix, outlet=ox, active=active))


if __name__ == "__main__":
    default = REPO/"artifacts/neural10_20261120"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=default)
    parser.add_argument("--layout", type=Path, default=Path(__file__).with_name("jet_layout.json"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    rebuild(args.out, args.layout, args.device)
    print(f"Verified both registered spatial stencils in {args.out}.")
