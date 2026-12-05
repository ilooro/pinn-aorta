import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .model import load_model


@torch.inference_mode()
def evaluate(model, data, device, batch_size=2048):
    frames = range(410, 421)
    sets = ("native_lumen", "native_wall", "projected_test")
    with np.load(data / "points.npz", allow_pickle=False) as coords:
        positions = {key: coords[key] for key in sets}
    targets = {name: {} for name in sets}
    for frame in frames:
        with np.load(data / f"frame_{frame}.npz", allow_pickle=False) as fields:
            for name in sets:
                field = fields[name].astype(np.float64)
                if field.shape != (len(positions[name]), 4) or not np.isfinite(field).all():
                    raise ValueError(f"Invalid reference field {name} at {frame}")
                targets[name][frame] = field
    for name, xyz in positions.items():
        squares = np.zeros((len(frames), 4), dtype=np.float64)
        for offset in range(0, len(xyz), batch_size):
            section = slice(offset, offset + batch_size)
            x = torch.as_tensor(xyz[section], device=device, dtype=torch.float32)
            features = model.encode(x)
            for index, frame in enumerate(frames):
                t = x.new_full((len(x),), frame / 100)
                pred = model.decode(features, t).cpu().numpy().astype(np.float64)
                if not np.isfinite(pred).all():
                    raise ValueError(f"Nonfinite prediction at {frame}")
                truth = targets[name][frame][section]
                error = (pred - truth) ** 2
                norm = truth**2
                squares[index] += [
                    error[:, :3].sum(),
                    norm[:, :3].sum(),
                    error[:, 3].sum(),
                    norm[:, 3].sum(),
                ]
        for frame, (eu, nu, ep, np_) in zip(frames, squares):
            yield {
                "region": name,
                "time_s": frame / 100,
                "n": len(xyz),
                "velocity_pct": 100 * np.sqrt(eu / nu),
                "pressure_pct": 100 * np.sqrt(ep / np_),
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("weights/model.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/evaluation"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    rows = list(evaluate(load_model(args.model, args.device), args.data, args.device))
    with args.out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
