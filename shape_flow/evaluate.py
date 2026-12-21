"""Evaluate at external control sites after fitting. No target data enter training."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from .field import Reconstruction

FRAMES = (411, 412, 413, 414, 416, 417, 418, 419)


def relative(prediction, reference):
    ref = np.asarray(reference, dtype=np.float64)
    norm = np.linalg.norm(ref.ravel())
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Relative L2 requires a finite, nonzero reference norm")
    return float(100 * np.linalg.norm((prediction - ref).ravel()) / norm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("controls", type=Path)
    parser.add_argument("truth", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = Reconstruction(args.model, args.device)
    with np.load(args.controls, allow_pickle=False) as file:
        sites = file["sites"]
    rows = []
    for frame in FRAMES:
        with np.load(args.truth / f"{frame}.npz", allow_pickle=False) as f:
            y = f["native"]
        pred = model.query(sites, frame / 100)
        if y.shape != pred.shape or not np.isfinite(pred).all():
            raise ValueError(f"Bad shape or nonfinite predictions at {frame}")
        u = relative(pred[:, :3], y[:, :3])
        q = relative(pred[:, 3], y[:, 3])
        rows.append((frame, u, q, u < 10 and q < 10))
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame", "U_percent", "q_percent", "joint_under_10"])
        writer.writerows(rows)
    means = np.mean([row[1:3] for row in rows], axis=0)
    print(f"Mean relative L2  U={means[0]:.4f}%  q={means[1]:.4f}%")


if __name__ == "__main__":
    main()
