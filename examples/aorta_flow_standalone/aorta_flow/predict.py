import argparse
from pathlib import Path

import numpy as np
import torch

from .model import load_model


@torch.inference_mode()
def predict(model, xyzt, device="cpu", batch_size=2048):
    xyzt = np.asarray(xyzt, dtype=np.float32)
    if xyzt.ndim != 2 or xyzt.shape[1] != 4 or not np.isfinite(xyzt).all():
        raise ValueError("Expected a finite N x 4 array of x, y, z, t")
    if np.any((xyzt[:, 3] < np.float32(4.10)) | (xyzt[:, 3] > np.float32(4.20))):
        raise ValueError("Time must be in [4.10, 4.20] s")
    fields = np.empty_like(xyzt)
    for start in range(0, len(xyzt), batch_size):
        batch = slice(start, start + batch_size)
        fields[batch] = model(torch.as_tensor(xyzt[batch], device=device)).cpu().numpy()
    return fields


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("weights/model.pt"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--point", type=float, nargs=4, metavar=("X", "Y", "Z", "T"))
    source.add_argument("--input", type=Path, help="N x 4 .npy file")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.input and args.out is None:
        parser.error("--input requires --out")
    torch.set_num_threads(2)
    xyzt = [args.point] if args.point is not None else np.load(args.input, allow_pickle=False)
    result = predict(load_model(args.model, args.device), xyzt, args.device)
    if args.out is None:
        print(*result[0])
    else:
        np.save(args.out, result)


if __name__ == "__main__":
    main()
