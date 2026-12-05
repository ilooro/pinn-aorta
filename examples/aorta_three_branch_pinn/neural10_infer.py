"""Infer physical u,v,w,p from only one PINN checkpoint and supplied SI coordinates."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def guard(checkpoint, coordinates, output):
    """Disallow workspace data reads, extra numerical assets and external solvers in this process."""
    root = Path(__file__).resolve().parents[3]
    permitted = {p.resolve() for p in (checkpoint, coordinates, output) if p is not None}
    reads = set()
    extensions = {".npy", ".npz", ".pt", ".pth", ".ckpt", ".vtu", ".vtp", ".vtk", ".foam",
                  ".h5", ".hdf5", ".csv", ".parquet", ".stl", ".vti"}

    def audit(event, args):
        if event in {"os.system", "subprocess.Popen", "os.spawn", "socket.connect"}:
            raise PermissionError("External process/network access during inference: " + event)
        if event != "open" or not isinstance(args[0], (str,bytes,Path)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if path in permitted:
            reads.add(path.name)
            return
        if path.is_relative_to(root) and path.suffix.lower() not in {".py", ".pyc", ".pyd", ".dll"}:
            raise PermissionError(f"Undeclared workspace asset during inference: {path}")
        if path.suffix.lower() in extensions and not path.is_relative_to(Path(sys.prefix)):
            raise PermissionError(f"Undeclared numerical asset during inference: {path}")

    sys.addaudithook(audit)
    return reads


def run(args):
    if args.out.exists():
        raise FileExistsError(f"Prediction file already exists: {args.out}")
    if args.out.suffix.lower() != ".npy":
        raise ValueError("Prediction output requires a .npy extension")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    record = {"checkpoint_sha256": sha(args.checkpoint), "device": args.device}
    reads = guard(args.checkpoint, args.input, args.out) if args.verify_autonomy else None
    module, fn = args.loader.split(":")
    model = getattr(importlib.import_module(module), fn)(args.checkpoint, args.device)
    if hasattr(model, "eval"):
        model.eval()
    points = (np.load(args.input, allow_pickle=False) if args.input else np.asarray(args.point))
    if points.ndim != 2 or points.shape[1] != 4 or not len(points) or not np.isfinite(points).all():
        raise ValueError("Expected a finite nonempty N by 4 array of x,y,z,t in metres/seconds")
    if np.any((points[:,3] < np.float32(4.10)) | (points[:,3] > np.float32(4.20)+2.5e-7)):
        raise ValueError("Times must belong to the supported 4.10–4.20 s interval")
    result = np.empty((len(points), 4), np.float32)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode():
        for start in range(0,len(points),args.batch_size):
            part = slice(start, min(start+args.batch_size, len(points)))
            tensor = torch.as_tensor(points[part], dtype=torch.float32, device=args.device)
            value = model(tensor).detach().cpu().numpy()
            if value.shape != result[part].shape or not np.isfinite(value).all():
                raise ValueError("Invalid predicted velocity or pressure")
            result[part] = value
    with args.out.open("xb") as stream:
        np.save(stream, result, allow_pickle=False)
    record.update(points=len(points), columns=["u_m_s","v_m_s","w_m_s","p_m2_s2"],
                  output_sha256=sha(args.out), external_assets_guarded=reads is not None)
    if reads is not None:
        record["accessed_declared_files"] = sorted(reads)
    print(json.dumps(record, indent=2))


def main(default_loader="examples.aorta_three_branch_pinn.neural_pinn.field:load_model"):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--loader", default=default_loader)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--input", type=Path, help="N by 4 .npy array of physical xyz and seconds")
    source.add_argument("--point", nargs=4, type=float, action="append", metavar=("X","Y","Z","T"))
    p.add_argument("--out", type=Path, required=True, help="New .npy file of physical uvwp")
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--verify-autonomy", action="store_true",
                   help="Block reads of external data assets, network connections and child processes")
    a = p.parse_args()
    if a.batch_size < 1:
        p.error("--batch-size must be positive")
    run(a)


if __name__ == "__main__":
    main()
