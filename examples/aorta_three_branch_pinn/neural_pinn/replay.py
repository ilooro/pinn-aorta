"""Replay a frozen run using the exact source versions recorded before training."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def compare(reference, actual):
    expected = torch.load(reference, weights_only=True, map_location="cpu")
    replayed = torch.load(actual, weights_only=True, map_location="cpu")
    if expected["kind"] != replayed["kind"] or expected["config"] != replayed["config"]:
        raise ValueError("Replay differs in model type or architecture")
    if expected["state"].keys() != replayed["state"].keys():
        raise ValueError("Replay has different tensor keys")
    mismatch = {}
    for key, tensor in expected["state"].items():
        other = replayed["state"][key]
        if tensor.shape != other.shape or tensor.dtype != other.dtype:
            raise ValueError(f"Tensor shape or dtype changed: {key}")
        if not torch.equal(tensor,other):
            diff = (tensor.double()-other.double()).abs()
            mismatch[key] = {"max_absolute":float(diff.max()),"rms":float(diff.square().mean().sqrt())}
    return {"bitwise_equal":not mismatch, "compared_tensors":len(expected["state"]),
            "differing_tensors":mismatch, "reference_sha256":sha(reference), "replay_sha256":sha(actual)}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference",type=Path,help="Original run containing model.pt, config.json and sources/")
    p.add_argument("out",type=Path,help="Fresh run directory or its interrupted replay")
    p.add_argument("--source",type=Path,help="Relocated copy of the original training initializer")
    p.add_argument("--stop-after",type=int,default=-1)
    p.add_argument("--resume",action="store_true")
    cli=p.parse_args()
    if cli.out.resolve()==cli.reference.resolve():
        raise ValueError("Replay destination must differ from reference")
    recipe=json.loads((cli.reference/"config.json").read_text())
    freeze=json.loads((cli.reference/"freeze.json").read_text())
    if sha(cli.reference/"model.pt")!=freeze["model_sha256"] or sha(cli.reference/"config.json")!=freeze["config_sha256"]:
        raise ValueError("Reference differs from frozen model or configuration")
    source=(cli.reference/"sources").resolve()
    files=recipe["training_code"]
    if not {"field.py","train.py","decoder.py"} <= files.keys() <= {"field.py","train.py","decoder.py","cap_gate.py"}:
        raise ValueError("Unexpected source manifest")
    for name,digest in files.items():
        if sha(source/name)!=digest:
            raise ValueError(f"Archived source mismatch: {name}")
    # Archived sources use relative imports from their original example package.
    package=importlib.import_module("examples.navier_stokes_aorta.neural_pinn")
    package.__path__=[str(source),*package.__path__]
    trainer=importlib.import_module(".train",package.__name__)
    if Path(trainer.__file__).resolve()!=source/"train.py":
        raise RuntimeError("Archived trainer failed to load")
    args=dict(recipe["options"])
    args["source"] = cli.source or Path(args["source"])
    if sha(args["source"])!=recipe["source_sha256"]:
        raise ValueError("Original initializer digest mismatch")
    trainer.main(SimpleNamespace(**args,out=cli.out,resume=cli.resume,stop_after=cli.stop_after))
    if (cli.out/"model.pt").is_file():
        report=compare(cli.reference/"model.pt",cli.out/"model.pt")
        (cli.out/"reproducibility.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        print("Compared",report["compared_tensors"],"bitwise equal",report["bitwise_equal"],
              "different tensors",len(report["differing_tensors"]),flush=True)


if __name__=="__main__":
    main()
