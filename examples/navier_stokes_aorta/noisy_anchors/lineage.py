"""Verify noisy-only predecessors of one selected checkpoint by content hash."""
import argparse
from pathlib import Path

from ..neural10_data import read_json, sha, verify, write_json


def lineage(run, selected):
    noisy = {sha(path):path for path in run.glob("data*/manifest.json")}
    by_hash = {}
    for path in run.glob("*/freeze.json"):
        freeze = read_json(path)
        if freeze.get("model_sha256") and (path.parent/"config.json").is_file():
            by_hash.setdefault(freeze["model_sha256"],[]).append(path.parent)
    verified = {}
    def visit(directory):
        f=read_json(directory/"freeze.json")
        digest=f["model_sha256"]
        if digest in verified:
            return
        inp = f["noisy_manifest_sha256"]
        if inp not in noisy:
            raise ValueError(f"Unrecognized observations in {directory}")
        weights=next((directory/file for file in ("model.pt","anchors.pt") if (directory/file).is_file()),None)
        if not weights:
            raise FileNotFoundError(directory)
        verify(weights,digest)
        verify(directory/"config.json",f["config_sha256"])
        config=read_json(directory/"config.json")
        parents=set()
        parents.update(f.get("parent_model_sha256",[]))
        if "source_sha256" in f:
            parents.add(f["source_sha256"])
        for name in ("velocity_sha256","pressure_sha256"):
            if name in config:
                parents.add(config[name])
        if not parents and config.get("checkpoint_inputs")!=[]:
            raise ValueError(f"Cannot establish starting weights in {directory}")
        verified[digest]=dict(directory=directory.name,checkpoint=weights.name,sha256=digest,
                              config_sha256=f["config_sha256"],measurement_sha256=inp,parents=sorted(parents))
        for parent in parents:
            if parent not in by_hash:
                raise ValueError(f"Missing frozen predecessor {parent} of {directory}")
            if inp not in {read_json(d/"freeze.json")["noisy_manifest_sha256"] for d in by_hash[parent]}:
                raise ValueError("Observation lineage mismatch")
            # Multiple stages can be bitwise identical (e.g. a zero correction).
            visit(next(d for d in by_hash[parent] if read_json(d/"freeze.json")["noisy_manifest_sha256"]==inp))
    visit(selected)
    return dict(selected=selected.name,stages=list(verified.values()),
                observations={k:v.parent.name for k,v in noisy.items() if k in {s["measurement_sha256"] for s in verified.values()}})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path)
    p.add_argument("selected",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    write_json(a.out,lineage(a.run,a.selected))
