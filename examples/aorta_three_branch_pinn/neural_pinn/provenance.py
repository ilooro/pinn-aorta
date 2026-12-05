"""Verify the complete warm-start chain using recorded SHA-256 links."""
import argparse
from pathlib import Path

from ..neural10_data import REPO, read_json, sha, write_json


def collect(out):
    old = REPO / "artifacts/neural10_20261120"
    regular = read_json(old / "regular4/config.json")
    slope = read_json(old / "slopes_verified/config.json")
    jetdir = REPO / "artifacts/neural_mlp_20261123/jet_cold"
    jet = read_json(jetdir / "config.json")
    cold = read_json(jetdir / "cold_initialization_audit.json")
    links = {}

    def check(path, digest):
        path = Path(path)
        if not path.is_absolute():
            path = REPO / path
        if sha(path) != digest:
            raise ValueError(f"Training ancestor SHA mismatch: {path}")
        links[path.relative_to(REPO).as_posix()] = digest

    check(regular["options"]["layout"], regular["layout_sha256"])
    check(regular["options"]["data"], regular["data_sha256"])
    check(Path(regular["options"]["extra"]) / "manifest.json", regular["extra_manifest_sha256"])
    check(old / "regular4/fit_source.py", regular["source_sha256"])
    check(slope["options"]["start"], slope["start_sha256"])
    # Frozen fit source from commit 222165ee7baaaac0b2905e1432b2d8ace35f7b16.
    archived_slopes = Path(__file__).with_name("archive") / "neural10_slopes_20261120.py.txt"
    check(archived_slopes, slope["source_sha256"])
    for key in ("slopes", "layout", "collocation"):
        check(jet["options"][key], jet[key + "_sha256"])
    check(jetdir / "model.pt", cold["model_sha256"])
    if not (regular["frames"] == jet["model"]["frames"] == [410, 415, 420]
            and cold["matched_seeded_random_init_all_parameters"]
            and jet["options"]["cold"] and jet["teacher_sha256"] is None):
        raise ValueError("Unexpected times or initialization in the legacy chain")
    write_json(out, dict(verified=links, frames=regular["frames"], allowed_data_rows_per_frame=regular["observations_per_frame"],
        spatial_fit=regular["initialization"], spatial_regularization=regular["regularization"],
        temporal_slope_initialization=slope["hypothesis"], jet_seed=jet["options"]["seed"],
        jet_random_init_verified=cold["matched_seeded_random_init_all_parameters"],
        jet_pde_steps=jet["options"]["steps"], jet_collocation_sites=jet["n_pde"],
        solver_trajectory_used=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    collect(parser.parse_args().out)
