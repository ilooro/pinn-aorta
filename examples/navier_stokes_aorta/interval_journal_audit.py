"""Independently validate clean training journals, FD stencils and observation pair reserves."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .three_frame_prepare import DATA, EDGES, MODES, NATIVE, OUTPUT, REPO, read_mesh, sha, wall_dist


def check_split(data):
    reserve = torch.load(DATA/"index/test_indices_n100k_101t.pth", weights_only=True, map_location="cpu")
    with np.load(data/"spatial_ids.npz") as src:
        ids = dict(src)
    with np.load(DATA/"near_wall_c/validation_geometry.npz") as x:
        native_test = x["vertex_ids"]
    with np.load(REPO/"artifacts/efficient_geometry/sobol.npz") as x:
        sobol_support = np.unique(x["ids"][x["weights"] != 0])
    result = {}
    for kind, official in (("native", native_test), ("projected", reserve["t4.10"].numpy())):
        train, dev = ids[kind + "_ids"], ids["dev_" + kind + "_ids"]
        overlaps = [len(np.intersect1d(a,b)) for a,b in ((train,dev),(train,official),(dev,official))]
        if any(overlaps):
            raise ValueError(f"{kind}: direct pair overlap {overlaps}")
        result[kind] = dict(fit=len(train), development=len(dev), official=len(official),
                            direct_fit_dev=overlaps[0], direct_fit_official=overlaps[1], direct_dev_official=overlaps[2])
    result["native_fit_vertices_in_official_sobol_interpolation_support"] = len(
        np.intersect1d(ids["native_ids"], sobol_support))
    return ids, result


def stencil_check(reserves, geom, ids, mesh, wall):
    outcome, bands = {}, {}
    for kind in ("bulk", "layer"):
        pool = reserves[kind+"_id"]
        xyz = geom[kind+"_xyz"][pool].astype("f4")
        h = reserves[kind+"_h_m"].astype("f4")
        offsets = np.eye(3, dtype=np.float32)[None] * h[:,None,None]
        points = np.concatenate([xyz[:,None], xyz[:,None]+offsets, xyz[:,None]-offsets], axis=1)
        inside = mesh.find_containing_cell(points.reshape(-1,3)).reshape(len(pool),7) >= 0
        if kind == "layer":
            depth = ids["layer_depth"][pool]
        else:
            depth = wall_dist(xyz, wall)
        bands[kind] = np.digitize(depth, EDGES)
        outcome[kind] = dict(centres=len(pool), checked_spatial_sites=int(inside.size),
                             all_inside_4_10=bool(inside.all()), outside_sites=int((~inside).sum()),
                             outside_geometry_site_ids=pool[(~inside).any(1)].tolist(),
                             min_h_m=float(h.min()), max_h_m=float(h.max()),
                             centres_per_wall_band=np.bincount(bands[kind], minlength=7).tolist())
    return outcome, bands


def check_clock(values, forbidden, offset, dt_ranges):
    for delta in offset:
        points = values + np.float32(delta)
        lo, hi = float(points.min()), float(points.max())
        # Training and inference store physical seconds in IEEE float32.
        if lo < np.float32(4.1) or hi > np.float32(4.2):
            raise ValueError("Collocation or temporal arm outside the experiment")
        if np.min(np.abs(points[:,:,None] - forbidden)) <= 5e-7:
            raise ValueError("Found forbidden exact time or adjacent float32 alias")
        dt_ranges[:] = min(dt_ranges[0],lo), max(dt_ranges[1],hi)


def check_run(path, data, ids, mesh, wall, geom, spatial_cache):
    cfg = json.loads((path/"config.json").read_text())
    summary = json.loads((path/"fit.json").read_text())
    total = summary["steps"]
    mode = cfg["frames"]
    frames = tuple(cfg["frame_ids"])
    if frames != MODES[mode]:
        raise ValueError("Unexpected training frame IDs")
    directory = data/mode
    files = [directory/f"{kind}_{f}.npz" for kind in ("projected","native") for f in frames] + [data/"geometry.npz"]
    fingerprint = cfg["data_fingerprint"]
    if str((data/"stencil_mask.npz").resolve()) in fingerprint:
        files.append(data/"stencil_mask.npz")
        if cfg["dense_directory"]:
            files.extend(Path(cfg["dense_directory"])/f"native_{f}.npz" for f in frames)
    if {str(p.resolve()):sha(p) for p in files} != fingerprint:
        raise ValueError("Declared training dependencies differ from allowed labels or geometry")
    for source in [p for p in files if p.parent == directory]:
        with np.load(source) as z:
            kind, frame = source.stem.split("_")
            np.testing.assert_array_equal(z["point_id"], ids[kind+"_ids"])
            if not np.all(z["frame_id"] == int(frame)):
                raise ValueError("Invalid pair frame association")
    initial = torch.load(path/"initial.pt", map_location="cpu", weights_only=True)
    base = initial["base"]
    if initial["format"] != "aorta_interval_clean_v1" or "c" in base or tuple(base["frames"]) != frames:
        raise ValueError("Unexpected starting checkpoint genealogy")
    if cfg["dense_directory"]:
        dense = Path(cfg["dense_directory"])
        expected_sources = {f"native_{f}.npz":sha(dense/f"native_{f}.npz") for f in frames}
        if base["dense"]["sources"] != expected_sources:
            raise ValueError("Invalid auxiliary dense label sources")
    if sha(path/"initial.pt") != summary["initial_sha256"] or sha(path/"model.pt") != summary["model_sha256"]:
        raise ValueError("Checkpoint hash changed")
    del base, initial
    with np.load(path/"reserves.npz") as z:
        reserves = dict(z)
    key = hashlib.sha256(b"".join(reserves[k].tobytes() for k in sorted(reserves))).hexdigest()
    if key not in spatial_cache:
        spatial_cache[key] = stencil_check(reserves, geom, ids, mesh, wall)
    stencils, bands = spatial_cache[key]
    invalid_draws = dict(bulk=0,layer=0)
    if "stencil_mask.npz" in {p.name for p in files} and not all(v["all_inside_4_10"] for v in stencils.values()):
        raise ValueError(f"{path.name}: a registered geometry-safe stencil is outside the domain")
    fp = np.asarray([i/100 for i in range(410,421) if i not in frames], dtype=np.float32)
    time_ranges = [float("inf"),float("-inf")]
    nb = int(cfg["pde_each_step"] - cfg["pde_layer"])
    nl = int(cfg["pde_layer"])
    counts = dict(bulk=nb, layer=nl, proj=cfg["projected_batch"], native=cfg["native_batch"],
                  inlet=cfg["inlet_batch"], outlet=cfg["outlet_batch"], wall=cfg["wall_batch"])
    limits = {loc:len(reserves[loc+"_id"]) for loc in ("bulk","layer","wall","inlet","outlet")}
    limits.update(proj=len(ids["projected_ids"]),native=len(ids["native_ids"]))
    band_counts = {name: np.zeros(7,np.int64) for name in ("bulk","layer")}
    labels = {loc:np.zeros(len(frames),np.int64) for loc in ("proj","native")}
    next_step = 1
    for file in sorted(path.glob("batches_*.npz")):
        _, l, r = file.stem.split("_")
        start,end = int(l),int(r)
        if start > total:
            continue
        if start != next_step or end > total:
            raise ValueError(f"{path}: invalid journal step coverage {start}-{end}")
        steps = end-start+1
        with np.load(file) as z:
            for loc,n in counts.items():
                a = z[loc]
                if a.shape != (steps,n) or a.min() < 0 or a.max() >= limits[loc]:
                    raise ValueError("Invalid batch IDs or size")
                if loc in bands:
                    band_counts[loc] += np.bincount(bands[loc][a].ravel(),minlength=7)
                    invalid_draws[loc] += int(np.isin(reserves[loc+"_id"][a], stencils[loc]["outside_geometry_site_ids"]).sum())
                if loc in labels:
                    f = z[loc+"_frame"]
                    if f.shape != a.shape or f.min() < 0 or f.max() >= len(frames):
                        raise ValueError("Invalid projected or native frame")
                    labels[loc] += np.bincount(f.ravel(),minlength=len(frames))
            for loc in ("pde", "wall", "inlet", "outlet"):
                t = z[loc+"_times"]
                if t.dtype != np.float32 or t.shape != (steps,(nb+nl) if loc == "pde" else counts[loc]):
                    raise ValueError("Incorrect time journal")
                d = cfg["temporal_fd_s"]
                check_clock(t, fp, (0,d,-d) if loc == "pde" else (0,), time_ranges)
        next_step = end+1
    if next_step != total+1:
        raise ValueError("Incomplete step coverage")
    resumed = torch.load(path/"resume.pt", map_location="cpu", weights_only=True)
    counter = set(int(v["step"]) for v in resumed["optimizer"]["state"].values())
    if resumed["step"] != total or counter != {total}:
        raise ValueError("Resume and Adam counters disagree with training journal")
    return dict(steps=total, input_frame_ids=frames, model_sha256=summary["model_sha256"],
                checkpoint_and_input_hashes_verified=True, historical_weights_used=False,
                dense_observations=bool(cfg["dense_directory"]), adam_counter=total,
                continuous_float32_time_range_s=time_ranges, forbidden_or_outside=0,
                collocations=sum((nb,nl))*total, boundary_sites_summed=total*sum(counts[k] for k in ("inlet","wall","outlet")),
                stencils=stencils, steps_contiguously_covered=[1,total],
                draws_using_noninterior_spatial_stencil=invalid_draws,
                centre_draws_per_distance_band={k:v.tolist() for k,v in band_counts.items()},
                supervised_minibatch_counts={k:v.tolist() for k,v in labels.items()})


def check_restart(smoke):
    folders = [smoke/name for name in ("continuous","staged")]
    configs = [json.loads((path/"config.json").read_text()) for path in folders]
    if configs[0] != configs[1]:
        raise ValueError("Continuous/staged smoke configurations differ")
    def compare(a,b):
        if isinstance(a,torch.Tensor):
            if not torch.equal(a,b):
                raise ValueError("Continuous/staged tensor mismatch")
            return a.numel()
        if isinstance(a,dict):
            if a.keys() != b.keys():
                raise ValueError("Continuous/staged keys differ")
            return sum(compare(a[k],b[k]) for k in a)
        if isinstance(a,(tuple,list)):
            if len(a) != len(b):
                raise ValueError("Continuous/staged lengths differ")
            return sum(compare(x,y) for x,y in zip(a,b))
        if a != b:
            raise ValueError("Continuous/staged parameter mismatch")
        return 0
    count = {}
    for filename in ("initial.pt","model.pt","resume.pt"):
        a,b = [torch.load(path/filename,map_location="cpu",weights_only=True) for path in folders]
        if filename == "resume.pt":
            a,b = [{k:v[k] for k in ("step","optimizer","correction")} for v in (a,b)]
        count[filename] = compare(a,b)
    def draws(folder):
        result = {}
        for filename in sorted(folder.glob("batches_*.npz")):
            with np.load(filename) as part:
                for key in part.files:
                    result.setdefault(key,[]).append(part[key])
        return {k:np.concatenate(v) for k,v in result.items()}
    a,b = map(draws,folders)
    if a.keys() != b.keys() or not all(np.array_equal(a[k],b[k]) for k in a):
        raise ValueError("Continuous/staged draws differ")
    return dict(same_configuration=True, exactly_equal_tensor_elements=count,
                exactly_equal_journal_steps=a["pde_times"].shape[0], journal_keys=sorted(a))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--runs", type=Path, default=OUTPUT.parent/"runs")
    parser.add_argument("--series", choices=("v2", "pilot"), default="v2")
    parser.add_argument("--smoke-root", type=Path, help="Matching continuous/ and staged/ runs for a restart comparison")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ids, split = check_split(args.data)
    mesh = read_mesh(NATIVE/"inner/source_4.10.vtu")
    wall = read_mesh(NATIVE/"aortaWall/source_4.10.vtp").clean().triangulate()
    with np.load(args.data/"geometry.npz") as z:
        geom = {k:z[k] for k in ("bulk_xyz","layer_xyz")}
    records, cache = {}, {}
    glob = "v2_*" if args.series == "v2" else "clean_*"
    for path in sorted(args.runs.glob(glob)):
        if (path/"fit.json").exists():
            records[path.name] = check_run(path,args.data,ids,mesh,wall,geom,cache)
            print("Validated",path.name, records[path.name]["steps"], flush=True)
    if not records:
        raise ValueError("No clean run with completed fit.json")
    result = dict(split=split, bands_um=["<10","10–25","25–50","50–100","100–200","200–500","≥500"],
                  records=records)
    if args.smoke_root:
        result["restart_equivalence"] = check_restart(args.smoke_root)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
