"""Compress two noisy-trained jet decoders into one spatially blended node decoder."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..neural10_data import read_json, sha, verify, write_json
from ..neural_mlp_jet_decoder import JetDecoder
from ..neural_mlp_jet_train import initialize_decoder
from .train import guard_reads


def decoder(ck):
    cfg, st = ck["config"], ck["state"]
    net = JetDecoder(st["jet_mlp.positions"], st["jet_mlp.output_scale"],
                     latent_size=cfg["latent_size"], width=cfg["width"])
    net.load_state_dict({k.removeprefix("jet_mlp."):v for k,v in st.items() if k.startswith("jet_mlp.")})
    return net


def run(a):
    tic = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    sources = (a.whole.resolve(), a.local.resolve())
    parent_files = [p.parent/"freeze.json" for p in sources]
    manifest = a.noisy_data.resolve()/"manifest.json"
    out = a.out.resolve()
    if out in [p.parent for p in sources] or out == manifest.parent:
        raise ValueError("Use a new destination")
    reads = guard_reads([*sources,*parent_files,manifest],out)
    records = [read_json(p) for p in parent_files]
    digest = sha(manifest)
    if not all(r["stage"] == "cold_jet" and r["noisy_manifest_sha256"] == digest for r in records):
        raise ValueError("Expected two frozen cold jets for the same noisy realization")
    if records[0]["source_sha256"] != records[1]["source_sha256"]:
        raise ValueError("Jets must share identical noisy anchor and slope weights")
    for path,r in zip(sources,records):
        verify(path,r["model_sha256"])
    whole, local = (torch.load(p,map_location="cpu",weights_only=True) for p in sources)
    wc,lc = whole["config"],local["config"]
    for key in ("frames","slabs","coarse_shape","coarse_origin","coarse_spacing","noisy_manifest_sha256"):
        if wc[key] != lc[key]:
            raise ValueError(f"Jet geometry/time mismatch: {key}")
    if not wc["zlo"] < lc["zlo"] < lc["zhi"] < wc["zhi"]:
        raise ValueError("Local jet window must lie inside the global one")
    for key in ("background_weights","coefficients"):
        if not torch.equal(whole["state"][key],local["state"][key]):
            raise ValueError("Background tensors differ")
    ix = whole["state"]["active"].numpy()
    inner = local["state"]["active"].numpy()
    rows = np.searchsorted(inner,ix).clip(max=len(inner)-1)
    z = wc["coarse_origin"][2] + (ix % wc["coarse_shape"][2])*wc["coarse_spacing"]
    alpha = np.clip((z-lc["zlo"])/.008,0,1)*np.clip((lc["zhi"]-z)/.008,0,1)
    alpha = (alpha**2*(3-2*alpha))*(inner[rows] == ix)
    with torch.no_grad():
        full_j = decoder(whole)()
        local_j = decoder(local)()[torch.from_numpy(rows)]
        target = torch.lerp(full_j,local_j,torch.from_numpy(alpha.astype("f4"))[:,None,None])
    del local,full_j,local_j
    scale = target.square().mean(0).sqrt().clamp_min(1.e-6)
    standardized = (target/scale).flatten(1)
    centered = standardized-standardized.mean(0)
    eig = torch.linalg.eigvalsh(centered.T@centered).flip(0).clamp_min(0)
    kept = torch.cumsum(eig.double(),0)/eig.double().sum()
    rank = min(int(torch.searchsorted(kept,1-a.tolerance**2))+1, len(eig))
    rank = max(rank,20)
    width = max(80,2*rank)
    fit = JetDecoder(whole["state"]["jet_mlp.positions"],scale,latent_size=rank,width=width)
    initialize_decoder(fit,target)
    with torch.no_grad():
        e2 = (fit()-target).double().square()
        y2 = target.double().square()
        error = {}
        for label, mask in (("all",alpha>=0),("core",alpha>.95),("transition",(alpha>.05)&(alpha<=.95)),("outer",alpha<=.05)):
            err = (e2[mask].sum((0,1))/y2[mask].sum((0,1)).clamp_min(1e-20)).sqrt()
            error[label] = dict(nodes=int(mask.sum()),relative_output_l2_pct=(100*err).tolist())
    whole["config"] = dict(wc,latent_size=rank,width=width)
    whole["state"].update({"jet_mlp."+k:v for k,v in fit.state_dict().items()})
    out.mkdir(parents=True,exist_ok=False)
    metadata = dict(stage="regional_jet_distillation",sources=[str(p) for p in sources],
        parent_model_sha256=[r["model_sha256"] for r in records],
        parent_freeze_sha256=[sha(p) for p in parent_files],shared_slope_sha256=records[0]["source_sha256"],
        noisy_manifest_sha256=digest,seed=a.seed,code_sha256=sha(Path(__file__)),local_window_m=[lc["zlo"],lc["zhi"]],
        transition_m=.008,available_channels=len(eig),retained_modes=rank,width=width,
        tolerance_standardized_rms=a.tolerance,compression=error,
        hypothesis="Keep the local jet in its axial core and the full-vessel jet outside, using one geometry-derived gate for every time and component.")
    write_json(out/"config.json",metadata)
    torch.save(whole,out/"model.pt")
    write_json(out/"freeze.json",dict(stage=metadata["stage"],source_sha256=metadata["shared_slope_sha256"],
        parent_model_sha256=metadata["parent_model_sha256"],noisy_manifest_sha256=digest,
        model_sha256=sha(out/"model.pt"),config_sha256=sha(out/"config.json"),elapsed_s=perf_counter()-tic,
        numerical_files_read=sorted(reads)))
    print("rank",rank,"compression",error,flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("whole","local","noisy-data","out"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--seed",type=int,default=20261123)
    p.add_argument("--tolerance",type=float,default=.003)
    args=p.parse_args()
    if not 0 < args.tolerance < 1:
        p.error("Tolerance must be between zero and one")
    run(args)
