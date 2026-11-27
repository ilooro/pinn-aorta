"""Regularize noisy Hermite velocity modes using their physical divergence.

The auxiliary regression changes the four vector modes of an initializer.
All training and inference of the three-branch PINN still use its momentum
and continuity losses on its own predictions.
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
import torch
from threadpoolctl import threadpool_limits

from ..neural10_data import read_json, sha, verify, write_json
from ..neural10_model import load_model
from .train import SLOPE_GEOM, GEOMETRY_HASHES, guard_reads


@torch.inference_mode()
def basis(net, xyz):
    ids, values = [], []
    device = net.bubbles.device
    for chunk in np.array_split(xyz, 1 + len(xyz)//1024):
        x = torch.as_tensor(chunk, device=device)
        index, weight = net.coarse(x)
        weight *= torch.tanh(net.depth(x)/.00045)[:, None]
        ids.append(index.int().cpu().numpy())
        values.append(weight.cpu().numpy())
    return sparse.csr_matrix((np.concatenate(values).ravel(), np.concatenate(ids).ravel(),
                              np.arange(0, 64*len(xyz)+1, 64, dtype="i4")),
                             shape=(len(xyz), net.coarse.size))


def solve(mass, gradients, prior, divergence, smoothness, ridge, steps, observations=None):
    # Each column is one time mode. Keep the three components coupled in
    # divergence, while fitting each of the four vector modes independently.
    div = sparse.hstack(gradients, format="csr")
    div_t = div.T.tocsr()
    source = prior.transpose(2,0,1).reshape(-1,prior.shape[1])
    n, modes = prior.shape[:2]
    mass_t = mass.T.tocsr()
    transposes = [g.T.tocsr() for g in gradients]
    def components(v):
        return v.reshape(3,n,modes).transpose(1,0,2).reshape(n,3*modes)
    def stack(v):
        return v.reshape(n,3,modes).transpose(1,0,2).reshape(3*n,modes)
    def normal(v):
        y = components(v)
        result = mass_t @ (mass @ y)
        for g, adj in zip(gradients, transposes):
            result += smoothness**2 * (adj @ (g @ y))
        return stack(result) + divergence**2 * (div_t @ (div @ v)) + ridge*v
    measured = mass @ components(source) if observations is None else observations.transpose(0,2,1).reshape(-1,3*modes)
    target = stack(mass_t @ measured) + ridge*source
    diag = np.asarray(mass.power(2).sum(0)).ravel() + ridge
    for g in gradients:
        diag += smoothness**2 * np.asarray(g.power(2).sum(0)).ravel()
    inv = 1/(np.tile(diag,3) + divergence**2 * np.asarray(div.power(2).sum(0)).ravel())
    value = source.copy()
    r = target - normal(value)
    direction = r*inv[:,None]
    dot = (r*direction).sum(0,dtype="f8")
    before = np.sqrt(np.mean((div@source)**2,axis=0))
    for _ in range(steps):
        op = normal(direction)
        rate = (dot/np.maximum((direction*op).sum(0,dtype="f8"),1e-35)).astype("f4")
        value += direction*rate
        r -= op*rate
        z = r*inv[:,None]
        nxt = (r*z).sum(0,dtype="f8")
        direction = z + direction*(nxt/np.maximum(dot,1e-35)).astype("f4")
        dot = nxt
    after = np.sqrt(np.mean((div@value)**2,axis=0))
    return value.reshape(3,n,modes).transpose(1,2,0), before.tolist(), after.tolist()


def run(a):
    start = perf_counter()
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = a.source.resolve()
    info = source.with_name("freeze.json")
    reads = guard_reads([source,info,SLOPE_GEOM],out)
    parent = read_json(info)
    verify(source,parent["model_sha256"])
    verify(SLOPE_GEOM,GEOMETRY_HASHES[SLOPE_GEOM])
    config = dict(source=str(source),source_sha256=parent["model_sha256"], seed=None,
                  geometry_sha256=GEOMETRY_HASHES[SLOPE_GEOM], divergence_m=a.divergence_mm/1000,
                  smoothness_m=a.smoothness_mm/1000, ridge=a.ridge, steps=a.steps, gain=a.gain,
                  device=a.device,code_sha256=sha(Path(__file__)))
    write_json(out/"config.json",config)
    torch.set_num_threads(2)
    net = load_model(source,a.device)
    if net.config.get("noisy_manifest_sha256") != parent["noisy_manifest_sha256"]:
        raise ValueError("Missing noisy-only initialization")
    if net.config["harmonics"]!=2:
        raise ValueError("Expected two Hermite velocity modes per time interval")
    with np.load(SLOPE_GEOM,allow_pickle=False) as f:
        xyz,h = f["xyz"],f["h"]
    mass = basis(net,xyz)
    gradients = []
    for axis in range(3):
        offset = np.zeros_like(xyz)
        offset[:,axis] = h
        gradients.append(sparse.diags(.5/h) @ (basis(net,xyz+offset)-basis(net,xyz-offset)))
    ids = np.unique(np.concatenate([m.indices for m in [mass,*gradients]]))
    mass = mass[:,ids].tocsr()
    gradients = [g[:,ids].tocsr() for g in gradients]
    prior = net.bubbles.detach().cpu().numpy()[ids,:,:3]
    result, before, after = solve(mass,gradients,prior,config["divergence_m"],
                                  config["smoothness_m"],a.ridge,a.steps)
    if not np.isfinite(result).all():
        raise ValueError("Divergence regularization failed")
    with torch.no_grad():
        net.bubbles[torch.as_tensor(ids.astype("i8"),device=a.device),:,:3] = torch.tensor(result*a.gain,device=a.device)
    net.save(out/"model.pt")
    write_json(out/"freeze.json",dict(stage="regularized_noisy_slopes",model_sha256=sha(out/"model.pt"),
        config_sha256=sha(out/"config.json"),source_sha256=parent["model_sha256"],
        noisy_manifest_sha256=parent["noisy_manifest_sha256"],before_div_rms=before,after_div_rms=after,
        elapsed_s=perf_counter()-start,numerical_files_read=sorted(reads)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--device",default="cuda")
    p.add_argument("--steps",type=int,default=100)
    p.add_argument("--divergence-mm",type=float,default=8.)
    p.add_argument("--smoothness-mm",type=float,default=.8)
    p.add_argument("--ridge",type=float,default=.001)
    p.add_argument("--gain",type=float,default=1.)
    with threadpool_limits(1):
        run(p.parse_args())
