"""Compare continuity, vorticity and gradient energy on fixed geometry-only sites."""
import argparse
from pathlib import Path

import numpy as np
import torch

from ..neural10_data import read_json, sha, verify, write_json
from ..neural10_model import load_model


def diagnose(checkpoint, data, out, seed, n):
    manifest = read_json(data/"manifest.json")
    verify(data/"geometry.npz", manifest["sha256"]["geometry.npz"])
    model = load_model(checkpoint,"cpu").eval()
    if model.config["noisy_manifest_sha256"]!=sha(data/"manifest.json"):
        raise ValueError("The model and geometry belong to different experiments")
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    metrics = {}
    with np.load(data/"geometry.npz",allow_pickle=False) as geometry:
        for area in ("bulk","layer"):
            valid = np.flatnonzero(geometry[area+"_valid"])
            ids = rng.choice(valid,min(len(valid),n),replace=False)
            xyz = geometry[area+"_xyz"][ids]
            total = np.zeros((4,len(model.config["frames"])))
            for offset in range(0,len(xyz),256):
                x = torch.as_tensor(xyz[offset:offset+256],dtype=torch.float32).requires_grad_()
                spatial, _, gate = model.spatial(model.encode(x))
                velocity = spatial[:,:,:3]*gate[:,None,None]
                jac = torch.stack([torch.stack([torch.autograd.grad(
                    velocity[:,frame,axis].sum(),x,retain_graph=True)[0]
                    for axis in range(3)],dim=1) for frame in range(velocity.shape[1])],dim=1)
                divergence = jac.diagonal(dim1=-2,dim2=-1).sum(-1)
                curl = torch.stack([jac[:,:,2,1]-jac[:,:,1,2],jac[:,:,0,2]-jac[:,:,2,0],
                                    jac[:,:,1,0]-jac[:,:,0,1]],dim=-1)
                for j,values in enumerate((velocity.square().sum(-1), divergence.square(),
                    jac.square().sum((-2,-1)), curl.square().sum(-1))):
                    total[j] += values.detach().double().sum(0).numpy()
            rms = np.sqrt(total/len(ids))
            metrics[area] = {"n":len(ids),"speed_rms_m_s":rms[0].tolist(),"divergence_rms_sinv":rms[1].tolist(),
                             "jacobian_frobenius_rms_sinv":rms[2].tolist(),"curl_l2_rms_sinv":rms[3].tolist()}
    write_json(out,dict(checkpoint_sha256=sha(checkpoint),geometry_sha256=manifest["sha256"]["geometry.npz"],
                        seed=seed,frames=model.config["frames"],rms=metrics))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--seed",type=int,default=493106)
    parser.add_argument("--points",type=int,default=4096)
    args = parser.parse_args()
    diagnose(args.checkpoint,args.data,args.out,args.seed,args.points)
