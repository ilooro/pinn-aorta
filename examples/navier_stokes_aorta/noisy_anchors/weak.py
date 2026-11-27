"""Spatial test functions for momentum and continuity on the native stencil cloud."""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
import torch

from ..neural10_data import sha, write_json
from ..neural10_slabs import operator


def build_averages(xyz, wall_weights, radius_mm, n_centres, neighbours, seed, out, device, resume, curl_weight=0.):
    """Build normalized positive local quadratures without using field values."""
    count = len(xyz)
    if radius_mm <= 0 or n_centres < 1 or neighbours < 2 or count < 2:
        raise ValueError("Weak quadrature requires positive length scales and multiple sites")
    radius = radius_mm/1000
    rng = np.random.default_rng(seed + 467)
    ids = np.sort(rng.choice(count, min(n_centres,count), replace=False))
    tree = cKDTree(xyz)
    spacing = tree.query(xyz, k=[min(9,count)], workers=2)[0].ravel()
    volume = np.clip((spacing / max(np.median(spacing),1e-8))**3, .125, 8)
    dist, indices = tree.query(xyz[ids], k=min(neighbours,count), workers=2)
    wall = wall_weights.detach().cpu().numpy()
    # The existing no-slip weight resolves depths up to 0.65 mm. Restrict mixing
    # between its thinnest regions and the bulk, where it equals one.
    delta_wall = (wall[indices] - wall[ids,None])/.65
    weights = np.exp(-.5*((dist/radius)**2 + delta_wall**2)) * volume[indices]
    weights[dist > 3*radius] = 0
    weights /= weights.sum(axis=1, keepdims=True)
    n_eff = 1/(weights**2).sum(axis=1)
    indptr = np.arange(0,indices.size+1,indices.shape[1],dtype=np.int32)
    mat = sparse.csr_matrix((weights.ravel().astype("f4"),indices.ravel().astype("i4"),indptr),
                            shape=(len(ids),count))
    mat.eliminate_zeros()
    path = out / "weak_quadrature.npz"
    if resume:
        with np.load(path, allow_pickle=False) as original:
            for key, values in (("centres",ids),("indices",mat.indices),("indptr",mat.indptr),("weights",mat.data)):
                if not np.array_equal(original[key], values):
                    raise ValueError("Weak quadrature differs from the frozen sampling plan")
    else:
        np.savez_compressed(path, centres=ids, indices=mat.indices, indptr=mat.indptr, weights=mat.data)
        write_json(out/"weak_quadrature.json", dict(radius_mm=radius_mm, centres=len(ids),
            candidates=count, neighbours=indices.shape[1], seed=seed+467, geometry_weights_only=True,
            effective_neighbors_p05_median_p95=np.quantile(n_eff, [.05,.5,.95]).tolist(),
            maximum_constant_error=float(abs(mat.sum(1).A1-1).max()), sha256=sha(path),
            code_sha256=sha(__file__)))
    base=(operator(mat,device), wall_weights[torch.as_tensor(ids, device=device)])
    if not curl_weight:
        return base
    # Linear fit in local coordinates estimates radius*grad of the test field.
    # Use well conditioned 3-D neighbourhoods in the interior of the lumen.
    delta=(xyz[indices]-xyz[ids,None,:]).astype("f8")/radius
    delta-=np.einsum("nk,nki->ni",weights,delta)[:,None,:]
    gram=np.einsum("nki,nk,nkj->nij",delta,weights,delta)
    eig=np.linalg.eigvalsh(gram)
    selected=(wall[ids]>.999)&(eig[:,0]>.025)&(eig[:,2]<25*eig[:,0])
    if selected.sum()<1:
        raise ValueError("No interior curl-test neighbourhoods")
    forms=np.linalg.solve(gram[selected],(delta[selected]*weights[selected,:,None]).transpose(0,2,1))
    curl_ops=[]
    cols=indices[selected].ravel().astype("i4")
    ptr=np.arange(0,len(cols)+1,indices.shape[1],dtype="i4")
    for direction in range(3):
        form=sparse.csr_matrix((forms[:,direction].ravel().astype("f4"),cols,ptr),
                               shape=(int(selected.sum()),count))
        form.eliminate_zeros()
        curl_ops.append(operator(form,device))
    if not resume:
        write_json(out/"curl_tests.json",dict(sites=int(selected.sum()),radius_mm=radius_mm,
            min_eigenvalue=.025,max_condition=25,curl_weight=curl_weight,
            max_constant_defect=float(abs(forms.sum(2)).max()),
            max_linear_defect=float(abs(forms@delta[selected]-np.eye(3)).max())))
    return (*base,curl_ops,curl_weight)


def blend_losses(momentum, divergence, point_m, point_d, smoothing, strong_fraction, inertial=None):
    """Average the complete signed NS residual before scoring each test function."""
    average, center_w = smoothing[:2]
    weak_m = average(momentum)
    weak_d = average(divergence[:,:,None])[:,:,0]
    def huber(values):
        return 2*(torch.sqrt(1+values.square())-1)
    lm = (huber(weak_m/10)*center_w[:,None,None]).mean()
    ld = (huber(weak_d/15)*center_w[:,None]).mean()
    loss_m=strong_fraction*point_m+(1-strong_fraction)*lm
    if len(smoothing)>2:
        # curl(grad p) vanishes. Leave pressure out of this identity so noisy
        # pressure derivatives cannot leak into its discrete approximation.
        gx,gy,gz=(op(inertial) for op in smoothing[2])
        scaled_curl=torch.stack((gy[...,2]-gz[...,1],gz[...,0]-gx[...,2],gx[...,1]-gy[...,0]),dim=-1)
        loss_m=loss_m+smoothing[3]*huber(scaled_curl/10).mean()
    return loss_m, strong_fraction*point_d+(1-strong_fraction)*ld
