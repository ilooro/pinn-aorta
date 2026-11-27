"""Initialize Hermite weights by registering the spatial patterns of two noisy-fitted anchors."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
import torch
from threadpoolctl import threadpool_limits

from ..neural10_data import read_json, sha, verify, write_json
from ..neural10_model import load_model
from ..neural10_slabs import encode


def sample(image, coords):
    return np.stack([map_coordinates(image[...,k],coords,order=1,mode="nearest",prefilter=False)
                     for k in range(image.shape[-1])],axis=-1)


def field_image(net, xyz, depth, segment, h):
    origin = xyz.min(0)-3*h
    indices = np.round((xyz-origin)/h).astype("i4")
    shape = tuple(indices.max(0)+4)
    index = np.ravel_multi_index(indices.T,shape)
    totals = np.bincount(index,minlength=np.prod(shape))
    value = np.empty((len(xyz),2,3),"f4")
    with torch.no_grad():
        for row in range(0,len(xyz),1024):
            sl = slice(row,row+1024)
            x = torch.as_tensor(xyz[sl],dtype=torch.float32)
            features = net.encode(x,torch.as_tensor(depth[sl]))
            u,_,g = net.spatial(features)
            value[sl] = (u[:,segment:segment+2,:3]*g[:,None,None]).numpy()
    amplitude = np.sqrt(np.mean(value.astype("f8")**2,axis=(0,2))).astype("f4")
    value /= amplitude[None,:,None]
    fields = []
    mask = (totals>0).reshape(shape)
    outside, nearest = distance_transform_edt(~mask,return_indices=True)
    for a in range(2):
        u = []
        for k in range(3):
            sums = np.bincount(index,value[:,a,k],minlength=len(totals))
            avg = (sums/np.maximum(totals,1)).reshape(shape).astype("f4")
            u.append(gaussian_filter(avg[tuple(nearest)],.48))
        fields.append(np.stack(u,axis=-1))
    return origin,fields,amplitude,mask,outside


def registration(fields,mask,maximum):
    # Symmetric Lucas-Kanade registration; displacement is in voxels.
    shape = mask.shape
    lattice = np.indices(shape,dtype="f4")
    disp = np.zeros((*shape,3),"f4")
    support = mask.astype("f4")
    raw = np.sum((fields[1]-fields[0])**2,-1)
    for sigma in (3.5,2.0,1.25):
        weight = gaussian_filter(support,sigma)
        valid = weight>.045
        for iteration in range(2):
            flow = disp.transpose(3,0,1,2)
            a = sample(fields[0],lattice-flow*.5)
            b = sample(fields[1],lattice+flow*.5)
            jac = np.stack(np.gradient((a+b)*.5,axis=(0,1,2)),axis=-1)
            residual=b-a
            # Reject severe local changes of speed or orientation during registration.
            w = support/(1+np.sum(residual**2,-1)/3)
            gram = np.zeros((*shape,3,3),"f4")
            rhs = np.empty((*shape,3),"f4")
            for j in range(3):
                rhs[...,j] = -gaussian_filter((jac[:,:,:, :,j]*residual).sum(-1)*w,sigma)
                for k in range(j+1):
                    gram[...,j,k] = gaussian_filter((jac[...,j]*jac[...,k]).sum(-1)*w,sigma)
                    gram[...,k,j] = gram[...,j,k]
                gram[...,j,j] += .02*weight+1e-5
            delta = np.zeros_like(disp)
            delta[valid] = np.linalg.solve(gram[valid],rhs[valid,:,None])[...,0]
            size = np.linalg.norm(delta,axis=-1,keepdims=True)
            delta *= np.minimum(1.,1.1/np.maximum(size,1e-6))
            disp += .85*delta
            disp = gaussian_filter(disp,(.55,.55,.55,0))
            size = np.linalg.norm(disp,axis=-1,keepdims=True)
            disp *= np.minimum(1.,maximum/np.maximum(size,1e-6))
    flow = disp.transpose(3,0,1,2)
    after = np.sum((sample(fields[1],lattice+flow*.5)-sample(fields[0],lattice-flow*.5))**2,-1)
    error = gaussian_filter(raw*support,1.65)
    confidence = np.clip((error-gaussian_filter(after*support,1.65))/(error+.025),0,1)
    diag = dict(normalized_mismatch_rms_before=float(raw[mask].mean()**.5),
                normalized_mismatch_rms_after=float(after[mask].mean()**.5),
                displacement_voxel_quantiles=np.quantile(np.linalg.norm(disp[mask],axis=-1),[0,.5,.9,.99,1]).tolist(),
                confidence_mean=float(confidence[mask].mean()))
    return disp,confidence,diag


def run(args):
    start=perf_counter()
    args.out.mkdir(parents=True,exist_ok=False)
    source=read_json(args.start.parent/"freeze.json")
    if source["model_sha256"]!=sha(args.start) or source["noisy_manifest_sha256"]!=sha(args.data/"manifest.json"):
        raise ValueError("Expected a frozen model fitted only to the declared noisy bundle")
    manifest=read_json(args.data/"manifest.json")
    verify(args.data/"spatial.npz",manifest["sha256"]["spatial.npz"])
    with np.load(args.data/"spatial.npz",allow_pickle=False) as archive:
        xyz,depth=archive["xyz"],archive["distance_m"]
    stencil=args.stencil or args.start.parent/"collocation.npz"
    if args.stencil:
        from .train import SLOPE_GEOM, GEOMETRY_HASHES
        verify(stencil,GEOMETRY_HASHES[SLOPE_GEOM])
    with np.load(stencil,allow_pickle=False) as archive:
        x=archive["xyz"]
    cfg=dict(options={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
             start_sha256=sha(args.start),noisy_manifest_sha256=sha(args.data/"manifest.json"),
             geometry_sites_sha256=sha(stencil),source_sha256=sha(Path(__file__)),
             hypothesis="Register the normalized late anchor velocity pattern, distill its deformation into the existing background Hermite weights.")
    write_json(args.out/"config.json",cfg)
    torch.set_num_threads(2)
    net=load_model(args.start,"cpu")
    seg=args.segment
    h=args.spacing_mm/1000
    origin,u,amplitude,mask,outside=field_image(net,xyz,depth,seg,h)
    print("anchor images ready",flush=True)
    disp,confidence,stats=registration(u,mask,args.max_mm/args.spacing_mm)
    print("normalized pattern registration",stats,flush=True)
    _,B,anchors=encode(net,x,"cpu")
    ix=(x-origin)/h
    d=sample(disp,ix.T)
    trust=sample(confidence[...,None],ix.T)[:,0]
    bins=np.linspace(0,1,201)
    at=np.array(net.config["frames"])/100
    a,b=at[seg:seg+2]
    q=abs(net.temporal.signal(torch.as_tensor(a+(b-a)*bins))[0].numpy())
    distance=np.r_[0.,np.cumsum(.5*(q[1:]+q[:-1]))]
    distance/=distance[-1]
    previous=net.bubbles.detach().numpy().copy()
    old=B @ previous[:,2*seg:2*seg+2,:3].reshape(len(previous),6)
    old=old.reshape(len(x),2,3)
    targets,basis=[],[]
    fractions=(np.polynomial.legendre.leggauss(5)[0]+1)/2
    center=[sample(im,ix.T) for im in u]
    for s in fractions:
        phase=np.interp(s,bins,distance)
        amp=np.interp(s,bins,q)*((1-phase)*amplitude[0]/q[0]+phase*amplitude[1]/q[-1])
        ia=ix-phase*d
        ib=ix+(1-phase)*d
        mask_change=np.maximum(sample(outside[...,None],ia.T)[:,0],sample(outside[...,None],ib.T)[:,0])
        valid=np.clip(1-mask_change/1.7,0,1)
        ca=sample(u[0],ia.T)-center[0]
        cb=sample(u[1],ib.T)-center[1]
        warped=amp*((1-phase)*(anchors[:,seg,:3]/amplitude[0]+ca)+phase*(anchors[:,seg+1,:3]/amplitude[1]+cb))
        wu=net.temporal(torch.tensor([a+(b-a)*s],dtype=torch.float64))[0].numpy()[0]
        base=np.einsum("k,nkj->nj",wu,anchors[:,:,:3])
        temporal=np.array([4*s*(1-s),4*s*(1-s)*(2*s-1)])
        ns=np.einsum("k,nkj->nj",temporal,old)
        delta=warped-base-ns if args.mode=="blend" else amp*((1-phase)*ca+phase*cb)
        targets.append(delta*trust[:,None]*valid[:,None])
        basis.append(temporal)
    coeff=np.einsum("ks,snj->nkj",np.linalg.pinv(basis),np.stack(targets)).reshape(len(x),6).astype("f4")
    used=np.unique(B.indices)
    M=B[:,used].tocsr()
    mt=M.T.tocsr()
    diag=np.asarray(M.power(2).sum(0)).ravel()
    ridge=.004+args.ridge*np.maximum(diag,.1)
    resid=mt @ coeff
    z=resid/(diag+ridge)[:,None]
    search=z.copy()
    dot=(resid*z).sum(0,dtype="f8")
    fit=np.zeros_like(z)
    for _ in range(30):
        image=mt @ (M @ search)+ridge[:,None]*search
        step=dot/np.maximum((search*image).sum(0,dtype="f8"),1e-35)
        fit+=step*search
        resid-=step*image
        z=resid/(diag+ridge)[:,None]
        new=(z*resid).sum(0,dtype="f8")
        search=z+search*(new/np.maximum(dot,1e-35))
        dot=new
    previous[used,2*seg:2*seg+2,:3] += args.mix*fit.reshape(-1,2,3)
    with torch.no_grad():
        net.bubbles.copy_(torch.from_numpy(previous))
    net.save(args.out/"model.pt")
    stats.update(query_trust_mean=float(trust.mean()),distilled_mode_correction_rms=float(np.mean((M@fit)**2)**.5),
                 rms_input_mode_target=float(np.mean(coeff**2)**.5),elapsed_s=perf_counter()-start)
    write_json(args.out/"registration.json",stats)
    write_json(args.out/"freeze.json",dict(model_sha256=sha(args.out/"model.pt"),config_sha256=sha(args.out/"config.json"),
                            noisy_manifest_sha256=source["noisy_manifest_sha256"],source_sha256=sha(args.start)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("start",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--stencil",type=Path,help="Use the archived, field-free spatial collocation sites")
    p.add_argument("--segment",type=int,choices=(0,1),default=1)
    p.add_argument("--spacing-mm",type=float,default=.9)
    p.add_argument("--max-mm",type=float,default=5.)
    p.add_argument("--ridge",type=float,default=.12)
    p.add_argument("--mix",type=float,default=.5)
    p.add_argument("--mode",choices=("blend","add"),default="blend")
    with threadpool_limits(2):
        run(p.parse_args())
