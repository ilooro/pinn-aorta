"""Train a scalar neural pressure mode from independent geometry and inlet BCs."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn


class Inertance(nn.Module):
    """Gaussian hidden units, affine skip and one trainable scalar readout."""
    def __init__(self, centers, widths):
        super().__init__()
        self.register_buffer("centers", centers)
        self.register_buffer("widths", widths)
        self.weight = nn.Parameter(centers.new_zeros(len(centers)+4))

    def features(self, xyz, derivative="value"):
        x = xyz/.01
        dx = x[:, None] - self.centers
        r2 = (dx*dx).sum(-1)
        inv = self.widths.pow(-2)
        g = torch.exp(-.5*r2*inv)
        if derivative == "value":
            return torch.cat((torch.ones_like(x[:,:1]), x, g), 1)
        if derivative == "lap":
            return torch.cat((x.new_zeros((len(x),4)), g*inv*(r2*inv-3)), 1)
        first = torch.eye(3,device=x.device,dtype=x.dtype).expand(len(x),-1,-1)
        return torch.cat((x.new_zeros((len(x),1,3)),first,-dx*(inv*g)[:,:,None]), 1)

    def forward(self, xyz):
        return .01*(self.features(xyz) @ self.weight)

    def velocity_response(self, xyz):
        return -(self.features(xyz,"grad")*self.weight[None,:,None]).sum(1)


def train(args):
    started = time.perf_counter()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(args.seed)
    with np.load(args.geometry) as g:
        interior = g["bulk_xyz"]
        inlet, profile, outlet = g["inlet_xyz"], g["inlet_shape"], g["outlet_xyz"]
        tris = g["wall_vertices"][g["wall_faces"]]
    cross = np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
    areas = np.linalg.norm(cross,axis=1)
    rows = rng.choice(len(tris), 16384, p=areas/areas.sum())
    wall, normal = tris[rows].mean(1), cross[rows]/areas[rows,None]
    tensor = lambda x: torch.as_tensor(x,device=args.device,dtype=torch.float64)
    hs = (.016,.008,args.spacing)
    centers, widths = [], []
    for h in hs:
        cells = np.floor((interior-interior.min(0))/h)
        _, ix = np.unique(cells,axis=0,return_inverse=True)
        counts = np.bincount(ix)
        pts = np.stack([np.bincount(ix,weights=col)/counts for col in interior.T],1)
        centers.append(pts/.01)
        widths.append(np.full(len(pts),1.15*h/.01))
    model = Inertance(tensor(np.concatenate(centers)), tensor(np.concatenate(widths)))
    n = len(model.weight)
    gram = tensor(np.zeros((n,n)))
    rhs = tensor(np.zeros(n))
    # Deep Ritz energy for unit inlet acceleration, plus boundary consistency
    # and strong-form harmonic regularization. All coordinates are geometric.
    with torch.no_grad():
        for kind, arr in (("bulk",interior),("wall",wall),("outlet",outlet),("inlet",inlet)):
            for i in range(0,len(arr),320):
                x = tensor(arr[i:i+320])
                sl = slice(i,i+len(x))
                def penalty(A, coeff, y=None):
                    gram.addmm_(A.T, A, alpha=coeff/len(arr))
                    if y is not None:
                        rhs.add_(A.T @ y,alpha=coeff/len(arr))
                if kind=="bulk":
                    grad = model.features(x,"grad").transpose(1,2).reshape(-1,n)
                    penalty(grad, 1.)
                    penalty(model.features(x,"lap"), .002)
                elif kind=="wall":
                    penalty((model.features(x,"grad")*tensor(normal[sl])[:,None,:]).sum(-1), .12)
                elif kind=="outlet":
                    penalty(model.features(x), 50.)
                else:
                    p = tensor(profile[sl])
                    penalty(model.features(x,"grad")[:,:,2], .03, -p)
                    rhs.add_(model.features(x).T @ p, alpha=-(.01*.000124809864588571/.00003133)/len(arr))
        if args.axial_flux:
            import pyvista as pv
            with np.load(args.geometry) as g:
                faces = g["wall_faces"]
                surface = pv.PolyData(g["wall_vertices"],np.column_stack((np.full(len(faces),3),faces)))
            zcuts = np.linspace(inlet[:,2].mean()-.0002,outlet[:,2].max()+.0003,96)
            for z in zcuts:
                patch = surface.slice(normal=(0,0,1), origin=(0,0,z)).triangulate_contours()
                vertices = patch.points[patch.faces.reshape(-1,4)[:,1:]]
                areas_m2 = np.abs(np.cross(vertices[:,1]-vertices[:,0], vertices[:,2]-vertices[:,0])[:,2])*.5
                area = areas_m2.sum()
                # Area-uniform samples of the plane, including disconnected branches.
                tri = vertices[rng.choice(len(vertices),size=1024,p=areas_m2/area)]
                uv = rng.uniform(size=(len(tri),2))
                uv = np.where(uv.sum(1,keepdims=True)>1,1-uv,uv)
                pts = tri[:,0]+uv[:,:1]*(tri[:,1]-tri[:,0])+uv[:,1:]*(tri[:,2]-tri[:,0])
                row = torch.stack([model.features(chunk,"grad")[:,:,2].mean(0) for chunk in tensor(pts).split(256)]).mean(0)
                # Outward normal is +z at the inlet. Until the first outlet,
                # incompressibility conserves the integrated response in z.
                strength = 20./len(zcuts)
                gram.add_(torch.outer(row,row),alpha=strength)
                rhs.add_(row,alpha=-strength*.000124809864588571/area)
        gram.diagonal().add_(1e-9)
        model.weight.copy_(torch.linalg.solve(gram,rhs))
    args_dump = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    cfg = dict(options=args_dump, widths_m=hs, geometry_sha256=hashlib.file_digest(args.geometry.open("rb"),"sha256").hexdigest(),
               loss="Ritz energy, wall/outlet/inlet BC, harmonic residual", seconds=time.perf_counter()-started,
               neurons=n-4, dtype="float64", sources="coordinates, area, independent inlet profile only")
    (out/"config.json").write_text(json.dumps(cfg,indent=2))
    torch.save(model.cpu().state_dict(),out/"mode.pt")
    print(json.dumps(cfg),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--geometry",type=Path,default=Path("artifacts/aorta_20261119/data/geometry.npz"))
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--spacing",type=float,default=.0045)
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--seed",type=int,default=20112026)
    cli.add_argument("--axial-flux",action="store_true")
    train(cli.parse_args())
