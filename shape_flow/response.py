"""Fit the static response to unit acceleration from known geometry and inlet profile."""
import argparse
import numpy as np
import torch
from torch import nn
from .common import INPUT, BC, INERTANCE, boundary_config, record, sha
from .prepare import raw_path

WIDTHS = (.024, .012, .006)
PENALTIES = (0, 1, 8)
GEOMETRY = INPUT / "geometry.npz"
REMAINDER = INPUT / "slab_omitted.npz"


def outlet_triangles(patch):
    """Read only points and polygons of a known-time surface, triangulating each face."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

    with raw_path(patch, 410).open("rb") as stream:
        for line in stream:
            if line.startswith(b"POINTS "):
                n = int(line.split()[1])
                xyz = np.fromfile(stream, sep=" ", count=3 * n).reshape(n, 3)
                break
        for line in stream:
            if line.startswith(b"POLYGONS "):
                length = int(line.split()[2])
                conn = np.fromfile(stream, sep=" ", count=length, dtype=np.int64)
                break
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(xyz))
    faces = vtk.vtkCellArray()
    faces.ImportLegacyFormat(numpy_to_vtkIdTypeArray(conn))
    mesh = vtk.vtkPolyData()
    mesh.SetPoints(points)
    mesh.SetPolys(faces)
    triangulate = vtk.vtkTriangleFilter()
    triangulate.SetInputData(mesh)
    triangulate.Update()
    indices = vtk_to_numpy(triangulate.GetOutput().GetPolys().GetConnectivityArray()).reshape(-1, 3)
    tri = xyz[indices]
    vectors = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(vectors, axis=1) / 2
    valid = area > 0
    tri, area, vectors = tri[valid], area[valid], vectors[valid]
    unit = vectors / (2 * area[:, None])
    # Orient each consistently wound patch as a whole. Locally folded
    # triangles can have positive axial normal even on a downstream cap.
    if vectors[:, 2].sum() > 0:
        unit = -unit
    return tri, unit, area


def boundary():
    out=[]
    for tag in ["inlet","outlet1","outlet2","aortaWall"]:
        tri,n,a=outlet_triangles(tag)
        x=tri.mean(1)
        if tag=="inlet" and np.sum(a*n[:,2])<0:
            n=-n
        if tag=="aortaWall" and np.einsum("ni,ni,n->",x-x.mean(0),n,a)<0:
            n=-n
        out.append((tag,x,n,a))
    closure=sum((n*a[:,None]).sum(0) for _,_,n,a in out)
    if np.linalg.norm(closure)>1e-6:
        raise ValueError(f"Surface normals fail closure: {closure}")
    return out


class GaussianPressure(nn.Module):
    def __init__(self, centers, widths):
        super().__init__()
        self.register_buffer("centers", centers)
        self.register_buffer("widths", widths)

    def features(self, x, order=0):
        r = (x[:, None] - self.centers) / self.widths[:, None]
        bell = (-.5 * r.square().sum(2)).exp()
        value = torch.cat((torch.ones_like(x[:, :1]), (x - x.new_tensor([0., 0., -.07])) / .07, bell), 1)
        if order == 0:
            return value
        eye = torch.eye(3, device=x.device, dtype=x.dtype)
        grad = torch.cat((x.new_zeros(len(x), 1, 3), eye.expand(len(x), -1, -1) / .07,
                          -r * (bell / self.widths)[:, :, None]), 1)
        if order == 1:
            return value, grad
        hessian = (r[:, :, :, None] * r[:, :, None, :] - eye) * (bell / self.widths.square())[:, :, None, None]
        return value, grad, torch.cat((x.new_zeros(len(x), 4, 3, 3), hessian), 1)


def make_features(points, device):
    centers, widths = [], []
    for h in WIDTHS:
        _, groups = np.unique(np.floor((points - points.min(0)) / h).astype(int), axis=0, return_inverse=True)
        count = np.bincount(groups)
        centers.extend(np.column_stack([np.bincount(groups, weights=v) / count for v in points.T]))
        widths.extend([h * 1.1] * len(count))
    return GaussianPressure(torch.tensor(np.array(centers), device=device, dtype=torch.float32),
                            torch.tensor(widths, device=device, dtype=torch.float32))


def optimize(gram, caps, rhs):
    # Minimize the quadratic neural loss with gradient-based training. The
    # preconditioner only normalizes feature units and is independent of targets.
    matrix = (gram + gram.T) / 2 + 100000 * (caps + caps.T) / 2
    scale = matrix.diagonal().sqrt().clamp_min(.1)
    quadratic = matrix / scale[:, None] / scale[None]
    linear = rhs / scale[:, None]
    load_norm = linear.norm(dim=0).clamp_min(1.e-10)
    linear = linear / load_norm
    weights = nn.Parameter(torch.zeros_like(linear))
    def loss():
        return (.5 * weights * (quadratic @ weights) + linear * weights + 2.e-6 * weights.square()).sum()
    opt = torch.optim.Adam([weights], lr=.03)
    for _ in range(500):
        opt.zero_grad(set_to_none=True)
        loss().backward()
        opt.step()
    opt = torch.optim.LBFGS([weights], max_iter=1800, history_size=40, line_search_fn="strong_wolfe",
                            tolerance_grad=1.e-8, tolerance_change=1.e-12)
    def closure():
        opt.zero_grad(set_to_none=True)
        value = loss()
        value.backward()
        return value
    opt.step(closure)
    with torch.no_grad():
        residual = (quadratic @ weights + linear + 4.e-6 * weights).norm(dim=0) / linear.norm(dim=0).clamp_min(1.e-10)
    return (weights.detach() * load_norm / scale[:, None]).float(), residual.tolist()


@torch.no_grad()
def integrals(geometry, points, h, layer, zlo, bc):
    n = len(geometry.centers)+4
    device = geometry.centers.device
    areas = np.bincount(layer) * h**2
    centers = np.bincount(layer,weights=points[:,2])/np.maximum(1,np.bincount(layer))
    take = (centers>zlo+.0005)&(centers<-.0005)&(areas>0)
    rows = torch.zeros((len(areas),n),device=device,dtype=torch.float64)
    gram = torch.zeros((n,n),device=device,dtype=torch.float64)
    caps = torch.zeros_like(gram)
    rhs = gram.new_zeros(n,1)
    for lo in range(0,len(points),1024):
        sl=slice(lo,lo+1024)
        x=torch.as_tensor(points[sl],device=device)
        _, g = geometry.features(x,1)
        grad=g.permute(1,0,2).flatten(1)
        gram.add_((grad@grad.T).double()/len(points))
        rows.index_add_(0,torch.as_tensor(layer[sl],device=device),g[:,:,2].double())
    for tag,xyz,normal,area in boundary():
        if tag=="aortaWall":
            continue
        for lo in range(0,len(xyz),1024):
            sl=slice(lo,lo+1024)
            x=torch.as_tensor(xyz[sl],device=device,dtype=torch.float32)
            features=geometry.features(x).double()
            mass=torch.as_tensor(area[sl],device=device,dtype=torch.float64)
            if tag=="inlet":
                ang=np.arctan2(xyz[sl,1],xyz[sl,0])
                radius=np.interp(ang,*np.array(bc["phi_R"]).T)
                profile=(1-(xyz[sl,:2]**2).sum(1)/radius**2)*bc["area"]/bc["us"]
                src=torch.as_tensor(normal[sl,2]*profile,device=device)
                rhs[:,0].add_(features.T@(mass*src)/(len(points)*h**3))
            else:
                caps.add_(features.T@(mass[:,None]*features)/area.sum()/2)
    # Normalize each section by its known inlet flux. Alternate layers are withheld.
    flux = (rows[take]*(h**2/bc["area"])).cpu()
    return gram.cpu(),caps.cpu(),rhs.cpu(),flux,centers[take]


def fit(device):
    bc=boundary_config()
    with np.load(GEOMETRY) as g,np.load(REMAINDER) as rem:
        xyz=np.concatenate((g["quad_xyz"],rem["omitted_quad_xyz"]))
        h=float(g["step_m"])/int(g["subgrid_per_axis"])
        zlo=max(g["outlet1_xyz"][:,2].max(),g["outlet2_xyz"][:,2].max())
        layer=np.rint((xyz[:,2]-float(g["origin"][2]))/h-.5).astype(int)
        layer-=layer.min()
    basis=make_features(xyz,device)
    gram,caps,linear,flux,z=integrals(basis,xyz,h,layer,zlo,bc)
    train,check=flux[::2],flux[1::2]
    state=dict(centers=basis.centers.cpu(),widths=basis.widths.cpu(),wave=torch.tensor(bc["t_u"],dtype=torch.float32))
    results=[]
    for w in PENALTIES:
        g=gram+w*(train.T@train)/len(train)
        b=linear+w*train.mean(0)[:,None]
        coef,stationarity=optimize(g,caps,b)
        state[str(w)]=coef[:,0]
        residual=check@coef[:,0].double()+1.
        results.append(dict(weight=w,training_sections=len(train),checking_sections=len(check),
                    flux_rms_percent=100*residual.square().mean().sqrt().item(),
                    flux_max_percent=100*residual.abs().max().item(),relative_loss_gradient=stationarity[0]))
    record(INPUT/"response.json",dict(inputs=[sha(GEOMETRY),sha(REMAINDER),sha(BC)],points=len(xyz),
           area_m2=bc["area"],active_units=len(basis.centers),top=float(z.max()),bottom=float(z.min()),checks=results))
    torch.save(state,INERTANCE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if INERTANCE.exists() or (INPUT / "response.json").exists():
        parser.error("Use a fresh input directory for a new response")
    torch.set_num_threads(2)
    fit(args.device)
