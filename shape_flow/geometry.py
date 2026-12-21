"""Physical-space sampling and time-aware geometry, independent of the field."""

import numpy as np
import torch
from scipy.ndimage import label, map_coordinates, spline_filter
from scipy.spatial import cKDTree

from .common import INPUT, GEOMETRY_FILES, boundary_config


def cuts():
    with np.load(INPUT/'geometry.npz') as g,np.load(INPUT/'slab_omitted.npz') as side:
        x=np.concatenate((g['quad_xyz'],side['omitted_quad_xyz']))
        spacing=float(g['step_m'])/int(g['subgrid_per_axis'])
        end=max(g['outlet1_xyz'][:,2].max(),g['outlet2_xyz'][:,2].max())
        start=g['inlet_xyz'][:,2].min()
        k=np.rint((x[:,2].astype('f8')-g['origin'][2])/spacing-.5).astype(int)
    order=np.argsort(k,kind='stable')
    uniq,index,n=np.unique(k[order],return_index=True,return_counts=True)
    use=np.flatnonzero((x[order[index],2]>end+.0005)&(x[order[index],2]<start-.0005))[::4]
    ids=np.concatenate([order[index[i]:index[i]+n[i]] for i in use])
    bounds=np.cumsum(np.r_[0,n[use]])
    return x[ids],bounds,x[order[index[use]],2],spacing




class StaticLumen:
    """Coordinates are Eulerian and in metres. Time arguments broadcast over points."""

    def __init__(self, device, seed=319):
        self.device = device
        self.bc = boundary_config()
        with np.load(GEOMETRY_FILES[0]) as f, np.load(GEOMETRY_FILES[1]) as d:
            self.quad = self.tensor(f["quad_xyz"])
            self.offsets = self.tensor(f["quad_offsets"])
            self.patches = {
                "wall": self.tensor(f["wall_xyz"]),
                "inlet": self.tensor(f["inlet_xyz"]),
                "outlet1": self.tensor(f["outlet1_xyz"]),
                "outlet2": self.tensor(f["outlet2_xyz"]),
            }
            self.origin = self.tensor(d["origin"].astype("f4"))
            self.spacing = float(d["spacing"])
            raw = d["distance"]
        self.distance_coeff = self.tensor(spline_filter(raw, output=np.float32, mode="mirror"))
        rng = np.random.default_rng(seed)
        xyz = self.quad.cpu().numpy()
        xyz = xyz + rng.uniform(-.00020, .00020, xyz.shape).astype("f4")
        rho = (xyz - self.origin.cpu().numpy()) / self.spacing
        depth = map_coordinates(raw, rho.T, order=1, mode="nearest")
        caps = torch.cat([self.patches[k] for k in ("inlet", "outlet1", "outlet2")])
        safe = (depth > .00012) & (cKDTree(caps.cpu().numpy()).query(xyz)[0] > .00065)
        self.interior_sites = self.tensor(xyz[safe])
        self.inner_skin = self.tensor(xyz[safe & (depth < .0012)])
        self.outlet = torch.cat([self.patches["outlet1"], self.patches["outlet2"]])
        normals = []
        for part in ("outlet1", "outlet2"):
            p = self.patches[part].cpu().numpy()
            n = np.linalg.svd(p-p.mean(0), full_matrices=False)[2][-1]
            normals.append(self.tensor(np.tile(n * -np.sign(n[2]), (len(p), 1))))
        self.outlet_normals = torch.cat(normals)
        self.wave = self.tensor(np.array(self.bc["t_u"], dtype="f4"))
        self.profile = self.tensor(np.array(self.bc["phi_R"], dtype="f4"))
        xyz, offsets, z, h = cuts()
        self.sections = self.tensor(xyz), self.tensor(offsets)
        branches = []
        for j in np.flatnonzero(z < -.113):
            p = xyz[offsets[j]:offsets[j+1]]
            ij = np.rint((p[:, :2] - p[:, :2].min(0))/h).astype(int)
            grid = np.zeros(ij.max(0) + 1, dtype=bool)
            grid[tuple(ij.T)] = True
            ids = label(grid, np.ones((3, 3)))[0][tuple(ij.T)]
            parts = [p[ids == k] for k in np.unique(ids) if (ids == k).sum() > 30]
            if len(parts) == 2:
                branches.extend(sorted(parts, key=lambda part: part[:, 0].mean()))
        self.branches = self.tensor(np.concatenate(branches)), self.tensor(
            np.cumsum([0] + list(map(len, branches))))
        self.area_ratio = h*h / self.bc["area"]

    def tensor(self, x):
        return torch.as_tensor(x, device=self.device)

    def interior(self, t, near_wall=False):
        sites = self.inner_skin if near_wall else self.interior_sites
        return sites[torch.randint(len(sites), (len(t),), device=self.device)]

    def boundary(self, patch, t):
        points = self.outlet if patch == "outlet" else self.patches[patch]
        ids = torch.randint(len(points), (len(t),), device=self.device)
        normals = self.outlet_normals[ids] if patch == "outlet" else None
        return points[ids], normals

    def wall_velocity(self, x, t):
        return torch.zeros_like(x)

    def distance(self, x, t, derivatives=False):
        return spline_distance(x, self.origin, self.spacing, self.distance_coeff, derivatives)

    def distance_time(self, x, t):
        return torch.zeros_like(t)

    def inflow(self, t):
        return linear(self.wave, t)

    def inflow_slope(self, t):
        return linear(self.wave, t, slope=True)

    def inlet_velocity(self, x, t):
        radius = linear(self.profile, torch.atan2(x[:, 1], x[:, 0]))
        shape = (1 - (x[:, :2] / radius[:, None]).square().sum(1)).clamp_min(0)
        z = shape * self.bc["area"] / self.bc["us"] * self.inflow(t)
        return torch.stack((torch.zeros_like(z), torch.zeros_like(z), z), dim=1)

    def quadrature(self, t, voxel_id, count):
        return draw_groups(self.quad, self.offsets, voxel_id, count)[0]

    def cross_sections(self, t, group_id, count, branch=False):
        points, offsets = self.branches if branch else self.sections
        x, n = draw_groups(points, offsets, group_id, count)
        return x, n * self.area_ratio


def linear(table, x, slope=False):
    i = torch.searchsorted(table[:, 0].contiguous(), x.contiguous(), right=False).clamp(1, len(table)-1)
    x0, y0 = table[i-1].unbind(1)
    x1, y1 = table[i].unbind(1)
    if slope:
        return (y1-y0)/(x1-x0)
    return torch.lerp(y0, y1, (x-x0)/(x1-x0))


class Inertance:
    """Geometry-only response for unit acceleration, evaluated at coordinates."""

    def __init__(self, payload, device):
        self.payload = {k: payload[k].to(device) for k in ("centers", "widths", "8")}
        self.centers = self.payload["centers"]
        self.widths = self.payload["widths"]
        self.weight = self.payload["8"]
        self.origin = self.centers.new_tensor([0., 0., -.07])
        self.invvar = self.widths.reciprocal().square()
        self.weight_invvar = self.weight[4:]*self.invvar
        self.grad_center = self.weight_invvar[:, None]*self.centers

    def value(self, x, derivatives=False):
        # Subtraction in physical coordinates also works at very narrow RBF centres.
        d2 = sum((x[:, k, None]-self.centers[:, k]).square() for k in range(3))
        bell = (-.5*d2*self.invvar).exp()
        y = self.weight[0]+((x-self.origin)/.07)@self.weight[1:4]+bell@self.weight[4:]
        if not derivatives:
            return y
        grad = self.weight[1:4]/.07+bell@self.grad_center-x*(bell@self.weight_invvar)[:, None]
        lap = (bell*(d2*self.invvar-3))@self.weight_invvar
        return y, grad, lap


def draw_groups(points, offsets, group_id, count):
    start = offsets[group_id]
    n = offsets[group_id+1] - start
    r = torch.rand((*start.shape, count), device=points.device)
    return points[start[..., None] + (n[..., None]*r).long()], n


def spline_distance(x, origin, h, coeff, derivatives=False):
    """C² cubic geometry interpolation and its exact spatial derivatives."""
    r = (x-origin)/h
    k = r.floor().long()
    s = r-k
    a = 1-s
    w = torch.stack((a**3, 4-6*s**2+3*s**3, 4-6*a**2+3*a**3, s**3), dim=-1)/6
    indices = k[..., None]+torch.arange(-1, 3, device=x.device)
    i, j, l = (ids.clamp(0, n-1) for ids, n in zip(indices.unbind(1), coeff.shape))
    values = coeff[i[:, :, None, None], j[:, None, :, None], l[:, None, None, :]]

    def combine(p, q, r):
        return ((values @ r[:, None, :, None]).squeeze(-1) * q[:, None, :]).sum(-1).mul(p).sum(1)

    p, q, r = w.unbind(1)
    value = combine(p, q, r)
    if not derivatives:
        return value
    dw = torch.stack((-a**2, -4*s+3*s**2, 4*a-3*a**2, s**2), dim=-1)/2/h
    ddw = torch.stack((a, -2+3*s, -2+3*a, s), dim=-1)/h**2
    dp, dq, dr = dw.unbind(1)
    d2p, d2q, d2r = ddw.unbind(1)
    grad = torch.stack((combine(dp, q, r), combine(p, dq, r), combine(p, q, dr)), dim=1)
    lap = combine(d2p, q, r) + combine(p, d2q, r) + combine(p, q, d2r)
    return value, grad, lap
