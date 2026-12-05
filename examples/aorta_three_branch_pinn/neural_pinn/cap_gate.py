"""A compact outlet pressure constraint evaluated on the native cap triangles."""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn


def prepare_outlet_gate(width_m=0.0005):
    """Extract only geometry from the two open caps of the admitted 4.10 s mesh."""
    from examples.navier_stokes_aorta.three_frame_prepare import NATIVE, read_mesh

    if width_m <= 2e-9:
        raise ValueError("Gate width must exceed the 1 nm geometric tolerance")
    points, faces, reports = [], [], []
    start = 0
    for name in ("outlet1", "outlet2"):
        mesh = read_mesh(NATIVE / name / "source_4.10.vtp", fields=()).triangulate()
        xyz = np.asarray(mesh.points, dtype=np.float32)
        ids = mesh.faces.reshape(-1, 4)
        if np.any(ids[:, 0] != 3) or mesh.point_data.keys():
            raise ValueError("Outlet gate construction requires a field-free triangular cap")
        loc = xyz.astype(np.float64)
        center = loc.mean(0)
        _, _, axes = np.linalg.svd(loc-center, full_matrices=False)
        plane_delta = (loc-center) @ axes[-1]
        reports.append(dict(patch=name, vertices=len(xyz), triangles=len(ids),
            centre_m=center.tolist(), plane_normal=axes[-1].tolist(),
            maximum_plane_departure_m=float(np.abs(plane_delta).max())))
        points.append(xyz)
        faces.append(ids[:, 1:] + start)
        start += len(xyz)
    separation = float(cKDTree(points[0]).query(points[1])[0].min())
    if separation < 2*width_m:
        raise ValueError("Outlet neighbourhoods overlap")
    return dict(width_m=width_m, vertices=np.vstack(points).tolist(), triangles=np.vstack(faces).tolist(),
                patches=reports, nearest_outlet_vertex_separation_m=separation)


class OutletGate(nn.Module):
    """One outside width from the true caps and zero on both triangulated surfaces.

    The distance is continuous and piecewise differentiable; projection to each
    triangle is computed in Torch. A quintic joins the zero/one regions with
    vanishing first and second derivatives. A 1 nm tolerance absorbs roundoff.
    """
    def __init__(self, config):
        super().__init__()
        self.width = float(config["width_m"])
        self.register_buffer("vertices", torch.as_tensor(config["vertices"], dtype=torch.float32))
        self.register_buffer("faces", torch.as_tensor(config["triangles"], dtype=torch.long))
        self._tree = None
        self._radius = None

    def _index(self):
        if self._tree is None:
            triangles = self.vertices.detach().cpu().double().numpy()[self.faces.cpu().numpy()]
            centers = triangles.mean(axis=1)
            radius = np.linalg.norm(triangles-centers[:, None], axis=2).max()
            self._tree = cKDTree(centers)
            self._radius = self.width + float(radius) + 1e-8
        return self._tree, self._radius

    @staticmethod
    def _dist_sq(corners):
        # Coordinates in millimetres relative to each query.
        a, b, c = corners.unbind(2)
        ab, ac = b-a, c-a
        dot = lambda u, v: (u*v).sum(-1)
        aa, bb, cc = dot(ab,ab), dot(ab,ac), dot(ac,ac)
        d, e = -dot(a,ab), -dot(a,ac)
        det = (aa*cc-bb.square()).clamp_min(1e-28)
        v, w = (cc*d-bb*e)/det, (aa*e-bb*d)/det
        projection = a+v[...,None]*ab+w[...,None]*ac
        inside = (v >= 0) & (w >= 0) & (v+w <= 1)
        edges = []
        for p, q in ((a,b), (a,c), (b,c)):
            delta = q-p
            s = (-dot(p,delta)/dot(delta,delta).clamp_min(1e-28)).clamp(0,1)
            foot = p+s[...,None]*delta
            edges.append(dot(foot,foot))
        return torch.where(inside, dot(projection, projection), torch.stack(edges,-1).amin(-1))

    def forward(self, xyz):
        tree, radius = self._index()
        # Every potentially active face has its centroid within width plus
        # the maximum vertex-centroid radius; no nearest-face truncation.
        nearby = tree.query_ball_point(xyz.detach().cpu().double().numpy(), radius)
        rows = [i for i, candidates in enumerate(nearby) if len(candidates)]
        gate = torch.ones_like(xyz[:, 0])
        for start in range(0, len(rows), 128):
            selection = rows[start:start+128]
            neighbours = [nearby[j] for j in selection]
            ids = np.empty((len(selection), max(map(len, neighbours))), dtype=np.int64)
            for j, faces in enumerate(neighbours):
                ids[j].fill(faces[0])
                ids[j, :len(faces)] = faces
            r = torch.as_tensor(selection, device=xyz.device)
            face_ids = torch.as_tensor(ids, device=xyz.device)
            q = xyz[r, None, None, :].double()
            delta = (self.vertices[self.faces[face_ids]].double() - q) * 1000
            d = self._dist_sq(delta).amin(1).clamp_min(1e-24).sqrt() * .001
            s = ((d - 1e-9) / (self.width - 1e-9)).clamp(0, 1)
            gate[r] = (s.pow(3) * (10 + s * (6*s-15))).to(xyz.dtype)
        return gate
