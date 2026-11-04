"""Exact supplied last-run inlet law in physical coordinates and SI units.

Data are read from the configured inlet/cont_param/transportProperties.
No fitted contour, fitted normalization, smoothing, or periodic extension is used.
forward(xyzt) is a differentiable Torch evaluator; NumPy methods support audits.
"""
from pathlib import Path
import re

import numpy as np
import torch
from torch import nn


def read_transport_properties(path):
    text = Path(path).read_text(encoding="utf-8")
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)

    def content(name):
        match = re.search(r"\b" + re.escape(name) + r"\s*\(", text)
        if match is None:
            raise ValueError(f"Missing list {name}")
        start = match.end()-1
        depth = 0
        for end in range(start, len(text)):
            depth += (text[end] == "(") - (text[end] == ")")
            if depth == 0:
                return text[start+1:end]
        raise ValueError(f"Unclosed list {name}")

    def table(name):
        values = np.array([list(map(float, row.split()))
                           for row in re.findall(r"\(([^()]*)\)", content(name))])
        if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
            raise ValueError(f"Invalid {name}")
        return values

    temporal, contour = table("t_u"), table("phi_R")
    area = float(content("area").split()[0])
    integral = float(content("us").split()[0])
    if len(temporal) < 2 or temporal[0, 0] != 0 or temporal[1, 0] <= 0 or not np.allclose(np.diff(temporal[:, 0]), temporal[1, 0], rtol=0, atol=1e-14):
        raise ValueError("0/U requires a zero-based uniform time table")
    if len(contour) < 2 or contour[1, 0] <= contour[0, 0] or not np.allclose(np.diff(contour[:, 0]), contour[1, 0]-contour[0, 0], rtol=0, atol=1e-14):
        raise ValueError("0/U requires a uniform angle table")
    if not np.isfinite([area, integral]).all() or area <= 0 or integral <= 0:
        raise ValueError("Inlet area and profile integral must be finite and positive")
    if np.any(contour[:, 1] <= 0) or not np.allclose(contour[[0,-1], 0], [-np.pi, np.pi], atol=1e-12, rtol=0):
        raise ValueError("Positive radii on the complete [-pi, pi] contour are required")
    return temporal, contour, area, integral


class ContinuousInletProfile(nn.Module):
    """Input (...,4): physical x,y,z,t. Output (...,3): physical u,v,w.

    z is ignored by the inlet law and should locate the actual inlet plane.
    Use only inlet positions. No clipping outside the contour is performed.
    The table's last time is excluded because the C++ code reads index+1.
    At phi=+pi we use the last radius (the literal C++ endpoint is out of range).
    """
    def __init__(self, transport_path, dtype=torch.float32):
        super().__init__()
        self.transport_path = str(Path(transport_path).resolve())
        temporal, contour, area, integral = read_transport_properties(self.transport_path)
        self.temporal_np = temporal.copy()
        self.contour_np = contour.copy()
        self.area = area
        self.profile_integral = integral
        self.factor = area/integral
        for name, values in [("time_knots", temporal[:,0]), ("table_velocity", temporal[:,1]),
                             ("phi_knots", contour[:,0]), ("radius_knots", contour[:,1]),
                             ("normalization", np.array(self.factor))]:
            self.register_buffer(name, torch.as_tensor(values.copy(), dtype=dtype))

    def validate_time_range(self, tmin, tmax):
        if not np.isfinite([tmin, tmax]).all() or tmax < tmin or tmin < self.temporal_np[0,0] or tmax >= self.temporal_np[-1,0]:
            raise ValueError(f"Training interval [{tmin}, {tmax}] is outside the inlet table [0, {self.temporal_np[-1,0]})")

    def coefficient(self, t):
        t = np.asarray(t, dtype=float)
        table = self.temporal_np
        if not np.all(np.isfinite(t) & (t >= table[0,0]) & (t < table[-1,0])):
            raise ValueError(f"Use finite times in [{table[0,0]}, {table[-1,0]}) seconds")
        index = np.trunc(t/(table[1,0]-table[0,0])).astype(int)
        fraction = (t-table[index,0])/(table[index+1,0]-table[index,0])
        return self.factor * (table[index,1] + fraction*(table[index+1,1]-table[index,1]))

    def shape(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        angle = np.arctan2(y, x)
        table = self.contour_np
        index = np.trunc(np.abs((angle-table[0,0])/(table[1,0]-table[0,0]))).astype(int)
        index = np.clip(index, 0, len(table)-2)
        fraction = (angle-table[index,0])/(table[index+1,0]-table[index,0])
        radius = table[index,1] + fraction*(table[index+1,1]-table[index,1])
        return 1-(x*x+y*y)/radius**2

    def velocity_np(self, x, y, t):
        x, y, t = np.broadcast_arrays(x, y, t)
        axial = self.coefficient(t)*self.shape(x, y)
        result = np.zeros(axial.shape+(3,))
        result[...,2] = axial
        return result

    def flow(self, t):
        """Forward positive m^3/s; source normalization is verified on last mesh."""
        return -self.profile_integral*self.coefficient(t)

    def forward(self, xyzt):
        if xyzt.shape[-1] != 4:
            raise ValueError("Expected physical inputs (...,4): x,y,z,t")
        t = xyzt[...,3]
        if not bool(torch.isfinite(xyzt).all()) or bool(((t < self.time_knots[0]) | (t >= self.time_knots[-1])).any()):
            raise ValueError("Input coordinates must be finite and time must lie within the supplied table")
        index = torch.trunc(t/(self.time_knots[1]-self.time_knots[0])).long()
        fraction = (t-self.time_knots[index])/(self.time_knots[index+1]-self.time_knots[index])
        amplitude = self.normalization*(self.table_velocity[index] + fraction*(self.table_velocity[index+1]-self.table_velocity[index]))
        x, y = xyzt[...,0], xyzt[...,1]
        nonzero = (x != 0) | (y != 0)
        angle = torch.atan2(torch.where(nonzero, y, torch.zeros_like(y)),
                            torch.where(nonzero, x, torch.ones_like(x)))
        index = torch.trunc(torch.abs((angle-self.phi_knots[0])/(self.phi_knots[1]-self.phi_knots[0]))).long()
        index = index.clamp(0, len(self.phi_knots)-2)
        fraction = (angle-self.phi_knots[index])/(self.phi_knots[index+1]-self.phi_knots[index])
        radius = self.radius_knots[index] + fraction*(self.radius_knots[index+1]-self.radius_knots[index])
        axial = amplitude*(1-(x*x+y*y)/radius**2)
        return torch.stack((torch.zeros_like(axial), torch.zeros_like(axial), axial), dim=-1)


def continuous_inlet_target(profile, scaled_points, point_scaler, value_scaler):
    """Evaluate physical velocity at arbitrary normalized inputs, then scale it.

    Targets are fixed data, not part of the flow network's parameter graph.
    This also works for diagnostic points that have no attached .vals array.
    """
    with torch.no_grad():
        physical = point_scaler.inverse_transform(scaled_points.detach())
        return value_scaler.transform(profile(physical))
