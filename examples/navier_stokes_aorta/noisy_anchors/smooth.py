"""Average noise-sensitive acceleration estimates on the physical stencil cloud."""
import numpy as np
from scipy.spatial import cKDTree


def local_acceleration(xyz, depth, raw, radius, depth_radius, neighbours=256):
    """Gaussian local constant regression with spatial and wall-distance weights.

    XYZ indexes are shared by the three anchors. Each time and component is
    smoothed independently, after clipping the magnitude of individual vectors.
    Leaving the original data at unsupported sites protects disconnected tips.
    """
    if radius <= 0 or depth_radius <= 0 or neighbours < 1:
        raise ValueError("Positive acceleration scales and neighbourhood size required")
    tree = cKDTree(xyz)
    out = np.empty_like(raw)
    support = np.empty(len(xyz), dtype=np.float32)
    for start in range(0, len(xyz), 256):
        section = slice(start, min(start+256, len(xyz)))
        dist, near = tree.query(xyz[section], k=min(neighbours,len(xyz)), workers=2)
        dist = dist.reshape(len(xyz[section]), -1)
        near = near.reshape(dist.shape)
        depth_diff = depth[near] - depth[section,None]
        weights = np.exp(-.5*((dist/radius)**2 + (depth_diff/depth_radius)**2))
        weights[dist > 3*radius] = 0
        weights /= weights.sum(axis=1, keepdims=True)
        support[section] = 1 / np.sum(weights**2, axis=1)
        out[section] = np.einsum("ij,ijtc->itc", weights.astype(raw.dtype), raw[near])
    audit = dict(radius_m=radius, depth_radius_m=depth_radius, max_neighbors=neighbours,
        effective_neighbors_p05_median_p95=np.quantile(support,[.05,.5,.95]).tolist(),
        raw_rms_by_frame=np.sqrt(np.mean(raw.astype("f8")**2, axis=(0,2))).tolist(),
        smoothed_rms_by_frame=np.sqrt(np.mean(out.astype("f8")**2, axis=(0,2))).tolist())
    return out, audit
