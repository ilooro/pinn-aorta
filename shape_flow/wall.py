"""Build a fixed wall-distance input from the geometry section of the known patch."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def wall_vertices_normals(path):
    with Path(path).open("rb") as stream:
        for line in stream:
            if line.startswith(b"POINTS "):
                count = int(line.split()[1])
                xyz = np.fromfile(stream, sep=" ", count=3 * count).reshape(-1, 3)
                break
        for line in stream:
            if line.startswith(b"POLYGONS "):
                count = int(line.split()[2])
                cells = np.fromfile(stream, sep=" ", count=count, dtype=np.int32)
                break
    normal = np.zeros_like(xyz)
    start = 0
    groups = {}
    while start < len(cells):
        n = cells[start]
        groups.setdefault(n, []).append(cells[start + 1:start + 1 + n])
        start += n + 1
    for ids in groups.values():
        ids = np.array(ids)
        vertices = xyz[ids]
        area_vector = np.cross(vertices - vertices[:, :1], np.roll(vertices, -1, axis=1) - vertices[:, :1]).sum(1)
        for j in range(ids.shape[1]):
            np.add.at(normal, ids[:, j], area_vector)
    normal /= np.linalg.norm(normal, axis=1).clip(1e-14)[:, None]
    return xyz, normal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wall", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    xyz, normals = wall_vertices_normals(args.wall)
    tree = cKDTree(xyz)
    h = 0.0005
    origin = np.floor(xyz.min(0) / h) * h - 4 * h
    dims = np.ceil((xyz.max(0) - origin) / h).astype(int) + 5
    distance = np.empty(dims, np.float32)
    # Signed nearest-wall tangent with distance magnitude away from the surface.
    # Select orientation with a known interior point on the inlet axis.
    interior = np.array([0., 0., -.003])
    _, index = tree.query(interior)
    sign = np.sign((normals[index] * (interior - xyz[index])).sum())
    for k in range(0, dims[2], 8):
        end = min(k + 8, dims[2])
        points = np.indices((dims[0], dims[1], end-k)).reshape(3, -1).T
        points = origin + (points + [0, 0, k]) * h
        dist, ix = tree.query(points, workers=4)
        along = sign * np.einsum("ij,ij->i", points - xyz[ix], normals[ix])
        blend = np.clip((dist - .0003) / .001, 0, 1)
        sdf = (1-blend) * along + blend * np.copysign(dist, along)
        distance[:, :, k:end] = sdf.reshape(dims[0], dims[1], end-k)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, distance=distance, origin=origin, spacing=h)


if __name__ == "__main__":
    main()
