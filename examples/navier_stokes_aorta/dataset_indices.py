"""Persistent spatial splits. All indices are CPU int64 rows of their source VTPs."""

import hashlib
from pathlib import Path

import numpy as np
import pyvista as pv
import torch


TRAIN_INDICES = "train_indices_n100k_101t.pth"
PDE_INDICES = "pde_indices_n600k.pth"
TEST_INDICES = "test_indices_n100k_101t.pth"


def time_key(time):
    return f"t{float(time):.2f}"


def frame_time(path):
    return float(Path(path).stem.rsplit("_", 1)[-1])


def points_hash(points):
    # Compare the coordinates actually used by training, including their row order.
    points = np.ascontiguousarray(points, dtype="<f4")
    return hashlib.sha256(points.tobytes()).hexdigest()


def checked_indices(indices, size, label):
    if not isinstance(indices, torch.Tensor) or indices.dtype != torch.int64 or indices.ndim != 1:
        raise ValueError(f"{label}: expected a 1D int64 tensor")
    rows = indices.cpu().numpy()
    if not len(rows) or rows.min() < 0 or rows.max() >= size:
        raise ValueError(f"{label}: empty or out-of-bounds indices for {size} points")
    if len(np.unique(rows)) != len(rows):
        raise ValueError(f"{label}: duplicate indices")
    return rows


def load_index_splits(base_dir, index_dir=None):
    """Fail early on missing, overlapping, unbalanced, or incompatible split files."""
    folder = Path(index_dir) if index_dir is not None else Path(base_dir) / "index"
    train, pde, test = (
        torch.load(folder / name, map_location="cpu", weights_only=True)
        for name in (TRAIN_INDICES, PDE_INDICES, TEST_INDICES)
    )
    if pde["version"] != 1 or pde["train_file"] != TRAIN_INDICES or pde["test_file"] != TEST_INDICES:
        raise ValueError("Incompatible index split metadata")
    if set(train) != set(test) or set(train) != set(pde["times"]):
        raise ValueError("Train/test time keys do not match the split metadata")
    unions = []
    for label, split in (("train", train), ("test", test)):
        # Generated files share a single spatial tensor across all time keys.
        checked = {}
        counts = set()
        for key, indices in split.items():
            if id(indices) not in checked:
                checked[id(indices)] = checked_indices(indices, pde["cfd_point_count"], f"{label}/{key}")
            counts.add(len(indices))
        if counts != {pde[f"{label}_points_per_time"]}:
            raise ValueError(f"{label}: unequal or unexpected point counts across time")
        unions.append(np.unique(np.concatenate(list(checked.values()))))
    if np.intersect1d(*unions).size:
        raise ValueError("Train and test overlap spatially across time")
    size = sum(source["n_points"] for source in pde["sources"])
    checked_indices(pde["indices"], size, "PDE")
    if len(pde["indices"]) != pde["n_points"]:
        raise ValueError("Unexpected PDE point count")
    return train, pde, test


def load_pde_points(base_dir, metadata):
    """Use the saved concatenation order; never resample the spatial reserve."""
    arrays = []
    for source in metadata["sources"]:
        path = Path(base_dir) / source["path"]
        points = np.asarray(pv.read(path).points, dtype=np.float32)
        if len(points) != source["n_points"] or points_hash(points) != source["points_sha256"]:
            raise ValueError(f"PDE source coordinates/order changed: {path}")
        arrays.append(points)
    return np.vstack(arrays)[metadata["indices"].numpy()]


def validate_spatial_separation(cfd_points, pde_points, train, test, tolerance):
    """Check coordinates as well as row IDs, across *all* reserved time slices."""
    from scipy.spatial import cKDTree

    def spatial_union(split):
        distinct = {id(values): values.numpy() for values in split.values()}
        return np.unique(np.concatenate(list(distinct.values())))

    train_rows = spatial_union(train)
    test_rows = spatial_union(test)
    if len(np.unique(pde_points, axis=0)) != len(pde_points):
        raise ValueError("Duplicate PDE coordinates")
    train_test = cKDTree(cfd_points[train_rows]).query(cfd_points[test_rows])[0].min()
    pde_train = cKDTree(cfd_points[train_rows]).query(pde_points)[0].min()
    pde_test = cKDTree(cfd_points[test_rows]).query(pde_points)[0].min()
    if min(train_test, pde_train, pde_test) <= tolerance:
        raise ValueError("Spatial split overlap within the coordinate tolerance")
    return {"train_test": float(train_test), "pde_train": float(pde_train), "pde_test": float(pde_test)}
