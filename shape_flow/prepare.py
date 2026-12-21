"""Generate one fluid-volume velocity observation per 3 mm voxel and anchor time."""
import argparse
import hashlib
import mmap
import re
from pathlib import Path

import numpy as np

from .common import RAW, INPUT, ANCHORS

FRAMES = ANCHORS
STEP = 0.003
SUB = 6
MIN_FRACTION = 0.125


def raw_path(part, frame):
    suffix = f"_{frame/100:g}.vtk"
    if part == "inner":
        files = list((RAW / part).glob("*" + suffix))
        if len(files) != 1:
            raise ValueError(f"Expected one inner/*{suffix} in {RAW}, found {len(files)}")
        return files[0]
    return RAW / part / (part + suffix)


def line(data, keyword, start=0, stop=None):
    end = len(data) if stop is None else stop
    position = data.find(b"\n" + keyword + b" ", start, end)
    if position < 0:
        raise ValueError(f"Missing VTK header {keyword!r}")
    endline = data.find(b"\n", position + 1)
    return position, endline + 1, data[position + 1:endline].split()


def read_ascii_floats(data, start, stop, size, backend):
    """Parse an OpenFOAM ASCII FIELD with bounded Arrow batches, or use NumPy."""
    if backend == 'numpy':
        return np.fromstring(data[start:stop], dtype=np.float32, sep=' ')
    try:
        import pyarrow as pa
        import pyarrow.csv as csv
    except ImportError:
        return np.fromstring(data[start:stop], dtype=np.float32, sep=' ')

    # The export wraps the middle lines after ten numbers. The two end
    # lines have variable width, and some files end with extra whitespace.
    while stop > start and data[stop - 1:stop].isspace():
        stop -= 1
    first_end = data.find(b'\n', start, stop)
    last_start = data.rfind(b'\n', start, stop) + 1
    if first_end < start or last_start <= first_end + 1:
        return np.fromstring(data[start:stop], dtype=np.float32, sep=' ')
    first = np.fromstring(data[start:first_end], dtype=np.float32, sep=' ')
    last = np.fromstring(data[last_start:stop], dtype=np.float32, sep=' ')
    names = [f'v{i}' for i in range(10)]
    try:
        reader = csv.open_csv(pa.py_buffer(memoryview(data)[first_end+1:last_start]),
                              read_options=csv.ReadOptions(column_names=names, block_size=4 << 20),
                              parse_options=csv.ParseOptions(delimiter=' '),
                              convert_options=csv.ConvertOptions(column_types=dict.fromkeys(names, pa.float32())))
        result = np.empty(size, dtype=np.float32)
        result[:len(first)] = first
        at = len(first)
        for batch in reader:
            end = at + batch.num_rows * len(names)
            block = result[at:end].reshape(batch.num_rows, len(names))
            for column, values in enumerate(batch.columns):
                block[:, column] = values.to_numpy(zero_copy_only=True)
            at = end
        if at + len(last) != size:
            raise ValueError('ASCII FIELD size differs from its header')
        result[at:] = last
        return result
    except pa.ArrowInvalid:
        # Tolerate VTK writers that wrap lines differently.
        return np.fromstring(data[start:stop], dtype=np.float32, sep=' ')


def read_raw_array(path, association, name, *, backend='auto'):
    """Read just one float FIELD array by declared association from the ASCII raw VTK."""
    if association not in {"CELL_DATA", "POINT_DATA"} or name not in {"U", "p"}:
        raise ValueError((association, name))
    with open(path, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        _, start, head = line(data, association.encode())
        stop = line(data, b"POINT_DATA", start)[0] if association == "CELL_DATA" else len(data)
        _, a, field = line(data, name.encode(), start, stop)
        count, components = int(head[-1]), int(field[1])
        if field[3] != b"float" or int(field[2]) != count:
            raise ValueError(f"Unexpected field header {field}")
        # FIELD arrays include an alphabetic header after the last numeric row.
        # Search only within this association; avoid loading a different field.
        next_header = re.compile(rb"\n[A-Za-z]").search(data, a, stop)
        b = next_header.start() if next_header else stop
        values = read_ascii_floats(data, a, b, count * components, backend)
        if values.size != count * components:
            raise ValueError(f"Truncated {association}/{name} in {path}")
        return values.reshape(count, components)


def read_patch(part):
    path = raw_path(part, FRAMES[0])
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        _, start, head = line(data, b"POINTS")
        end = line(data, b"POLYGONS", start)[0]
        return np.fromstring(data[start:end], sep=" ", dtype=np.float32).reshape(int(head[1]), 3)


def geometry_digest(data):
    end = line(data, b"CELL_DATA")[0]
    # Include native point order, connectivity and cell types. VTK file title
    # can vary across exports, so hash from the first coordinate header onwards.
    start = line(data, b"POINTS")[0]
    return hashlib.sha256(memoryview(data)[start:end]).hexdigest()


def read_grid():
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk

    with raw_path("inner", FRAMES[0]).open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        _, a, ph = line(data, b"POINTS")
        b, c, ch = line(data, b"CELLS", a)
        d, e, th = line(data, b"CELL_TYPES", c)
        f, _, _ = line(data, b"CELL_DATA", e)
        print(f"Decoding {ph[1].decode()} native points and {ch[1].decode()} native cells", flush=True)
        xyz = np.fromstring(data[a:b], dtype=np.float32, sep=" ", count=3*int(ph[1])).reshape(int(ph[1]), 3)
        types = np.fromstring(data[e:f], dtype=np.uint8, sep=" ", count=int(th[1]))
        legacy = np.fromstring(data[c:d], dtype=np.int32, sep=" ", count=int(ch[2]))
        if len(types) != int(th[1]) or len(legacy) != int(ch[2]):
            raise ValueError("Truncated legacy connectivity")
        digest = geometry_digest(data)
        print("Native geometry section decoded and hashed", flush=True)
    # All actual raw volume elements must have a known fixed vertex count.
    size = np.zeros(256, dtype=np.uint8)
    size[[vtk.VTK_TETRA, vtk.VTK_HEXAHEDRON, vtk.VTK_WEDGE, vtk.VTK_PYRAMID]] = [4, 8, 6, 5]
    counts = size[types]
    if not counts.all():
        raise ValueError(f"Unsupported VTK cell types: {np.unique(types[counts == 0])}")
    offsets = np.empty(len(types) + 1, dtype=np.int32)
    offsets[0] = 0
    np.cumsum(counts, dtype=np.int32, out=offsets[1:])
    heads = offsets[:-1] + np.arange(len(types), dtype=np.int32)
    if not np.array_equal(legacy[heads], counts):
        raise ValueError("Cell ordering failed to decode")
    connected = np.ones(len(legacy), dtype=bool)
    connected[heads] = False
    point_ids = legacy[connected]
    del legacy, connected, heads
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(xyz))
    cells = vtk.vtkCellArray()
    cells.SetData(numpy_to_vtk(offsets), numpy_to_vtk(point_ids))
    grid = vtk.vtkUnstructuredGrid()
    grid.SetPoints(points)
    grid.SetCells(numpy_to_vtk(types), cells)
    print(f"VTK volume mesh ready ({grid.GetNumberOfCells()} cells)", flush=True)
    return grid, xyz, digest


def make_geometry(out):
    import vtk

    grid, xyz, digest = read_grid()
    low, high = xyz.min(axis=0).astype(float), xyz.max(axis=0).astype(float)
    origin = np.floor(low / STEP) * STEP
    shape = np.ceil((high - origin) / STEP).astype(int)
    ijk = np.indices(shape).reshape(3, -1).T
    subijk = (np.indices((SUB,) * 3).reshape(3, -1).T + 0.5) / SUB
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(grid)
    locator.BuildLocator()
    print(f"Geometry {shape.tolist()}, testing {len(ijk) * SUB**3} interior midpoints", flush=True)
    blocks, mappings, all_counts, omitted = [], [], [], []
    for rows in np.array_split(ijk, max(1, len(ijk) // 256)):
        queries = np.ascontiguousarray(origin + (rows[:, None, :] + subijk[None]) * STEP)
        flat = queries.reshape(-1, 3)
        ids = np.fromiter(map(locator.FindCell, flat), dtype=np.int64, count=len(flat)).reshape(len(rows), -1)
        counts = (ids >= 0).sum(axis=1)
        keep = (ids >= 0) & (counts[:, None] >= np.ceil(MIN_FRACTION * SUB**3))
        mappings.append(ids[keep])
        blocks.append(queries[keep].astype(np.float32))
        omitted.append(queries[(ids >= 0) & ~keep].astype(np.float32))
        all_counts.append(counts)
    counts = np.concatenate(all_counts)
    valid = counts >= np.ceil(MIN_FRACTION * SUB**3)
    offsets = np.r_[0, np.cumsum(counts[valid])].astype(np.int64)
    quad_xyz = np.concatenate(blocks)
    cell_ids = np.concatenate(mappings)
    voxel_ijk = ijk[valid].astype(np.int32)
    centers = origin + (voxel_ijk + 0.5) * STEP
    centroids = np.add.reduceat(quad_xyz.astype(np.float64), offsets[:-1], axis=0) / counts[valid, None]
    surface = {part + "_xyz": read_patch(part) for part in ("aortaWall", "inlet", "outlet1", "outlet2")}
    surface["wall_xyz"] = surface.pop("aortaWall_xyz")
    np.savez(out / "geometry.npz", quad_xyz=quad_xyz, quad_offsets=offsets, voxel_ijk=voxel_ijk,
             centers=centers.astype(np.float32), centroids=centroids.astype(np.float32), origin=origin,
             step_m=STEP, shape=shape, valid_mask=valid.reshape(tuple(shape)), subgrid_per_axis=SUB,
             fluid_hits=counts.reshape(tuple(shape)), valid_fraction=(counts[valid] / SUB**3).astype(np.float32),
             **surface)
    np.savez(out / "integration_ids.npz", cell_ids=cell_ids, geometry_sha256=digest)
    np.savez_compressed(out / "slab_omitted.npz", omitted_quad_xyz=np.concatenate(omitted), geometry_sha256=digest)
    return dict(geometry_sha256=digest, origin_m=origin.tolist(), shape=shape.tolist(),
                valid_voxels=int(valid.sum()), partial_valid_voxels=int(((counts < SUB**3) & valid).sum()),
                fluid_subpoints=int(counts.sum()), retained_subpoints=int(len(cell_ids)),
                occupied_volume_m3=float(counts.sum() * (STEP / SUB)**3),
                omitted_volume_fraction=float(counts[~valid].sum() / counts.sum()))


def prepare_observations(out, seeds, level, bias):
    with np.load(INPUT / "geometry.npz") as geometry, np.load(INPUT / "integration_ids.npz") as mapping:
        offsets = geometry["quad_offsets"]
        ids = mapping["cell_ids"]
        digest = str(mapping["geometry_sha256"])
    frames = []
    for frame in FRAMES:
        path = raw_path("inner", frame)
        with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
            if geometry_digest(data) != digest:
                raise ValueError(f"Geometry changed at {frame}")
        field = read_raw_array(path, "CELL_DATA", "U")[ids]
        average = np.add.reduceat(field.astype(np.float64), offsets[:-1], axis=0) / np.diff(offsets)[:, None]
        frames.append(average)
        print(f"Integrated velocity frame {frame}", flush=True)

    clean = np.asarray(frames, dtype="f4").astype("f8")
    norms = np.linalg.norm(clean.reshape(3, -1), axis=1)
    for seed in seeds:
        noise = np.random.default_rng(seed).standard_normal(clean.shape)
        scale = (norms / np.linalg.norm(noise.reshape(3, -1), axis=1))[:, None, None]
        measured = (clean + (level / 100) * noise * scale).astype("f4")
        measured = (measured.astype("f8") + bias).astype("f4")
        target = out / f"obs_{level:02}_{seed}.npz"
        with target.open("xb") as stream:
            np.savez(stream, times=np.asarray(FRAMES) / 100, velocity=measured,
                     noise_percent=level, noise_seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["mesh", "observations"])
    parser.add_argument("--seed", type=int, nargs="+", default=[26121901])
    parser.add_argument("--noise", type=int, choices=[0, 5, 10], default=5)
    parser.add_argument("--bias", type=float, nargs=3, default=[0., 0., 0.])
    parser.add_argument("--out", type=Path, help="Alternate directory for measurement files")
    args = parser.parse_args()
    if args.stage == "mesh":
        INPUT.mkdir(parents=True, exist_ok=True)
        if any((INPUT / name).exists() for name in
               ("geometry.npz", "integration_ids.npz", "slab_omitted.npz", "unit.pt")):
            parser.error("Use a new SHAPE_FLOW_INPUT directory to rebuild geometry")
        print(make_geometry(INPUT))
    else:
        dest = args.out or INPUT
        dest.mkdir(parents=True, exist_ok=True)
        prepare_observations(dest, args.seed, args.noise, np.asarray(args.bias))


if __name__ == "__main__":
    main()
