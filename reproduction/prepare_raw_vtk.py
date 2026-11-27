"""Prepare native training meshes from legacy CFD. Hidden frames are converted by the evaluator."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyvista as pv


ANCHORS = (410, 415, 420)
FRAMES = tuple(range(410, 421))
SERIES_SHA = "25de59739d6185ed88bf727fe6461720d11e388e942235cbb19d591a0d0d8738"


def ensure_series(directory):
    """Register all times from the original PVD, without opening any fields."""
    rows = "".join(
        f'<DataSet timestep="{f/100:.2f}" group="" part="0" file="inner/source_{f/100:.2f}.vtu"/>'
        for f in FRAMES
    )
    header = '<?xml version="1.0"?><VTKFile type="Collection" version="1.0" byte_order="LittleEndian"><Collection>'
    document = (header + rows + "</Collection></VTKFile>").encode("ascii")
    series = directory / "inner.pvd"
    if hashlib.sha256(document).hexdigest() != SERIES_SHA:
        raise ValueError("Generated time registry differs from the frozen evaluation protocol")
    directory.mkdir(parents=True, exist_ok=True)
    if series.is_file():
        if series.read_bytes() != document:
            raise ValueError(f"Unexpected existing time registry: {series}")
    else:
        with series.open("xb") as target:
            target.write(document)


def array_signature(array):
    values = np.ascontiguousarray(array)
    return values.shape, values.dtype.str, hashlib.sha256(memoryview(values).cast("B")).digest()


def signature(mesh):
    arrays = {"points": mesh.points}
    names = ("cell_connectivity", "offset", "celltypes") if isinstance(mesh, pv.UnstructuredGrid) else (
        "faces", "lines", "verts", "strips"
    )
    arrays.update({name: getattr(mesh, name) for name in names})
    arrays.update(mesh.point_data.items())
    return {name: array_signature(value) for name, value in arrays.items()}


def ensure_mesh(raw, directory, part, frame):
    """Convert one file without resampling or changing vertex order. Surface patches contain geometry only."""
    volume = part == "inner"
    extension = ".vtu" if volume else ".vtp"
    output = directory / part / f"source_{frame/100:.2f}{extension}"
    if output.is_file():
        return output
    name = "Aorta_ryzhov_01" if volume else part
    source = raw / part / f"{name}_{frame/100:g}.vtk"
    mesh = pv.read(source)
    required_type = pv.UnstructuredGrid if volume else pv.PolyData
    if not isinstance(mesh, required_type):
        raise TypeError(f"{source} must contain a {required_type.__name__}")
    fields = {name: mesh.point_data[name] for name in ("U", "p")} if volume else {}
    if volume and (fields["U"].shape != (mesh.n_points, 3) or fields["p"].shape != (mesh.n_points,)):
        raise ValueError(f"Unexpected PointData U,p dimensions in {source}")
    mesh.clear_data()
    for name, values in fields.items():
        mesh.point_data[name] = values
    expected = signature(mesh)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / output.name
        mesh.save(staged, binary=True)
        del mesh, fields
        checked = pv.read(staged)
        if checked.cell_data.keys() or signature(checked) != expected:
            raise ValueError(f"Roundtrip changed coordinates, topology, or PointData in {source}")
        del checked
        staged.replace(output)
    print(f"{part} {frame/100:.2f}: {output}", flush=True)
    return output


def prepare_anchors(raw, directory):
    ensure_series(directory)
    for frame in ANCHORS:
        ensure_mesh(raw, directory, "inner", frame)
    for part in ("inlet", "outlet1", "outlet2", "aortaWall"):
        ensure_mesh(raw, directory, part, 410)
    ensure_mesh(raw, directory, "aortaWall", 415)


def main():
    workspace = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchors", action="store_true", required=True, help="Prepare the three permitted CFD frames")
    parser.add_argument("--raw", type=Path, default=workspace / "data/Aorta_ryzhov_01_refined_raw")
    parser.add_argument("--out", type=Path, default=workspace / "plots/source_dense_4.10_4.20")
    args = parser.parse_args()
    prepare_anchors(args.raw, args.out)


if __name__ == "__main__":
    main()
