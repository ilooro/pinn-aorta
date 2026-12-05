"""Export the frozen Aorta-10 predictions to a ParaView XML time collection."""

import argparse
import importlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pyvista as pv
import torch
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from threadpoolctl import threadpool_limits
from .target_evaluate import path_for


ROOT = Path(__file__).resolve().parents[2]
CASE = ROOT.parent / "data" / "Aorta_ryzhov_01_refined_raw"
DESTINATION = ROOT / "artifacts" / "target10" / "paraview"
TICKS = range(410, 421)
RHO = 1040.0  # kg/m3, same constant as in the aorta case


def load_frozen_model():
    freeze = ROOT / "artifacts" / "target10" / "selected" / "freeze.json"
    spec = json.loads(freeze.read_text(encoding="utf-8-sig"))
    module, loader = spec["loader"].split(":")
    return getattr(importlib.import_module(module), loader)(path_for(spec["checkpoint"]), "cpu")


def rendering_mesh(case, spacing):
    """Keep hexahedra whose eight corners lie inside the closed native surface."""
    append = vtk.vtkAppendPolyData()
    for name in ("aortaWall", "inlet", "outlet1", "outlet2"):
        paths = [path for path in (case / name).glob("*.vtk")
                 if float(path.stem.rsplit("_", 1)[-1]) == 4.10]
        if len(paths) != 1:
            raise ValueError(f"Expected one allowed 4.10 s surface for {name}, found {paths}")
        patch = pv.read(paths[0])
        surface = patch if isinstance(patch, pv.PolyData) else patch.extract_surface()
        surface.clear_data()
        append.AddInputData(surface.triangulate())
    append.Update()
    surface = pv.wrap(append.GetOutput()).clean()
    bounds = np.asarray(surface.bounds).reshape(3, 2)
    span = np.ptp(bounds, axis=1)
    if not (0.02 < span.max() < 0.5):
        raise ValueError(f"Unexpected SI extent {bounds}")

    origin = bounds[:, 0] - spacing
    dims = np.ceil(span / spacing).astype(int) + 3
    extent = (0, int(dims[0] - 1), 0, int(dims[1] - 1), 0, int(dims[2] - 1))
    stencil = vtk.vtkPolyDataToImageStencil()
    stencil.SetInputData(surface)
    stencil.SetOutputOrigin(*origin)
    stencil.SetOutputSpacing(spacing, spacing, spacing)
    stencil.SetOutputWholeExtent(*extent)
    raster = vtk.vtkImageStencilToImage()
    raster.SetInputConnection(stencil.GetOutputPort())
    raster.SetInsideValue(1)
    raster.SetOutsideValue(0)
    raster.SetOutputScalarTypeToUnsignedChar()
    raster.Update()
    inside = vtk_to_numpy(raster.GetOutput().GetPointData().GetScalars()).reshape(
        tuple(dims), order="F").astype(bool)
    cell_dims = dims - 1
    offsets = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]])
    full = np.ones(tuple(cell_dims), dtype=bool)
    for offset in offsets:
        selection = tuple(slice(start, start + size) for start, size in zip(offset, cell_dims))
        full &= inside[selection]
    cells = np.argwhere(full)
    if not len(cells):
        raise ValueError("Empty rendering volume")
    all_ids = np.array([np.ravel_multi_index((cells + offset).T, tuple(dims))
                        for offset in offsets]).T
    node_ids, mapping = np.unique(all_ids, return_inverse=True)
    xyz = (origin + np.array(np.unravel_index(node_ids, tuple(dims))).T * spacing).astype("f4")
    connectivity = np.empty((len(cells), 9), dtype=np.int64)
    connectivity[:, 0] = 8
    connectivity[:, 1:] = mapping.reshape(all_ids.shape)
    return pv.UnstructuredGrid(connectivity.ravel(), np.full(len(cells), vtk.VTK_HEXAHEDRON, "u1"), xyz)


def predict(model, xyz, tick):
    xyzt = np.empty((len(xyz), 4), dtype="f4")
    xyzt[:, :3] = xyz
    xyzt[:, 3] = tick / 100
    values = model(torch.from_numpy(xyzt)).detach().cpu().numpy()
    if values.shape != xyzt.shape or not np.isfinite(values).all():
        raise ValueError(f"Invalid prediction at {tick / 100:.2f} s")
    return values


def export(model, grid, destination, block, spacing):
    frames = destination / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(grid.points)
    values = np.empty((len(TICKS), len(xyz), 4), dtype="f4")
    with torch.inference_mode():
        for start in range(0, len(xyz), block):
            stop = min(len(xyz), start + block)
            for j, tick in enumerate(TICKS):
                values[j, start:stop] = predict(model, xyz[start:stop], tick)
            if start // block % 8 == 0 or stop == len(xyz):
                print(f"Predicted {stop}/{len(xyz)} vertices", flush=True)

    collection = ET.Element("VTKFile", type="Collection", version="0.1", byte_order="LittleEndian")
    datasets = ET.SubElement(collection, "Collection")
    rows = []
    probes = np.random.default_rng(10420).choice(grid.n_points, size=min(48, grid.n_points), replace=False)
    for tick, field in zip(TICKS, values):
        u = np.ascontiguousarray(field[:, :3])
        p = np.ascontiguousarray(field[:, 3])
        grid.point_data["U"] = u
        grid.point_data["speed"] = np.linalg.norm(u, axis=1)
        grid.point_data["p"] = p
        grid.point_data["pressure_Pa"] = p * RHO
        grid.set_active_vectors("U")
        grid.set_active_scalars("speed")
        relative = f"frames/aorta_{tick:04}.vtu"
        path = destination / relative
        partial = path.with_suffix(".partial.vtu")
        grid.save(partial, binary=True)
        reopened = pv.read(partial)
        if reopened.n_points != grid.n_points or reopened.n_cells != grid.n_cells:
            raise ValueError(f"Mesh mismatch in {partial}")
        with torch.inference_mode():
            reference = predict(model, np.asarray(reopened.points)[probes], tick)
        np.testing.assert_allclose(reopened["U"][probes], reference[:, :3], rtol=2e-5, atol=1e-6)
        np.testing.assert_allclose(reopened["p"][probes], reference[:, 3], rtol=2e-5, atol=1e-6)
        np.testing.assert_allclose(reopened["speed"], np.linalg.norm(reopened["U"], axis=1), rtol=1e-6)
        np.testing.assert_allclose(reopened["pressure_Pa"], reopened["p"] * RHO, rtol=1e-6)
        os.replace(partial, path)
        ET.SubElement(datasets, "DataSet", timestep=f"{tick / 100:.2f}", group="", part="0", file=relative)
        rows.append(dict(t=tick / 100, speed_max_m_s=float(grid["speed"].max()),
                         p_range_m2_s2=[float(p.min()), float(p.max())], file=relative))

    if np.array_equal(values[0], values[-1]):
        raise ValueError("Unexpected identical first and last frames")
    summary = dict(spacing_m=spacing, vertices=grid.n_points, cells=grid.n_cells,
                   geometry_time_s=4.10, density_kg_m3=RHO, independently_checked_vertices_per_frame=len(probes),
                   frames=rows)
    (destination / "volume_export.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    temp = destination / "aorta.partial.pvd"
    ET.indent(collection)
    ET.ElementTree(collection).write(temp, encoding="utf-8", xml_declaration=True)
    os.replace(temp, destination / "aorta.pvd")
    reader = pv.get_reader(destination / "aorta.pvd")
    np.testing.assert_allclose(reader.time_values, np.array(TICKS) / 100, rtol=0, atol=1e-8)
    print(f"Verified {len(TICKS)} times and {len(probes)} fresh predictions per time: {destination / 'aorta.pvd'}",
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=DESTINATION)
    parser.add_argument("--geometry", type=Path, default=CASE)
    parser.add_argument("--spacing-mm", type=float, default=0.65)
    parser.add_argument("--block", type=int, default=4096)
    args = parser.parse_args()
    if args.spacing_mm <= 0 or args.block <= 0:
        parser.error("Spacing and block size must be positive")
    case = args.geometry.resolve()
    destination = args.destination.resolve()
    os.chdir(ROOT)
    torch.set_num_threads(4)
    grid = rendering_mesh(case, args.spacing_mm / 1000)
    print(f"Visualization grid: {grid.n_points} points, {grid.n_cells} hexahedra", flush=True)
    model = load_frozen_model()
    with threadpool_limits(limits=4):
        export(model, grid, destination, args.block, args.spacing_mm / 1000)


if __name__ == "__main__":
    main()
