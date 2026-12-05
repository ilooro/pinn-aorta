"""Prepare instantaneous streamlines, a ParaView scene, and its full-field preview."""
import argparse
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

import numpy as np
import pyvista as pv
import vtk


REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
PATCHES = ROOT / "plots/source_dense_4.10_4.20"
SECTIONS = ROOT / "data/Aorta_ryzhov_01_refined/slices"
DEFAULT_DIR = REPO / "artifacts/target10/paraview"
PALETTE = [(0.00, [0.27, 0.49, 0.84]), (0.25, [0.12, 0.74, 0.87]),
           (0.52, [0.30, 0.85, 0.67]), (0.76, [0.94, 0.85, 0.38]),
           (1.00, [1.00, 0.51, 0.24])]


def time_series(path):
    entries = [(float(node.attrib["timestep"]), (path.parent / node.attrib["file"]).resolve())
               for node in ET.parse(path).findall(".//DataSet")]
    if not entries or len(set(t for t, _ in entries)) != len(entries):
        raise ValueError(f"Expected a PVD with distinct frame times: {path}")
    missing = [str(p) for _, p in entries if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    return sorted(entries)


def read_mesh(path, arrays=()):
    reader = pv.get_reader(path)
    if hasattr(reader, "disable_all_point_arrays"):
        available = set(reader.point_array_names)
        reader.disable_all_point_arrays()
        reader.disable_all_cell_arrays()
        for name in arrays:
            if name in available:
                reader.enable_point_array(name)
    mesh = reader.read()
    if isinstance(mesh, pv.MultiBlock):
        mesh = mesh.combine(merge_points=True)
    return mesh


def spread_seeds(patch, number, rng, shrink=0.83):
    surface = patch.extract_surface().triangulate()
    triangles = surface.points[surface.faces.reshape(-1, 4)[:, 1:]].astype(float)
    area = np.linalg.norm(np.cross(triangles[:, 1]-triangles[:, 0],
                                   triangles[:, 2]-triangles[:, 0]), axis=1)/2
    center = np.average(triangles.mean(axis=1), weights=area, axis=0)
    choice = rng.choice(len(triangles), size=2600, p=area/area.sum())
    u, v = rng.random((2, len(choice)))
    outside = u+v > 1
    u[outside], v[outside] = 1-u[outside], 1-v[outside]
    tri = triangles[choice]
    xyz = tri[:, 0]+u[:, None]*(tri[:, 1]-tri[:, 0])+v[:, None]*(tri[:, 2]-tri[:, 0])
    xyz = center+shrink*(xyz-center)
    indices = [np.argmin(np.sum((xyz-center)**2, axis=1))]
    distance = np.full(len(xyz), np.inf)
    for _ in range(number-1):
        distance = np.minimum(distance, np.sum((xyz-xyz[indices[-1]])**2, axis=1))
        indices.append(np.argmax(distance))
    return xyz[indices], center


def generate_seeds(wall):
    rng = np.random.default_rng(401541)
    inlet = read_mesh(PATCHES / "inlet/source_4.10.vtp")
    xyz, center = spread_seeds(inlet, 24, rng)
    normal = np.linalg.svd(inlet.points.astype(float)-center, full_matrices=False)[2][-1]
    if np.dot(normal, np.mean(wall.points, axis=0)-center) < 0:
        normal *= -1
    starts = [xyz+0.0014*normal]
    for index in range(1, 5):
        section_file = SECTIONS / f"slice{index}_mesh.vtp"
        if section_file.is_file():
            interior, _ = spread_seeds(read_mesh(section_file), 7, rng, shrink=.78)
            starts.append(interior)
    return np.concatenate(starts, axis=0)


def integrate(mesh, seeds, sample_step=.00038):
    if "U" not in mesh.point_data or mesh.point_data["U"].shape != (mesh.n_points, 3):
        raise ValueError("Expected a 3-vector U in physical SI units at each volume point")
    mesh.set_active_vectors("U")
    valid = mesh.find_containing_cell(seeds) >= 0
    probe = pv.PolyData(seeds[valid]).sample(mesh)
    choice = np.asarray(probe["vtkValidPointMask"]).astype(bool)
    choice &= np.isfinite(probe["U"]).all(1) & (np.linalg.norm(probe["U"], axis=1) > .0001)
    start = pv.PolyData(seeds[valid][choice])
    tracer = vtk.vtkStreamTracer()
    tracer.SetInputData(mesh)
    tracer.SetSourceData(start)
    tracer.SetInputArrayToProcess(0, 0, 0, vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS, "U")
    tracer.SetIntegratorTypeToRungeKutta45()
    tracer.SetIntegrationDirectionToForward()
    tracer.SetIntegrationStepUnit(vtk.vtkStreamTracer.CELL_LENGTH_UNIT)
    tracer.SetInitialIntegrationStep(.22)
    tracer.SetMinimumIntegrationStep(.04)
    tracer.SetMaximumIntegrationStep(.6)
    tracer.SetMaximumPropagation(.36)
    tracer.SetMaximumNumberOfSteps(8000)
    tracer.SetTerminalSpeed(.0001)
    tracer.SetComputeVorticity(False)
    tracer.Update()
    output = pv.wrap(tracer.GetOutput())
    coords, velocity, cells, lengths = [], [], [], []
    pressure = {name: [] for name in ("p", "pressure_Pa") if name in output.point_data}
    flat = np.asarray(output.lines)
    count, offset = 0, 0
    while offset < len(flat):
        n = int(flat[offset])
        ids = flat[offset+1:offset+1+n]
        offset += n+1
        path = np.asarray(output.points[ids], dtype=float)
        vectors = np.asarray(output["U"][ids], dtype=float)
        if len(path) < 2 or not np.isfinite(path).all() or not np.isfinite(vectors).all():
            continue
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        if arc[-1] < .0025:
            continue
        unique = np.r_[True, np.diff(arc) > 1.e-10]
        dist = np.linspace(0, arc[-1], max(2, int(np.ceil(arc[-1]/sample_step))+1))
        xyz = np.column_stack([np.interp(dist, arc[unique], path[unique, axis]) for axis in range(3)])
        u = np.column_stack([np.interp(dist, arc[unique], vectors[unique, axis]) for axis in range(3)])
        coords.append(xyz)
        velocity.append(u)
        for name, samples in pressure.items():
            values = np.asarray(output.point_data[name])[ids].ravel()
            samples.append(np.interp(dist, arc[unique], values[unique]))
        cells.append(np.r_[len(xyz), np.arange(count, count+len(xyz))])
        lengths.append(float(arc[-1]))
        count += len(xyz)
    if not coords:
        raise ValueError("No streamlines of length >= 2.5 mm in this velocity field")
    lines = pv.PolyData(np.vstack(coords).astype("f4"), lines=np.concatenate(cells))
    lines["U"] = np.vstack(velocity).astype("f4")
    lines["speed"] = np.linalg.norm(lines["U"], axis=1)
    for name, samples in pressure.items():
        lines[name] = np.concatenate(samples).astype("f4")
    lines.cell_data["length_m"] = np.asarray(lengths, dtype="f4")
    lines.set_active_vectors("U")
    lines.set_active_scalars("speed")
    return lines, dict(valid_seeds=int(start.n_points), lines=len(lengths), vertices=count,
                       length_min_m=float(min(lengths)), length_max_m=float(max(lengths)),
                       streamline_speed_max_m_s=float(lines["speed"].max()))


def camera(wall):
    xyz = np.asarray(wall.points, dtype=float)
    # Keep physical +z upwards. The broadest horizontal projection separates
    # bends and outlets, and slight elevation exposes the inlet surface.
    _, _, vh = np.linalg.svd(xyz[:, :2]-xyz[:, :2].mean(0), full_matrices=False)
    right = np.r_[vh[0], 0.]
    if right[0] < 0:
        right *= -1
    sight = np.cross(right, [0., 0., 1.])
    sight[2] = .11
    sight /= np.linalg.norm(sight)
    up = np.cross(sight, right)
    if up[2] < 0:
        up *= -1
    mid = lambda q: .5*(q.max()+q.min())
    target = right*mid(xyz @ right)+up*mid(xyz @ up)+sight*mid(xyz @ sight)
    scale = .56*np.ptp(xyz @ up)
    target += right*(.075*scale)
    return dict(camera_position=(target+sight*.32).tolist(), camera_target=target.tolist(),
                camera_up=up.tolist(), parallel_scale_m=float(scale))


def write_series(path, entries):
    root = ET.Element("VTKFile", type="Collection", version="0.1", byte_order="LittleEndian")
    collection = ET.SubElement(root, "Collection")
    for t, file in entries:
        ET.SubElement(collection, "DataSet", timestep=f"{t:.12g}", group="", part="0", file=file)
    ET.indent(root)
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def write_tube_series(directory):
    """Save stand-alone speed-coloured tubes for every instantaneous streamline set."""
    folder = directory / "flow_tubes"
    folder.mkdir(exist_ok=True)
    entries = []
    for i, (time, source) in enumerate(time_series(directory / "streamlines.pvd")):
        lines = pv.read(source)
        tubes = lines.tube(radius=0.00021, n_sides=8, capping=True)
        tubes.set_active_scalars("speed")
        tubes.set_active_vectors("U")
        name = f"flow_tubes/tubes_{i:03d}.vtp"
        tubes.save(directory / name, binary=True)
        entries.append((time, name))
    write_series(directory / "flow_tubes.pvd", entries)


def prepare(directory, preview_time):
    entries = time_series(directory / "aorta.pvd")
    wall = read_mesh(PATCHES / "aortaWall/source_4.10.vtp").extract_surface().triangulate()
    wall.clear_data()
    wall.save(directory / "wall.vtp")
    seeds = generate_seeds(wall)
    out = directory / "streamlines"
    out.mkdir(parents=True, exist_ok=True)
    stored, diagnostics = [], []
    for i, (t, source) in enumerate(entries):
        mesh = read_mesh(source, ("U", "speed", "p", "pressure_Pa"))
        lines, stats = integrate(mesh, seeds)
        file = f"streamlines/flow_{i:03d}.vtp"
        lines.save(directory / file)
        stored.append((t, file))
        diagnostics.append(dict(time_s=t, **stats))
        del mesh, lines
        print(f"{t:.4f} s: {stats['lines']} lines, max length {stats['length_max_m']:.3f} m", flush=True)
    write_series(directory / "streamlines.pvd", stored)
    write_tube_series(directory)
    ipreview = min(range(len(entries)), key=lambda j: abs(entries[j][0]-preview_time))
    vmax = max(v["streamline_speed_max_m_s"] for v in diagnostics)
    vmax = float(np.ceil(vmax/.25)*.25)
    info = dict(**camera(wall), image_size=[800, 900], tube_radius_m=.00021,
                wall_color=[.65,.77,.84], wall_opacity=.16, background=[.045,.085,.13],
                palette=PALETTE, color_max_m_s=vmax, preview_time_s=stored[ipreview][0],
                preview_lines=stored[ipreview][1], seeds=int(len(seeds)), frames=diagnostics)
    (directory / "scene.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    shutil.copy2(Path(__file__).with_name("paraview_open_aorta.py"), directory / "open_aorta.py")


def preview(directory):
    from matplotlib.colors import LinearSegmentedColormap
    info = json.loads((directory / "scene.json").read_text(encoding="utf-8"))
    lines = pv.read(directory / info["preview_lines"])
    wall = pv.read(directory / "wall.vtp")
    tubes = lines.tube(radius=info["tube_radius_m"], n_sides=12, capping=True)
    tubes.save(directory / "preview_streamtubes.vtp")
    palette = LinearSegmentedColormap.from_list("aorta_speed", [(x, rgb) for x, rgb in info["palette"]])
    plot = pv.Plotter(off_screen=True, window_size=info["image_size"])
    plot.set_background(info["background"])
    plot.enable_depth_peeling(number_of_peels=8, occlusion_ratio=0.)
    plot.add_mesh(wall, color=info["wall_color"], opacity=info["wall_opacity"], smooth_shading=True)
    plot.add_mesh(tubes, scalars="speed", cmap=palette, clim=[0,info["color_max_m_s"]],
                  smooth_shading=True, ambient=.25, specular=.15,
                  scalar_bar_args=dict(title="Speed (m/s)", vertical=True, color="white",
                                       width=.10, height=.42, position_x=.82, position_y=.16,
                                       title_font_size=19, label_font_size=15, fmt="%.1f", n_labels=5))
    plot.add_text(f"t = {info['preview_time_s']:.2f} s", position="upper_left", font_size=14,
                  font="arial", color="white")
    plot.camera_position = [info["camera_position"], info["camera_target"], info["camera_up"]]
    plot.enable_parallel_projection()
    plot.camera.parallel_scale = info["parallel_scale_m"]
    plot.show(screenshot=str(directory / "preview.png"), auto_close=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "preview"))
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--time", type=float, default=4.17, help="Requested time for the preview in seconds")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.directory.resolve(), args.time)
    else:
        preview(args.directory.resolve())
