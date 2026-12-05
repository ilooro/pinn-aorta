"""Open the prepared aorta series in ParaView or run with pvpython."""
import json
import os
from pathlib import Path

from paraview import simple as pv


def open_aorta(directory):
    directory = Path(directory).resolve()
    info = json.loads((directory / "scene.json").read_text(encoding="utf-8"))
    pv._DisableFirstRenderCameraReset()
    volume = pv.PVDReader(registrationName="Aorta - velocity and pressure",
                          FileName=str(directory / "aorta.pvd"))
    wall = pv.XMLPolyDataReader(registrationName="Aorta wall",
                               FileName=[str(directory / "wall.vtp")])
    lines = pv.PVDReader(registrationName="Instantaneous streamlines",
                         FileName=str(directory / "streamlines.pvd"))
    tubes = pv.Tube(registrationName="Streamlines coloured by speed", Input=lines)
    tubes.Radius = info["tube_radius_m"]
    tubes.NumberofSides = 12
    tubes.VaryRadius = "Off"
    view = pv.GetActiveViewOrCreate("RenderView")
    view.ViewSize = info["image_size"]
    view.OrientationAxesVisibility = 0
    if "UseColorPaletteForBackground" in view.ListProperties():
        view.UseColorPaletteForBackground = 0
    view.Background = info["background"]
    surface = pv.Show(wall, view)
    surface.Representation = "Surface"
    surface.DiffuseColor = info["wall_color"]
    surface.AmbientColor = info["wall_color"]
    surface.Opacity = info["wall_opacity"]
    # wall.vtp contains geometry only and already uses solid colouring.
    flow = pv.Show(tubes, view)
    pv.ColorBy(flow, ("POINTS", "speed"))
    table = pv.GetColorTransferFunction("speed")
    vmax = info["color_max_m_s"]
    table.ColorSpace = "RGB"
    table.RGBPoints = [n for fraction, rgb in info["palette"] for n in [fraction*vmax, *rgb]]
    table.RescaleTransferFunction(0, vmax)
    flow.SetScalarBarVisibility(view, True)
    legend = pv.GetScalarBar(table, view)
    legend.Title = "Speed"
    legend.ComponentTitle = "(m/s)"
    legend.TitleColor = [0.94, 0.96, 0.98]
    legend.LabelColor = [0.94, 0.96, 0.98]
    legend.WindowLocation = "Any Location"
    legend.Position = [0.81, 0.16]
    legend.ScalarBarLength = 0.43
    legend.TitleFontSize = 16
    legend.LabelFontSize = 13
    pv.Hide(lines, view)
    pv.Hide(volume, view)
    animation = pv.GetAnimationScene()
    animation.UpdateAnimationUsingDataTimeSteps()
    animation.AnimationTime = info["preview_time_s"]
    view.ViewTime = info["preview_time_s"]
    view.CameraPosition = info["camera_position"]
    view.CameraFocalPoint = info["camera_target"]
    view.CameraViewUp = info["camera_up"]
    view.CameraParallelProjection = 1
    view.CameraParallelScale = info["parallel_scale_m"]
    pv.SetActiveSource(tubes)
    pv.Render(view)
    return view


def find_bundle():
    script_dir = Path(globals().get("__file__", "open_aorta.py")).resolve().parent
    candidates = [
        os.environ.get("AORTA_PARAVIEW_DIR"),
        script_dir,
        Path.cwd(),
        script_dir / "../../artifacts/target10/paraview",
        Path.cwd() / "artifacts/target10/paraview",
    ]
    for candidate in candidates:
        if candidate and (Path(candidate) / "scene.json").is_file():
            return Path(candidate)
    raise FileNotFoundError("Set AORTA_PARAVIEW_DIR to the directory containing scene.json and aorta.pvd")


if __name__ == "__main__":
    folder = find_bundle()
    open_aorta(folder)
    pv.SaveState(str(folder / "aorta_flow.pvsm"))
