"""Export a frozen PINN's recovered fields on the original CFD volume mesh."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pyvista as pv
import torch
import vtk
from vtk.util.numpy_support import numpy_to_vtk

from examples.navier_stokes_aorta.direct_embedding.transfer import spatial_factors, time_weights, trajectories
from ..neural10_data import read_json, sha, write_json
from ..neural_pinn.field import load_model
from examples.navier_stokes_aorta.three_frame_prepare import NATIVE, read_mesh


def export(checkpoint, output, frames, batch, device):
    start = perf_counter()
    if output.exists() or output.suffix.lower() != ".vtu":
        raise ValueError("Supply a new .vtu destination")
    if len(set(frames)) != len(frames) or batch <= 0:
        raise ValueError("Expected unique frame IDs and a positive batch size")
    digest = sha(checkpoint)
    if digest != read_json(checkpoint.with_name("freeze.json"))["model_sha256"]:
        raise ValueError("The checkpoint differs from its training freeze")
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = load_model(checkpoint, device).eval()
    source = NATIVE / "inner/source_4.10.vtu"
    mesh = read_mesh(source, fields=())
    if mesh.point_data.keys() or mesh.cell_data.keys():
        raise ValueError("Reference field unexpectedly enabled on export mesh")
    mesh.clear_data()
    points = np.asarray(mesh.points)
    velocities = [np.empty((len(points),3), dtype="f4") for _ in frames]
    pressures = [np.empty(len(points), dtype="f4") for _ in frames]
    with torch.inference_mode():
        t = torch.tensor(np.asarray(frames)/100, device=device, dtype=torch.float32)
        wu, wp = time_weights(model, t)
        for i in range(0, len(points), batch):
            sl = slice(i, min(i+batch,len(points)))
            x = torch.as_tensor(points[sl], device=device, dtype=torch.float32)
            # These operators evaluate the saved neural branches. The spatial
            # portion is shared across times, including the local jet table.
            modes, depth, _ = spatial_factors(model, x, None, batch)
            values = trajectories(modes, wu, wp)
            values[:, :, :3] *= torch.tanh(depth/.00045)[:, None, None]
            if model.config.get("flux_sections_z"):
                z=x[:,2,None].expand(-1,len(t)).reshape(-1)
                times=t.expand(len(x),-1).reshape(-1)
                values[:,:,:3] *= model.velocity_gain(z,times).reshape(len(x),len(t),1)
            values[:, :, 3] *= model.outlet_gate(x)[:, None]
            a = values.cpu().numpy()
            if not np.isfinite(a).all():
                raise ValueError(f"Nonfinite predicted field at native point block {i}")
            for j in range(len(frames)):
                velocities[j][sl], pressures[j][sl] = a[:,j,:3], a[:,j,3]
    for j, frame in enumerate(frames):
        for name, values in ((f"U_{frame/100:.2f}", velocities[j]), (f"p_{frame/100:.2f}", pressures[j])):
            array = numpy_to_vtk(values, deep=False)
            array.SetName(name)
            mesh.GetPointData().AddArray(array)
    temp = output.with_suffix(".partial.vtu")
    writer = vtk.vtkXMLUnstructuredGridWriter()
    writer.SetFileName(str(temp))
    writer.SetInputData(mesh)
    writer.SetDataModeToAppended()
    writer.EncodeAppendedDataOff()
    writer.SetCompressorTypeToLZ4()
    writer.SetHeaderTypeToUInt64()
    if writer.Write() != 1:
        raise OSError("VTK writer did not finish")
    point_count, cell_count = mesh.n_points, mesh.n_cells
    ids = np.random.default_rng(67021).choice(point_count, size=80, replace=False)
    queries = points[ids].copy()
    del writer, mesh, pressures, velocities, points, values, array
    restored = pv.read(temp)
    if (restored.n_points,restored.n_cells) != (point_count,cell_count):
        raise ValueError("Saved topology differs from native geometry")
    np.testing.assert_array_equal(restored.points[ids], queries)
    max_delta = 0.
    with torch.inference_mode():
        x = torch.as_tensor(queries, device=device, dtype=torch.float32)
        for frame in frames:
            t = torch.full((len(x),1),frame/100,device=device, dtype=x.dtype)
            expected = model(torch.cat((x,t),dim=1)).cpu().numpy()
            reopened = np.column_stack((restored[f"U_{frame/100:.2f}"][ids],restored[f"p_{frame/100:.2f}"][ids]))
            np.testing.assert_allclose(reopened, expected, rtol=3e-5, atol=4e-6)
            max_delta = max(max_delta,float(np.max(np.abs(reopened-expected))))
    del restored
    temp.replace(output)
    write_json(output.with_suffix(".json"), dict(checkpoint_sha256=digest, frames=frames, geometry=str(source),
               loaded_cfd_arrays=[], points=point_count, cells=cell_count, units={"U":"m/s","p":"m2/s2"},
               checked_native_points_per_frame=len(ids), max_abs_difference_from_normal_forward=max_delta,
               sha256=sha(output), bytes=output.stat().st_size, elapsed_s=perf_counter()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--frames",type=int,nargs="+",default=list(range(410,421)),choices=range(410,421))
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--batch",type=int,default=2048)
    args = parser.parse_args()
    export(args.checkpoint,args.output,args.frames,args.batch,args.device)
