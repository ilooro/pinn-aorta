"""Certify finite-difference points against the geometry of the allowed 4.10 s mesh."""
import numpy as np
import vtk

from examples.navier_stokes_aorta.three_frame_prepare import NATIVE, read_mesh


def validate_stencils(x, h):
    """Return (valid mask, refined float32 spacing aligned with x, audit record).

    The centre and each of its six Cartesian legs must lie in identifiable
    native volume cells. Halve any failing spacing while the physical step is
    at least 0.2 micrometres and the float32 offsets remain distinct.
    """
    x = np.asarray(x, dtype="f4")
    step = np.array(h, dtype="f4", copy=True)
    if x.ndim != 2 or x.shape[1] != 3 or step.shape != (len(x),):
        raise ValueError("Expected (N, 3) coordinates and (N,) spacings")
    if not np.isfinite(x).all() or not np.isfinite(step).all() or np.any(step<=0):
        raise ValueError("Finite coordinates and positive finite spacings are required")
    mesh = read_mesh(NATIVE/"inner/source_4.10.vtu", fields=())
    # Match PyVista's find_containing_cell, retaining one locator across retries.
    locator = vtk.vtkCellLocator()
    locator.SetDataSet(mesh)
    locator.BuildLocator()

    def inside(points):
        return np.fromiter((locator.FindCell(p)>=0 for p in points),dtype=bool,count=len(points))

    center_ok = inside(x)
    floor = np.float32(2e-7)
    valid = center_ok & (step>=floor)
    todo = np.flatnonzero(valid)
    basis = np.eye(3,dtype="f4")[None]
    rounds = []
    shrunk = np.zeros(len(x),dtype=bool)
    while len(todo):
        base = x[todo,None]
        shift = step[todo,None,None]*basis
        plus,minus = base+shift,base-shift
        legs = np.concatenate((plus,minus),axis=1)
        ok = inside(legs.reshape(-1,3)).reshape(-1,6)
        distinct = np.concatenate(((plus!=base).any(2),(minus!=base).any(2)),axis=1)
        failed = todo[~(ok & distinct).all(1)]
        rounds.append(dict(checked=int(len(todo)),failed_sites=int(len(failed)),
                           outside_legs=int((~ok).sum()),collapsed_legs=int((~distinct).sum())))
        shrunk[failed] = True
        step[failed] *= .5
        valid[failed] = step[failed]>=floor
        todo = failed[valid[failed]]
    step[~valid] = 0
    record = dict(mesh="inner/source_4.10.vtu",field_arrays_loaded=[],minimum_h_m=float(floor),
                  proposed_sites=len(x),centres_outside=int((~center_ok).sum()),
                  accepted_sites=int(valid.sum()),excluded_sites=int((~valid).sum()),
                  accepted_after_shrinking=int((valid&shrunk).sum()),rounds=rounds)
    return valid,step,record
