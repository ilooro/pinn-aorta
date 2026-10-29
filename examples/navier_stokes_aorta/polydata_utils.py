import vtk
# import vmtk
import numpy as np
import math


from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.util.numpy_support import numpy_to_vtk
# from vmtk import vtkvmtk


def read_vtp(fn_vtp):
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(fn_vtp)
    reader.Update()
    polydata = reader.GetOutput()
    return polydata


def write_vtp(vtkpoly, vtp_name='sf.vtp'):
    writer = vtk.vtkXMLPolyDataWriter()
    writer.SetFileName(vtp_name)
    writer.SetInputData(vtkpoly)
    writer.SetDataModeToAscii()
    writer.Write()
    return 0


def write_stl(vtkpoly, f_name='sf.stl'):
    writer = vtk.vtkSTLWriter()
    writer.SetFileName(f_name)
    writer.SetInputData(vtkpoly)
    writer.Write()
    return 0


def load_stl(fn_stl):
    """Load the given STL file, and return a vtkPolyData object for it."""
    reader = vtk.vtkSTLReader()
    reader.SetFileName(fn_stl)
    reader.Update()
    polydata = reader.GetOutput()
    return polydata


def fill_hole(poly, size=1.):
    """
    Fill holes in VTK PolyData

    Args:
        poly: VTK PolyData to fill
        size: max size of the hole to fill
    Returns:
        poly: filled VTK PolyData
    """
    filler = vtk.vtkFillHolesFilter()
    filler.SetInputData(poly)
    filler.SetHoleSize(size)
    filler.Update()

    return filler.GetOutput()


def clean_poly(poly):
    cleanFilter = vtk.vtkCleanPolyData()
    cleanFilter.PointMergingOn()
    cleanFilter.SetInputData(poly)
    cleanFilter.Update()
    clean_poly = cleanFilter.GetOutput()
    return clean_poly


def remesh(patch, percent=0.3):

    from pymeshlab import MeshSet, Percentage
    path_patch = 'temp.stl'
    write_stl(patch, path_patch)

    ms = MeshSet()
    ms.load_new_mesh(path_patch)
    p = Percentage(percent)
    ms.meshing_isotropic_explicit_remeshing(iterations=20, targetlen=p)
    ms.save_current_mesh(path_patch)

    patch_ = load_stl(path_patch)
    return patch_


def remesh_vmtk(polydata, TargetEdgeLength=0.5, number_iteration=5):

    TargetArea = 0.25 * 3.0 ** 0.5 * TargetEdgeLength ** 2
    surfaceRemeshing = vtkvmtk.vtkvmtkPolyDataSurfaceRemeshing()
    surfaceRemeshing.SetInputData(polydata)

    surfaceRemeshing.SetTargetArea(TargetArea)
    surfaceRemeshing.SetTargetAreaFactor(1.0)
    surfaceRemeshing.SetTriangleSplitFactor(5.0)
    surfaceRemeshing.SetMaxArea(10)
    surfaceRemeshing.SetMinArea(0.000000000001)
    surfaceRemeshing.SetNumberOfIterations(number_iteration)
    surfaceRemeshing.SetNumberOfConnectivityOptimizationIterations(20)
    surfaceRemeshing.SetRelaxation(0.5)
    surfaceRemeshing.SetMinAreaFactor(0.2)
    surfaceRemeshing.SetAspectRatioThreshold(1.2)
    surfaceRemeshing.SetInternalAngleTolerance(0.0)
    surfaceRemeshing.SetNormalAngleTolerance(0.2)
    surfaceRemeshing.SetCollapseAngleThreshold(0.2)
    surfaceRemeshing.SetPreserveBoundaryEdges(0)
    surfaceRemeshing.Update()

    return surfaceRemeshing.GetOutput()


def triangulate(polydata):
    tf = vtk.vtkTriangleFilter()
    tf.SetInputData(polydata)
    tf.Update()
    return clean_poly(tf.GetOutput())


def separate_disconnected_polydata(poly):
    """
    Separate disconnected PolyData into separate PolyData objects
    Args:
        poly: VTK PolyData
    Returns:
        components: list of VTK PolyData objects
    """
    cc_filter = vtk.vtkPolyDataConnectivityFilter()
    cc_filter.SetInputData(poly)
    cc_filter.SetExtractionModeToSpecifiedRegions()
    components = list()
    idx = 0
    while True:
        cc_filter.AddSpecifiedRegion(idx)
        cc_filter.Update()

        component = vtk.vtkPolyData()
        component.DeepCopy(cc_filter.GetOutput())
        component = clean_poly(component)
        # Make sure we got something
        if component.GetNumberOfCells() <= 0:
            break
        components.append(component)
        cc_filter.DeleteSpecifiedRegion(idx)
        idx += 1
    return components


def append_polydata(polys):
    appendFilter = vtk.vtkAppendPolyData()
    if isinstance(polys, dict):

        for name_branch, poly in polys.items():
            appendFilter.AddInputData(poly)

    if isinstance(polys, list):

        for poly in polys:
            appendFilter.AddInputData(poly)

    appendFilter.Update()
    cleanFilter = vtk.vtkCleanPolyData()
    cleanFilter.PointMergingOn()
    cleanFilter.SetInputConnection(appendFilter.GetOutputPort())
    cleanFilter.Update()
    clean_poly = cleanFilter.GetOutput()
    # write_vtp(clean_poly, 'append_polys.vtp')
    return clean_poly


def add_VTKarray_to_poly(poly_, np_array, array_name, data_type='PointData'):

    poly = vtk.vtkPolyData()
    poly.DeepCopy(poly_)

    vtk_array = numpy_to_vtk(np_array)

    if np_array.ndim != 1:
        number_of_components = max(np_array.shape[1], 1)
    else:
        number_of_components = 1

    vtk_array.SetNumberOfComponents(number_of_components)
    vtk_array.SetName(array_name)

    if data_type == 'PointData':
        poly.GetPointData().AddArray(vtk_array)
    else:
        poly.GetCellData().AddArray(vtk_array)

    return poly


def remove_VTKarray_from_poly(poly, array_name, data_type='PointData'):

    if data_type == 'PointData':
        poly.GetPointData().RemoveArray(array_name)
    else:
        poly.GetCellData().RemoveArray(array_name)

    return poly


def slice_poly(vtkpoly, point, normal, closest_origin=True):
    """
    Slice polydata with plane(origin, normal)
    :param point: origin
    :param normal:
    :return: slice
    """
    plane = vtk.vtkPlane()
    plane.SetOrigin(point)
    plane.SetNormal(normal)

    cutter = vtk.vtkCutter()
    cutter.SetCutFunction(plane)
    cutter.SetInputData(vtkpoly)
    cutter.Update()
    slice = cutter.GetOutput()

    if closest_origin and slice.GetNumberOfPoints!=0:

        slice_ = separate_disconnected_polydata(slice)
        distance = []

        for slice in slice_:
            p = np.array(slice.GetCenter())
            distSquared = vtk.vtkMath.Distance2BetweenPoints(p, point)
            dist = math.sqrt(distSquared)
            distance.append(dist)

        close_slice_index = np.where(distance == np.min(distance))[0]

        return slice_[close_slice_index[0]]
    else:
        return slice


def extract_slice_points(slice):
    pts = [1, 1, 1]
    for index in range(slice.GetNumberOfPoints()):
        pt = np.array(slice.GetPoints().GetPoint(index))
        pts = np.vstack((pts, pt))

    pts = pts[1:, :]

    return pts


def extract_polydata_points(polydata: object) -> object:
    points = vtk_to_numpy(polydata.GetPoints().GetData())
    return points


def create_pointcloud_polydata(points, colors=None):
    """
    Creates a vtkPolyData object with the point cloud from numpy arrays

    points: numpy.ndarray
        pointcloud with shape (n,3)

    Returns vtkPolyData object
    """

    vpoints = vtk.vtkPoints()
    vpoints.SetNumberOfPoints(points.shape[0])
    for i in range(points.shape[0]):
        vpoints.SetPoint(i, points[i])

    vpoly = vtk.vtkPolyData()
    vpoly.SetPoints(vpoints)
    vcells = vtk.vtkCellArray()

    for i in range(points.shape[0]):
        vcells.InsertNextCell(1)
        vcells.InsertCellPoint(i)

    vpoly.SetVerts(vcells)

    return vpoly


def extract_field_from_poly(polydata, field_name, data_type='PointData'):
    if data_type == 'PointData':
        field = vtk_to_numpy(polydata.GetPointData().GetArray(field_name))
    if data_type == 'CellData':
        try:
            field = vtk_to_numpy(polydata.GetCellData().GetArray(field_name))
        except:
            print('cells')
            pointToCell = vtk.vtkPointDataToCellData()
            pointToCell.SetInputData(polydata)
            pointToCell.AddPointDataArray(field_name)
            pointToCell.PassPointDataOn()
            pointToCell.Update()

            field = vtk_to_numpy(pointToCell.GetOutput().GetCellData().GetArray(field_name))

    return field


def compute_normals(surface):
    """
    Warning: may change polygonal orientation, connectivity array
    :param surface:
    :return:
    """
    normals = vtk.vtkPolyDataNormals()
    normals.SetComputeCellNormals(True)
    normals.SetComputePointNormals(True)
    normals.SetSplitting(False)
    normals.SetFlipNormals(False)
    normals.SetConsistency(True)
    normals.SetAutoOrientNormals(False)
    normals.SetNonManifoldTraversal(False)
    normals.SetFeatureAngle(10)
    normals.SetInputData(surface)
    normals.Update()
    normals_ = normals.GetOutput()
    return normals_


def compute_cells_area(surface_):
    """
    :param surface_:
    :return: np.array of cells_area
    Example: cellID_area = compute_cells_area(surface_)[cellID]
    """
    surface = vtk.vtkPolyData()
    surface.DeepCopy(surface_)

    alg = vtk.vtkCellSizeFilter()
    alg.SetInputDataObject(surface)
    alg.Update()
    cells_area = alg.GetOutputDataObject(0)
    return vtk_to_numpy(cells_area.GetCellData().GetArray('Area'))


def extract_cell_centers(surface) -> object:
    """
    :param surface:
    :return: np.array of centers coordinates
    """
    centers = vtk.vtkCellCenters()
    centers.SetInputData(surface)
    centers.VertexCellsOff()
    centers.Update()
    centers_array = extract_polydata_points(centers.GetOutput())
    return centers_array


def extract_largest_connected_region(polydata):
    polys = separate_disconnected_polydata(polydata)
    if polys:
        n_max = polys[0].GetNumberOfPoints()
        i = 0
        for poly in polys:
            n = poly.GetNumberOfPoints()
            n_max = max(n_max, n)
            if n_max == n:
                idx = i
            i += 1
        return polys[idx]
    else:
        return polydata


def read_vtkPolyData(fn):
    reader_surffield = vtk.vtkPolyDataReader()
    reader_surffield.SetFileName(fn)
    reader_surffield.ReadAllVectorsOn()
    reader_surffield.ReadAllScalarsOn()
    reader_surffield.Update()
    surfdata = vtk.vtkPolyData()
    surfdata.DeepCopy(reader_surffield.GetOutput())
    return surfdata
