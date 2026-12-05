"""Integrate the frozen PINN velocity on four independently supplied section geometries."""
import argparse
from pathlib import Path

import numpy as np
import torch
from vtkmodules.util.numpy_support import vtk_to_numpy
from vtkmodules.vtkIOXML import vtkXMLPolyDataReader

from examples.navier_stokes_aorta.inlet_profile import ContinuousInletProfile
from ..neural10_data import read_json, sha, verify, write_json
from ..neural_pinn.field import load_model


def geometry(path):
    reader=vtkXMLPolyDataReader()
    reader.SetFileName(str(path))
    reader.UpdateInformation()
    for selection in (reader.GetPointDataArraySelection(),reader.GetCellDataArraySelection()):
        selection.DisableAllArrays()
    reader.Update()
    poly=reader.GetOutput()
    if poly.GetPointData().GetNumberOfArrays() or poly.GetCellData().GetNumberOfArrays():
        raise RuntimeError("Only the geometry may be loaded")
    x=vtk_to_numpy(poly.GetPoints().GetData()).astype("f8")
    polygons=poly.GetPolys()
    if not (np.diff(vtk_to_numpy(polygons.GetOffsetsArray()))==3).all():
        raise ValueError("Expected triangular sections")
    tri=x[vtk_to_numpy(polygons.GetConnectivityArray()).reshape(-1,3)]
    normal=.5*np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    normal[normal[:,2]>0]*=-1
    return tri,normal


@torch.inference_mode()
def integrate(net,tri,normals,times,device):
    # Integrate each spline mode once; the temporal weights are shared by all points.
    tensor=lambda a:torch.as_tensor(a,device=device,dtype=torch.float32)
    simple=tri.mean(1)
    points=np.stack([simple,*[(simple+tri[:,i])/2 for i in range(3)]],axis=1).astype("f4")
    main=jet=None
    check=0.
    table=net.modes_table()
    for row in range(0,len(points),128):
        x=points[row:row+128]
        n=len(x)
        xyz=tensor(x.reshape(-1,3))
        f=net.encode(xyz)
        spatial=torch.ones((n*4,1),device=device)
        if net.config.get("flux_sections_z"):
            spatial=torch.cat((spatial,net.flux_spatial_weights(xyz[:,2])),1)
        wall=torch.tanh(f["depth"]/.00045)
        anchor=net.anchor_modes(f)[:,:,:3]*wall[:,None,None]
        idx=net.node_lookup[f["ci"].long()]
        local=net._combine(table,idx,f["cw"])[:,:,:3]*(wall*f["envelope"])[:,None,None]
        area=torch.as_tensor(normals[row:row+n],device=device,dtype=torch.float64)
        def accumulate(field):
            shaped=field.double().reshape(n,4,-1,3)
            return torch.einsum("ncmk,nk,ncz->czm",shaped,area,spatial.double().reshape(n,4,-1)).cpu().numpy()
        m,j=accumulate(anchor),accumulate(local)
        main=m if main is None else main+m
        jet=j if jet is None else jet+j
        if row==0:
            tt=torch.tensor(np.resize([4.10,4.134,4.172,4.20],len(wall)),device=device,dtype=torch.float64)
            wm=net.clock(tt)[0].float()
            wj=jet_clock(net,tt).float()
            uv=(wm[:,:,None]*anchor).sum(1)+(wj[:,:,None]*local).sum(1)
            if net.config.get("flux_sections_z"):
                uv*=net.velocity_gain(xyz[:,2],tt)[:,None]
            check=float((uv-net.decode(f,tt)[:,:3]).abs().max())
            if check>2e-6:
                raise ValueError("Integrated-mode velocity differs from the checkpoint forward pass")
    tt=torch.as_tensor(times,device=device,dtype=torch.float64)
    wm=net.clock(tt)[0].cpu().numpy()
    wj=jet_clock(net,tt).cpu().numpy()
    modes=main@wm.T+jet@wj.T
    q=modes[:,0].copy()
    if net.config.get("flux_sections_z"):
        q+=np.einsum("czt,tz->ct",modes[:,1:],net.flux_temporal_amplitudes(tt).cpu().numpy())
    return q[0],q[1:].mean(0),check


def jet_clock(net,t):
    slabs=net.config["slabs"]
    left,_,s=net.temporal.segment(t)
    index=left.argmax(1)
    phase=(s*slabs).clamp(0,slabs)
    k=phase.floor().long().clamp(0,slabs-1)
    r=phase-k
    w=t.new_zeros((len(t),2*(slabs-1)))
    for knot,weight in ((k,1-r),(k+1,r)):
        selected=(knot>0)&(knot<slabs)
        w[torch.where(selected)[0],index[selected]*(slabs-1)+knot[selected]-1]+=weight[selected]
    return w


def audit(a):
    source=read_json(a.checkpoint.with_name("freeze.json"))
    verify(a.checkpoint,source["model_sha256"])
    torch.set_num_threads(2)
    net=load_model(a.checkpoint,a.device)
    law=ContinuousInletProfile(a.law)
    times=np.linspace(4.10,4.20,101)
    target=law.flow(times)
    results=[]
    for i in range(1,5):
        mesh=a.slices/f"slice{i}_mesh.vtp"
        tri,area=geometry(mesh)
        centroid,flow,diff=integrate(net,tri,area,times,a.device)
        rel=100*(flow-target)/target
        results.append(dict(section=i,mesh_sha256=sha(mesh),triangles=len(tri),
             area_m2=float(np.linalg.norm(area,axis=1).sum()),centroid_m=tri.mean((0,1)).tolist(),
             oriented_normal=(area.sum(0)/np.linalg.norm(area.sum(0))).tolist(),
             Q_PINN_m3_s=flow.tolist(),signed_difference_pct=rel.tolist(),min_pct=float(rel.min()),max_pct=float(rel.max()),
             max_abs_pct=float(abs(rel).max()),rms_pct=float(np.sqrt(np.mean(rel**2))),
             quadrature_check_max_difference_pct_Qin=float(np.max(abs(centroid-flow)/target)*100),
             max_abs_modal_vs_direct_m_s=diff))
        print(i,results[-1]["min_pct"],results[-1]["max_pct"],flush=True)
    write_json(a.out,dict(checkpoint_sha256=source["model_sha256"],script_sha256=sha(Path(__file__)),
          inlet_law_sha256=sha(a.law),times_s=times.tolist(),prescribed_Q_m3_s=target.tolist(),slices=results,
          quadrature="Three-point triangle rule of degree 2; triangle centroids independently cross-check the same integral.",
          orientation="Each cross-section normal points downstream, toward negative z.",
          field_sources="Only PINN U and the independently prescribed inlet waveform; reader disabled every VTP point/cell array."))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--slices",type=Path,required=True)
    p.add_argument("--law",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--device",default="cpu")
    audit(p.parse_args())
