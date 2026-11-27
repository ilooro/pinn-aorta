"""Build transverse flow quadrature directly from the checkpoint's vessel wall."""
import numpy as np
import pyvista as pv
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def contour(wall,z):
    cut=wall.slice(normal=(0,0,1),origin=(0,0,z)).clean()
    lines=cut.lines
    row=0
    pairs=[]
    while row<len(lines):
        n=lines[row]
        pts=lines[row+1:row+n+1]
        pairs.extend(zip(pts[:-1],pts[1:]))
        row+=n+1
    if not pairs:
        raise ValueError("No contour at this plane")
    pairs=np.asarray(pairs)
    degree=np.bincount(pairs.ravel(),minlength=cut.n_points)
    if (degree!=2).any():
        raise ValueError("Open or ambiguous wall contour")
    graph=csr_matrix((np.ones(len(pairs)),(pairs[:,0],pairs[:,1])),shape=(len(degree),len(degree)))
    count=connected_components(graph,directed=False,return_labels=False)
    return cut.points[pairs,:2].astype("f8"),int(count)


def chords(edges,y):
    x1,y1=edges[:,0].T
    x2,y2=edges[:,1].T
    hit=((y1<=y)&(y2>y))|((y2<=y)&(y1>y))
    xs=np.sort(x1[hit]+(y-y1[hit])*(x2[hit]-x1[hit])/(y2[hit]-y1[hit]))
    if len(xs)%2:
        raise ValueError("Unpaired contour crossings")
    return xs.reshape(-1,2)


def quadrature(edges,z,step):
    ys=np.unique(edges[:,:,1])
    exact=sum((b-a)*np.diff(chords(edges,(a+b)/2),axis=1).sum() for a,b in zip(ys,ys[1:]))
    count=int(np.ceil((ys[-1]-ys[0])/step))
    dy=(ys[-1]-ys[0])/count
    points=[]
    weights=[]
    for y in ys[0]+dy*(np.arange(count)+.5):
        for lo,hi in chords(edges,y):
            n=max(1,int(np.ceil((hi-lo)/step)))
            dx=(hi-lo)/n
            if dx>0:
                points.append(np.column_stack((lo+(np.arange(n)+.5)*dx,np.full(n,y),np.full(n,z))))
                weights.append(np.full(n,dx*dy))
    w=np.concatenate(weights)
    pre_error=100*(w.sum()/exact-1)
    w*=exact/w.sum()
    area=np.zeros((len(w),3))
    area[:,2]=-w
    return np.vstack(points).astype("f4"),area,exact,pre_error


def from_wall(state,step=.00025):
    vertices=state["wall_vertices"].cpu().numpy()
    faces=state["wall_faces"].cpu().numpy()
    wall=pv.PolyData(vertices,np.column_stack((np.full(len(faces),3),faces))).clean().triangulate()
    sections=[]
    records=[]
    centers=[]
    for requested in (-126.5+8*np.arange(16))/1000:
        errors=[]
        for shift in (0.,.0005,-.0005):
            z=float(requested+shift)
            try:
                e,count=contour(wall,z)
                points,area,exact,pre_error=quadrature(e,z,step)
            except ValueError as error:
                errors.append(str(error))
                continue
            sections.append((points,area))
            centers.append(z)
            records.append(dict(requested_z_m=float(requested),used_z_m=z,attempts=errors,
                                components=count,area_m2=exact,points=len(points),raw_area_error_pct=pre_error))
            break
        else:
            raise ValueError(f"No valid closed transverse section near {requested}: {errors}")
    if not np.isclose(np.asarray(centers),-.0785,rtol=0,atol=1e-8).any():
        raise ValueError("The registered jet section is unavailable")
    return sections,centers,records
