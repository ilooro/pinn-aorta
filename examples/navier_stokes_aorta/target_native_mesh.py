"""Build a wall-fitted finite-volume graph from the original OpenFOAM mesh only."""
import argparse
from pathlib import Path
import re
import time

import numpy as np
from scipy.spatial import cKDTree

from .three_frame_prepare import REPO


FOAM = REPO.parent / "inlet_refine/constant_last/polyMesh"
OUT = REPO / "artifacts/target10/native"


def header(stream):
    while True:
        line = stream.readline()
        if not line:
            raise ValueError("Missing OpenFOAM list header")
        if line.strip().isdigit():
            count = int(line)
            if stream.readline().strip() != b"(":
                raise ValueError("Bad OpenFOAM list")
            return count


def numeric(path, dtype, columns=1):
    with path.open("rb") as f:
        n = header(f)
        data = np.empty((n,columns), dtype=dtype)
        index = 0
        while index < n:
            lines = f.readlines(4_000_000)
            if not lines:
                raise ValueError("Truncated list")
            block = b" ".join(lines[:n-index]).replace(b"(",b" ").replace(b")",b" ")
            v = np.fromstring(block, sep=" ", dtype=dtype).reshape(-1,columns)
            data[index:index+len(v)] = v
            index += len(v)
    return data.ravel() if columns == 1 else data


def faces(points):
    with (FOAM/"faces").open("rb") as f:
        n = header(f)
        centre = np.empty((n,3), "f4")
        normal = np.empty_like(centre)
        pos = 0
        while pos < n:
            lines = f.readlines(4_000_000)[:n-pos]
            block = b"".join(lines)
            counts = np.fromiter((int(x) for x in re.findall(rb"(?m)^\s*(\d+)\(",block)), dtype="i4",
                                 count=len(lines))
            labels = np.fromstring(block.replace(b"(",b" ").replace(b")",b" "),sep=" ",dtype="i4")
            starts = np.cumsum(counts+1)-counts
            for k in np.unique(counts):
                rows = np.flatnonzero(counts == k)
                verts = points[labels[starts[rows,None]+np.arange(k)]]
                ref = verts.mean(1)
                a = verts-ref[:,None]
                cross = np.cross(a, np.roll(a,-1,axis=1))
                area = np.linalg.norm(cross,axis=2)
                centroid = ref + (area[:,:,None]*(a+np.roll(a,-1,axis=1))).sum(1)/(3*area.sum(1)[:,None])
                centre[pos+rows] = centroid
                normal[pos+rows] = .5*cross.sum(1)
            pos += len(lines)
    return centre, normal


def accumulate(o, v, size):
    if v.ndim == 1:
        return np.bincount(o, weights=v, minlength=size)
    return np.stack([np.bincount(o, weights=c, minlength=size) for c in v.T],1)


def original(out):
    start = time.perf_counter()
    out.mkdir(parents=True,exist_ok=False)
    owner = numeric(FOAM/"owner","i4")
    neighbour = numeric(FOAM/"neighbour","i4")
    points = numeric(FOAM/"points","f8",3)
    fc,sf = faces(points)
    del points
    ni = len(neighbour)
    n = int(max(owner.max(),neighbour.max()))+1
    def cell_sum(v):
        return accumulate(owner,v,n)+accumulate(neighbour,v[:ni],n)
    ref = (cell_sum(fc) / (np.bincount(owner,minlength=n)+np.bincount(neighbour,minlength=n))[:,None]).astype("f4")
    vol = np.zeros(n)
    moment = np.zeros((n,3))
    for sign, end, ids in ((1,len(fc),owner),(-1,ni,neighbour)):
        for first in range(0,end,500000):
            sl = slice(first,min(first+500000,end))
            ix = ids[sl]
            delta = fc[sl]-ref[ix]
            v = sign*np.einsum("ij,ij->i",delta,sf[sl])/3
            np.add.at(vol,ix,v)
            np.add.at(moment,ix,.75*delta*v[:,None])
    if np.any(vol <= 0):
        raise ValueError(f"Nonpositive cell volumes: {np.sum(vol<=0)}")
    cc = (ref+moment/vol[:,None]).astype("f4")
    names = ("inlet","aortaWall","outlet1","outlet2")
    patch = np.zeros(len(fc)-ni, "i1")
    boundary = (FOAM/"boundary").read_text()
    for i,name in enumerate(names):
        body = re.search(r"\b"+name+r"\s*\{([^}]+)\}",boundary)[1]
        psize = int(re.search(r"nFaces\s+(\d+)",body)[1])
        offset = int(re.search(r"startFace\s+(\d+)",body)[1])-ni
        patch[offset:offset+psize] = i
    for name,v in (("owner",owner),("neighbour",neighbour),("fc",fc),("sf",sf),("cc",cc),("vol",vol),("patch",patch)):
        np.save(out/(name+".npy"),v)
    print(f"Original cells={n}, volume={vol.sum():.8g} m3, {time.perf_counter()-start:.1f}s",flush=True)


def index3(x,spacing):
    keys = np.floor(x/spacing).astype(np.int32)
    keys -= keys.min(0)
    return np.ravel_multi_index(keys.T,keys.max(0)+1)


def aggregate(source,out,spacing,refined_layers=False,map_out=None,map_only=False):
    start=time.perf_counter()
    get=lambda k:np.load(source/(k+".npy"),mmap_mode="r")
    cc,vol,owner,neigh,fc,sf,patch=map(get,("cc","vol","owner","neighbour","fc","sf","patch"))
    ni=len(neigh)
    wall = fc[ni:][patch==1]
    area = sf[ni:][patch==1]
    normal = area/np.linalg.norm(area,axis=1)[:,None]
    tree = cKDTree(wall)
    ds,ids=tree.query(cc,k=1,workers=4)
    delta=cc-wall[ids]
    depth = np.abs(np.einsum("ij,ij->i",delta,normal[ids]))
    near=(depth<.0013)&(ds<.0016)
    # Connected columns near the wall preserve its normal resolution after tangential aggregation.
    tiles,wall_ix=np.unique(index3(wall,spacing),return_inverse=True)
    areas=np.linalg.norm(area,axis=1)
    centres=accumulate(wall_ix,wall*areas[:,None],len(tiles))/accumulate(wall_ix,areas,len(tiles))[:,None]
    nearest=cKDTree(centres).query(wall[ids[near]],workers=4)[1]
    edges_um=([16,35,60,90,130,190,265,360,480,650,850,1100] if refined_layers
              else [35,85,160,280,480,780])
    bands=np.searchsorted(np.asarray(edges_um)*1e-6,depth[near])
    bulk_id=index3(cc,spacing)
    key=bulk_id.copy()
    key[near]=bulk_id.max()+1+nearest*(len(edges_um)+1)+bands
    _,group=np.unique(key,return_inverse=True)
    group=group.astype("i4")
    n=group.max()+1
    volume=accumulate(group,vol,n)
    if map_out is not None:
        if map_out.exists(): raise FileExistsError(map_out)
        if map_only:
            with np.load(out) as original_grid:
                if not np.array_equal(original_grid["volume"],volume):
                    raise ValueError("Restriction map and existing finite volumes differ")
        np.save(map_out,group)
        if map_only: return
    centre=accumulate(group,cc*vol[:,None],n)/volume[:,None]
    g1,g2=group[owner[:ni]],group[neigh]
    keep=g1!=g2
    ids=np.flatnonzero(keep)
    lo=np.minimum(g1[ids],g2[ids]); hi=np.maximum(g1[ids],g2[ids])
    keys,inv=np.unique(lo.astype("i8")*n+hi,return_inverse=True)
    num=len(keys)
    s=accumulate(inv,sf[ids]*np.where(g1[ids]==lo,1.,-1.)[:,None],num)
    a=np.linalg.norm(sf[ids],axis=1)
    f=accumulate(inv,fc[ids]*a[:,None],num)/accumulate(inv,a,num)[:,None]
    i,j=keys//n,keys%n
    # Keep exterior faces individually. Exact inlet quadrature is inexpensive compared with the volume graph.
    b=group[owner[ni:]]
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    np.savez_compressed(out, cc=centre,volume=volume,i=i.astype("i4"),j=j.astype("i4"),sf=s,fc=f,
                        boundary_owner=b,boundary_patch=patch,boundary_sf=sf[ni:],boundary_fc=fc[ni:],
                        wall_depth=accumulate(group,depth*vol,n)/volume,spacing=spacing,wall_edges_um=edges_um)
    print(f"Aggregated {n} cells, {num} connections, {time.perf_counter()-start:.1f}s: {out}",flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--original",action="store_true")
    a.add_argument("--source",type=Path,default=OUT/"original")
    a.add_argument("--spacing",type=float,default=.0010)
    a.add_argument("--refined-layers",action="store_true")
    a.add_argument("--map-out",type=Path)
    a.add_argument("--map-only",action="store_true")
    a.add_argument("--out",type=Path)
    args=a.parse_args()
    if args.original: original(args.source)
    if args.out: aggregate(args.source,args.out,args.spacing,args.refined_layers,args.map_out,args.map_only)
