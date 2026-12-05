"""Linear divergence of the two no-slip-gated spline velocity banks."""
import numpy as np
from scipy.sparse import csr_matrix
import torch


class Divergence:
    """Apply the normal operator of a spatial continuity penalty in physical coordinates."""

    def __init__(self, model, xyz, strength):
        self.nodes = len(model.coefficients)
        self.frames = len(model.config["frames"])
        n = len(xyz)
        width = 2*3*64
        indices = np.empty((n,width),dtype="i4")
        values = np.empty((n,width),dtype="f4")
        self.strength = strength
        for row in range(0,n,1024):
            points = torch.from_numpy(xyz[row:row+1024]).requires_grad_(True)
            depth = model.depth(points)
            normal, = torch.autograd.grad(depth.sum(),points)
            with torch.no_grad():
                idx, basis = model.grid(points)
                frac = ((points-model.grid.origin)/model.grid.spacing).frac()
                kernel = torch.stack(((1-frac)**3,4-6*frac**2+3*frac**3,
                                      1+3*frac+3*frac**2-3*frac**3,frac**3),dim=-1)/6
                derivative = torch.stack((-(1-frac)**2/2, -2*frac+1.5*frac**2,
                                          .5+frac-1.5*frac**2, frac**2/2),dim=-1)
                gate = (depth/.00045).tanh()
                surface = (-depth/.00045).exp()
                gates = (gate*(1-surface),gate*surface)
                gate_slopes = ((1-gate.square())*(1-surface)+gate*surface,
                               (1-gate.square())*surface-gate*surface)
                ids = model.lookup[idx].numpy()
                for axis in range(3):
                    bx, by, bz = [derivative[:,axis] if k==axis else kernel[:,k] for k in range(3)]
                    db = (bx[:,:,None,None]*by[:,None,:,None]*bz[:,None,None,:]).flatten(1)
                    for bank in (0,1):
                        offset = 3*bank+axis
                        sl = slice(64*offset,64*(offset+1))
                        indices[row:row+len(points),sl] = ids+offset*self.nodes
                        dgate = (model.grid.spacing/.00045)*gate_slopes[bank]*normal[:,axis]
                        # The derivative is h*du_i/dx_i, in the same units as velocity.
                        values[row:row+len(points),sl] = (gates[bank][:,None]*db + dgate[:,None]*basis).numpy()
        self.matrix = csr_matrix((values.ravel(),indices.ravel(),np.arange(0,n*width+1,width,dtype="i4")),
                                 shape=(n,6*self.nodes))
        self.transpose = self.matrix.T.tocsr()
        diagonal = np.zeros(6*self.nodes,dtype="f8")
        for row in range(0,n,4096):
            sl = slice(row,row+4096)
            diagonal += np.bincount(indices[sl].ravel(), values[sl].ravel()**2, minlength=len(diagonal))
        self.diag = strength*diagonal.astype("f4").reshape(2,3,self.nodes).transpose(0,2,1)

    def add_normal(self, out, c):
        shape = (2,self.nodes,self.frames,3)
        packed = np.ascontiguousarray(c[:,:,:3*self.frames].reshape(shape).transpose(0,3,1,2)).reshape(-1,self.frames)
        d = self.matrix @ packed
        dc = (self.transpose @ d).reshape(2,3,self.nodes,self.frames).transpose(0,2,3,1)
        out[:,:,:3*self.frames] += self.strength*dc.reshape(2,self.nodes,-1)

    def add_diag(self, diag):
        diag[:,:,:3*self.frames].reshape(2,self.nodes,self.frames,3)[:] += self.diag[:,:,None,:]
