"""Matrix-free GPU optimization of integral residuals in the spline network weights."""
import numpy as np
import torch

from .neural10_gauss_newton import NU


def solve(obj, B, D, G, L, right, ridge, iterations):
    device = torch.device("cuda")
    def tensor(x):
        return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float32,device=device)
    def csr(a):
        a = a.tocsr()
        return torch.sparse_csr_tensor(torch.as_tensor(a.indptr.astype("i4",copy=False),device=device),
                    torch.as_tensor(a.indices.astype("i4",copy=False),device=device),tensor(a.data),
                    size=a.shape,device=device)
    def operators(a):
        return csr(a), csr(a.T)
    def mult(matrix, x):
        return torch.sparse.mm(matrix,x.reshape(x.shape[0],-1)).reshape(matrix.shape[0],*x.shape[1:])
    # The three Eulerian differential operators reuse the same full temporal
    # field. Keeping support and differentiation separate avoids wide sparse
    # products on the refined geometry.
    a, at = operators(obj.a)
    b, bt = operators(B)
    boundary_u,boundary_ut = operators(obj.i)
    boundary_p,boundary_pt = operators(obj.o)
    face = getattr(obj,"face",None)
    if face is None:
        af,aft,bf,bft = a,at,b,bt
        op = [operators(v) for v in D]
        gp = [operators(v) for v in G]
    else:
        af,aft = operators(face[0])
        bf,bft = operators(face[1])
        op=[operators(v) for v in face[2]]
        gp=[operators(v) for v in face[3]]
    l,lt = operators(L)
    w, dw = tensor(obj.w),tensor(obj.dw)
    sm,sd = tensor(obj.sm),tensor(obj.sd)
    base = tensor(obj.vel if face is None else face[4])
    scale = tensor(right)
    extra = getattr(obj,"extra_viscosity",None)
    extra = None if extra is None else tensor(extra)
    true_mix = (1-obj.stabilization_mix)**.5
    other_mix = obj.stabilization_mix**.5
    flux = [operators(m) for m in obj.flux] if hasattr(obj,"flux") else None
    def filter_time(v):
        return v if obj.center_rate==0 else v-obj.center_rate*v.mean(1,keepdim=True)
    def project(v,clock):
        return torch.einsum("nmc,tm->ntc",v,clock)
    def lift(v,clock):
        return torch.einsum("ntc,tm->nmc",v,clock)
    def apply(z):
        c = z*scale
        spatial_u = mult(a,c[...,:3])
        du = project(spatial_u,w)
        uf=du if face is None else project(mult(af,c[...,:3]),w)
        dp = project(mult(bf,c[...,3:]),w)
        lap = mult(l,du)
        momentum = project(spatial_u,dw)-NU*lap
        div = torch.zeros_like(du[...,:1])
        for e in range(3):
            jet = torch.cat((base[...,e:e+1]*uf+uf[...,e:e+1]*base,uf[...,e:e+1]),2)
            terms = mult(op[e][0],jet)
            momentum += terms[...,:3]
            div += terms[...,3:]
            momentum[...,e:e+1] += mult(gp[e][0],dp)
        ib = project(mult(boundary_u,c[...,:3]),w)*obj.ibc
        ob = project(mult(boundary_p,c[...,3:]),w)*obj.obc
        blocks = [(filter_time(momentum)*sm*true_mix).flatten(),(div*sd).flatten(),ib.flatten(),ob.flatten()]
        if extra is not None:
            blocks.append((filter_time(momentum-extra*lap)*sm*other_mix).flatten())
        if flux is not None:
            netflow=sum(mult(m[0],uf[...,axis:axis+1]) for axis,m in enumerate(flux))
            blocks.append((netflow*obj.flux_weight).flatten())
        return torch.cat(blocks)
    def transpose(v):
        tail = obj.stop[-1]+obj.o.shape[0]*obj.nt
        row,d,ib,ob = torch.tensor_split(v[:tail],obj.stop.tolist())
        r=filter_time(row.reshape(obj.ns,obj.nt,3)*sm)*true_mix
        div=d.reshape(obj.ns,obj.nt,1)*sd
        if extra is None:
            diffusion = NU*r
        else:
            stop=tail+obj.ns*obj.nt*3
            extra_r=filter_time(v[tail:stop].reshape(obj.ns,obj.nt,3)*sm)*other_mix
            r += extra_r
            diffusion = NU*r+extra*extra_r
            tail=stop
        y = -mult(lt,diffusion)
        yf=y if face is None else torch.zeros_like(base)
        if flux is not None:
            rf=v[tail:].reshape(obj.flux[0].shape[0],obj.nt,1)*obj.flux_weight
            for axis,m in enumerate(flux):
                yf[...,axis:axis+1]+=mult(m[1],rf)
        h = torch.zeros_like(base[...,:1])
        pair = torch.cat((r,div),2)
        for e in range(3):
            test = mult(op[e][1],pair)
            yf += base[...,e:e+1]*test[...,:3]
            yf[...,e:e+1] += (base*test[...,:3]).sum(2,keepdim=True)+test[...,3:4]
            h += mult(gp[e][1],r[...,e:e+1])
        cu = mult(at,lift(y,w)+lift(r,dw))
        if face is not None:
            cu+=mult(aft,lift(yf,w))
        cp = mult(bft,lift(h,w))
        cu += mult(boundary_ut,lift(ib.reshape(-1,obj.nt,3)*obj.ibc,w))
        cp += mult(boundary_pt,lift(ob.reshape(-1,obj.nt,1)*obj.obc,w))
        return torch.cat((cu,cp),2)*scale
    # Check the exact Jacobian transpose on independent deterministic vectors.
    random = torch.Generator(device="cuda").manual_seed(130073)
    probe = torch.randn(scale.shape,device=device,generator=random)
    test = torch.randn((len(obj.res),),device=device,generator=random)
    left = (apply(probe)*test).sum(dtype=torch.float64)
    right_dot = (probe*transpose(test)).sum(dtype=torch.float64)
    if not torch.isclose(left,right_dot,atol=.015,rtol=2e-4):
        raise ValueError(f"GPU Jacobian dot test failed: {left.item()}, {right_dot.item()}")
    residual = -tensor(obj.res)
    z = torch.zeros_like(scale)
    gradient = transpose(residual)
    direction = gradient.clone()
    dot = gradient.square().sum(dtype=torch.float64)
    initial_dot = dot.item()
    for it in range(1,iterations+1):
        image = apply(direction)
        denom = image.square().sum(dtype=torch.float64)+ridge**2*direction.square().sum(dtype=torch.float64)
        alpha = (dot/denom).float()
        z += alpha*direction
        residual -= alpha*image
        gradient = transpose(residual)-ridge**2*z
        new_dot = gradient.square().sum(dtype=torch.float64)
        direction = gradient+(new_dot/dot).float()*direction
        dot = new_dot
        if it%8 == 0 and dot.item() < initial_dot*1e-8:
            break
    value = (residual.square().sum(dtype=torch.float64)+ridge**2*z.square().sum(dtype=torch.float64)).sqrt()
    return (z*scale).cpu().numpy().astype("f8"), it, float(value)
