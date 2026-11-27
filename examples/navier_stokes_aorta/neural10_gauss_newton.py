"""Full-batch Gauss–Newton training of a coordinate PINN's temporal-mode weights.

The optimizer differentiates the momentum and continuity residuals of the
network with respect to its own spline weights. It never loads field labels.
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, lsmr
from scipy.spatial import cKDTree
import torch
from threadpoolctl import threadpool_limits

from .neural10_data import SOURCE, sha, write_json
from .neural10_model import CubicGrid, load_model
from .neural10_time import TemporalBasis


NU = 3.365e-6


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def spatial(model, xyz):
    features, modes, bubbles, gates = [], [], [], []
    with torch.no_grad():
        for start in range(0, len(xyz), 1024):
            f = model.encode(tensor(xyz[start:start+1024]))
            a, b, g = model.spatial(f)
            features.append((f["ci"].numpy(), f["cw"].double().numpy()))
            modes.append(a.numpy())
            bubbles.append(b.numpy())
            gates.append(g.numpy())
    ids, weights = (np.concatenate(v) for v in zip(*features))
    m = sparse.csr_matrix((weights.ravel(), ids.ravel(), np.arange(0, len(xyz)*64+1, 64)),
                          shape=(len(xyz), model.coarse.size))
    return m, np.concatenate(modes), np.concatenate(bubbles), np.concatenate(gates)


def time_features(model, t, lo, hi, left_knots=True):
    t = torch.as_tensor(t, dtype=torch.float64)
    lower, upper = (t-.00001).clamp_min(lo), (t+.00001).clamp_max(hi)
    # At an interior forcing knot the supplied pressure convention is the
    # acceleration of the just-completed inlet ramp. Use the corresponding
    # left derivative of the network, including any prescribed-wave neuron.
    exact = ((t*100-(t*100).round()).abs()<1e-8) & (t>lo+1e-10)
    if left_knots:
        upper = torch.where(exact,t,upper)
    with torch.no_grad():
        wu, wp = model.temporal(t)
        w = model.bubble_weights(t)
        dwu = (model.temporal(upper)[0]-model.temporal(lower)[0])/(upper-lower)[:, None]
        dw = (model.bubble_weights(upper)-model.bubble_weights(lower))/(upper-lower)[:, None]
    return [a.numpy() for a in (wu, wp, w, dwu, dw)]


def field(anchor, bubble, gate, time):
    wu, wp, modes, du, db = time
    u = (np.einsum("nkc,tk->ntc", anchor[..., :3], wu)
         + np.einsum("nmc,tm->ntc", bubble[..., :3], modes))*gate[:, None, None]
    p = anchor[..., 3] @ wp.T + bubble[..., 3] @ modes.T
    ut = (np.einsum("nkc,tk->ntc", anchor[..., :3], du)
          + np.einsum("nmc,tm->ntc", bubble[..., :3], db))*gate[:, None, None]
    return u, p, ut


def operators(matrix, gate, h):
    n = len(h)
    unit = np.arange(n)*7
    def banks(a):
        center = a[unit]
        plus = [a[unit+j] for j in (1, 2, 3)]
        minus = [a[unit+j] for j in (4, 5, 6)]
        jac = [sparse.diags(.5/h) @ (p-m) for p, m in zip(plus, minus)]
        lap = sparse.diags(1/h**2) @ (sum(plus)+sum(minus)-6*center)
        return center, jac, lap
    return banks(sparse.diags(gate.astype(np.float64)) @ matrix), banks(matrix)


def local_moments(xyz, neighbors):
    """Kernel moment quadrature for first and second distributional derivatives.

    A Gaussian test neighborhood is corrected to reproduce constant, linear
    and quadratic polynomials despite irregular and truncated supports. This
    gives filtered conservative momentum and continuity tests without
    differentiating pressure noise at individual fine-grid stencil sites.
    """
    n = len(xyz)
    tree = cKDTree(xyz)
    mats = [[] for _ in range(4)]
    indices = []
    for start in range(0, n, 512):
        q = xyz[start:start+512].astype(float)
        dist, ix = tree.query(q, k=neighbors)
        radius = np.maximum(dist[:, -1], 1e-7)
        d = (xyz[ix]-q[:, None]) / radius[:, None, None]
        x, y, z = d.transpose(2, 0, 1)
        design = np.stack((x*0+1, x, y, z, x*x, y*y, z*z, x*y, x*z, y*z), 2)
        weighted = design.transpose(0, 2, 1)*np.exp(-4*(dist/radius[:, None])**2)[:, None]
        normal = weighted @ design
        diag = np.arange(10)
        normal[:, diag, diag] += [0, .002, .002, .002, .012, .012, .012, .012, .012, .012]
        weights = np.linalg.solve(normal, weighted)
        grad = weights[:, 1:4]/radius[:, None, None]
        lap = 2*weights[:, 4:7].sum(1)/radius[:, None]**2
        for out, value in zip(mats, [*grad.transpose(1, 0, 2), lap]):
            # Enforce zero response to a constant, including near open caps.
            value[:, 0] -= value.sum(1)
            out.append(value)
        indices.append(ix.astype(np.int32))
    ind = np.concatenate(indices).ravel()
    ptr = np.arange(0, n*neighbors+1, neighbors, dtype=np.int32)
    return [sparse.csr_matrix((np.concatenate(v).ravel(), ind, ptr), shape=(n, n)) for v in mats]


class Objective:
    """Jacobian action and transpose for the true nonlinear convective term."""
    def __init__(self, obs, grad, lap, pgrad, ut, inlet, outlet, ub, pb, time, weights, scales,
                 integral=None, robust=0):
        self.a, self.j, self.lap, self.jp = obs[0], obs[1], obs[2], obs[3]
        self.i, self.o = inlet, outlet
        self.w, self.dw = time
        self.ns, self.nt = grad.shape[:2]
        self.nm, self.nw = self.w.shape[1], self.a.shape[1]
        self.vel, self.grad = ut[0], grad
        self.sm, self.sd = weights
        self.ibc, self.obc = scales
        self.integral = integral
        if integral is None:
            conv = np.einsum("nti,ntij->ntj", self.vel, grad)
        else:
            conv = sum(self.on_space(m, self.vel[..., a, None]*self.vel)
                       for a, m in enumerate(integral))
        momentum = ut[1]+conv+pgrad-NU*lap
        div = np.trace(grad, axis1=2, axis2=3)
        if robust:
            self.sm = self.sm / (1+(self.sm*momentum/robust)**2)**.25
            self.sd = self.sd / (1+(self.sd*div[..., None]/robust)**2)**.25
        self.res = self.pack(momentum*self.sm, div*self.sd[..., 0],
                             ub*self.ibc, pb*self.obc)
        self.stop = np.cumsum([self.ns*self.nt*3, self.ns*self.nt, inlet.shape[0]*self.nt*3])

    @staticmethod
    def pack(*blocks):
        return np.concatenate([b.ravel() for b in blocks])

    def mat(self, a, c):
        return (a @ c.reshape(self.nw, -1)).reshape(a.shape[0], self.nm, -1)

    def at(self, a, v):
        return (a.T @ v.reshape(a.shape[0], -1)).reshape(self.nw, self.nm, -1)

    def project(self, values, w):
        return np.einsum("nmc,tm->ntc", values, w)

    def lift(self, values, w):
        return np.einsum("ntc,tm->nmc", values, w)

    @staticmethod
    def on_space(matrix, values):
        return (matrix @ values.reshape(len(values), -1)).reshape(matrix.shape[0],*values.shape[1:])

    def apply(self, vector):
        c = vector.reshape(self.nw, self.nm, 4)
        vel = self.mat(self.a, c[..., :3])
        dud = self.project(vel, self.w)
        mom = self.project(vel, self.dw) - NU*self.project(self.mat(self.lap, c[..., :3]), self.w)
        if self.integral is None:
            mom += np.einsum("nti,ntij->ntj", dud, self.grad)
        div = np.zeros((self.ns, self.nt))
        for j in range(3):
            derivative = self.project(self.mat(self.j[j], c[..., :3]), self.w)
            div += derivative[..., j]
            if self.integral is None:
                mom += self.vel[..., j, None]*derivative
            else:
                mom += self.on_space(self.integral[j], self.vel[..., j, None]*dud + dud[..., j, None]*self.vel)
            mom[..., j] += self.project(self.mat(self.jp[j], c[..., 3:]), self.w)[..., 0]
        return self.pack(mom*self.sm, div*self.sd[..., 0],
                         self.project(self.mat(self.i, c[..., :3]), self.w)*self.ibc,
                         self.project(self.mat(self.o, c[..., 3:]), self.w)*self.obc)

    def adjoint(self, v):
        r, d, ib, ob = np.split(v, self.stop)
        r = r.reshape(self.ns, self.nt, 3)*self.sm
        d = d.reshape(self.ns, self.nt)*self.sd[..., 0]
        cu = self.at(self.a, self.lift(r, self.dw)) - NU*self.at(self.lap, self.lift(r, self.w))
        if self.integral is None:
            cu += self.at(self.a, self.lift(np.einsum("ntij,ntj->nti", self.grad, r), self.w))
        cp = np.zeros((self.nw, self.nm, 1))
        for j in range(3):
            if self.integral is None:
                vec = r*self.vel[..., j, None]
            else:
                tested = self.on_space(self.integral[j].T, r)
                terms = self.vel[..., j, None]*tested
                terms[..., j] += (tested*self.vel).sum(2)
                cu += self.at(self.a, self.lift(terms, self.w))
                vec = np.zeros_like(r)
            vec[..., j] += d
            cu += self.at(self.j[j], self.lift(vec, self.w))
            cp += self.at(self.jp[j], self.lift(r[..., j:j+1], self.w))
        cu += self.at(self.i, self.lift(ib.reshape(-1, self.nt, 3)*self.ibc, self.w))
        cp += self.at(self.o, self.lift(ob.reshape(-1, self.nt, 1)*self.obc, self.w))
        return np.concatenate((cu, cp), 2).ravel()


def train(args):
    start = perf_counter()
    torch.set_num_threads(2)
    model = load_model(args.checkpoint, "cpu")
    if args.pressure:
        config = model.config
        model.temporal = TemporalBasis(config["frames"], model.table, config["velocity"], args.pressure)
        config["pressure"] = args.pressure
    if args.spacing:
        if torch.count_nonzero(model.bubbles):
            raise ValueError("A new departure lattice requires untrained departure weights")
        old = model.coarse
        lower = old.origin.numpy()+3*old.spacing
        upper = old.origin.numpy()+(np.asarray(old.shape)-4)*old.spacing
        origin = lower-3*args.spacing
        shape = (np.ceil((upper-origin)/args.spacing).astype(int)+4).tolist()
        model.coarse = CubicGrid(origin, shape, args.spacing)
        model.config.update(coarse_origin=origin.tolist(), coarse_shape=shape, coarse_spacing=args.spacing)
        model.bubbles = torch.nn.Parameter(torch.zeros(model.coarse.size, *model.bubbles.shape[1:]))
    model.extend_bubbles(args.harmonics)
    geom, mask = (SOURCE/"data"/p for p in ("geometry.npz", "stencil_mask.npz"))
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = dict(arguments={k:str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               checkpoint_sha256=sha(args.checkpoint), geometry_sha256=sha(geom),
               stencil_sha256=sha(mask), source_sha256=sha(Path(__file__)),
               hypothesis="Optimize all local temporal-mode weights using the full NS and continuity Jacobian",
               physical_units="u in m/s, kinematic p in m2/s2, xyz in m, t in s", nu=NU)
    write_json(args.output/"config.json", cfg)
    rng = np.random.default_rng(args.seed)
    with np.load(geom) as g, np.load(mask) as valid:
        ids, pts, hs = {}, [], []
        for label, count in (("bulk", args.bulk), ("layer", args.layer)):
            ids[label] = rng.choice(np.flatnonzero(valid[label+"_valid"]), count, replace=False)
            pts.append(g[label+"_xyz"][ids[label]])
            hs.append(valid[label+"_h_m"][ids[label]])
        for label in ("inlet", "outlet"):
            ids[label] = rng.choice(len(g[label+"_xyz"]), args.boundary, replace=False)
        inlet_xyz, outlet_xyz = [g[name+"_xyz"][ids[name]] for name in ("inlet", "outlet")]
        inlet_shape = g["inlet_shape"][ids["inlet"]]
    x, h = np.concatenate(pts), np.concatenate(hs).astype("f8")
    delta = h[:, None, None]*np.eye(3)[None]
    xyz = np.concatenate((x[:, None], x[:, None]+delta, x[:, None]-delta), 1)
    matrix, anchor, initial, gate = spatial(model, xyz.reshape(-1, 3))
    im, ia, ib, ig = spatial(model, inlet_xyz)
    om, oa, ob, og = spatial(model, outlet_xyz)
    (a, j, l), (ap, jp, _) = operators(matrix, gate, h)
    integral = None
    if args.weak_neighbors:
        *integral, diffusion = local_moments(x, args.weak_neighbors)
        j = [d @ a for d in integral]
        jp = [d @ ap for d in integral]
        l = diffusion @ a
    im = sparse.diags(ig) @ im
    active = np.unique(np.concatenate([matrix.indices, im.indices, om.indices]))
    a, l, im, om = [m[:, active].tocsr() for m in (a, l, im, om)]
    j, jp = [[b[:, active].tocsr() for b in seq] for seq in (j, jp)]
    anchors = np.asarray(model.config["frames"])/100
    history = []
    for segment, (lo, hi) in enumerate(zip(anchors, anchors[1:])):
        # Include both endpoints and every hundredth; fill between them with
        # reproducible uniform times, independent of all spatial sites.
        t = np.unique(np.r_[np.arange(round(lo*100), round(hi*100)+1)/100,
                            rng.uniform(lo, hi, args.times)])
        ids["time_"+str(segment)] = t
        tf = time_features(model, t, lo, hi,args.knot_derivative=="left")
        selected = slice(segment*args.harmonics, (segment+1)*args.harmonics)
        w, dw = tf[2][:, selected], tf[4][:, selected]
        u, p, ut = field(anchor, initial, gate, tf)
        n, nt = len(h), len(t)
        u = u.reshape(n, 7, nt, 3)
        p = p.reshape(n, 7, nt)
        uc, ut = u[:, 0], ut.reshape(n, 7, nt, 3)[:, 0]
        jac = ((u[:, 1:4]-u[:, 4:])/(2*h[:, None, None, None])).transpose(0, 2, 1, 3)
        lap = ((u[:, 1:4]-u[:, :1])+(u[:, 4:]-u[:, :1])).sum(1)/h[:, None, None]**2
        gp = ((p[:, 1:4]-p[:, 4:])/(2*h[:, None, None])).transpose(0, 2, 1)
        if integral is not None:
            jac = np.stack([Objective.on_space(d, uc) for d in integral], 2)
            lap = Objective.on_space(diffusion, uc)
            gp = np.stack([d @ p[:, 0] for d in integral], 2)
        bu = field(ia, ib, ig, tf)[0]
        q = model.temporal.signal(torch.as_tensor(t))[0].detach().numpy()
        bu[..., 2] -= inlet_shape[:, None]*q
        bp = field(oa, ob, og, tf)[1][..., None]
        sm = np.r_[np.full(args.bulk, 1/12), np.full(args.layer, args.wall_weight/55)][:, None, None]
        sd = np.r_[np.full(args.bulk, 1/36), np.full(args.layer, args.wall_weight/100)][:, None, None]
        # Kinematic pressure and velocity have different coefficient scales.
        # Right preconditioning normalizes the sampled support of each neuron.
        density = np.asarray(a.power(2).sum(0)).ravel()
        scale = (.1/np.sqrt(np.maximum(.12, density)))[:, None, None]*np.ones((1, args.harmonics, 4))
        scale[..., 3] *= args.pressure_scale
        for outer in range(args.outer):
            objective = Objective((a, j, l, jp), jac, lap, gp, (uc, ut), im, om, bu, bp,
                                  (w, dw), (sm, sd), (1/.1, 1/.16), integral, args.robust)
            right = scale.ravel()
            operator = LinearOperator((len(objective.res), len(right)),
                                      matvec=lambda z: objective.apply(right*z),
                                      rmatvec=lambda r: right*objective.adjoint(r), dtype="float64")
            if outer == 0 and segment == 0:
                vx, vy = rng.normal(size=len(right)), rng.normal(size=len(objective.res))
                d1, d2 = np.dot(operator @ vx, vy), np.dot(vx, operator.rmatvec(vy))
                if not np.isclose(d1, d2, atol=1e-7, rtol=2e-9):
                    raise RuntimeError(f"Jacobian adjoint mismatch {d1}, {d2}")
            res = lsmr(operator, -objective.res, damp=args.ridge, maxiter=args.iterations,
                       atol=2e-5, btol=2e-5)
            step = (res[0]*right).reshape(len(active), args.harmonics, 4)*args.step
            with torch.no_grad():
                model.bubbles[torch.as_tensor(active.astype(np.int64)), selected] += tensor(step)
            # Evaluate nonlinear residual at the updated weights exactly. Cubic
            # features are fixed and the nonlinear term is rebuilt next round.
            def mv(mat, c):
                return (mat @ c.reshape(len(active), -1)).reshape(mat.shape[0], args.harmonics, -1)
            def add(mat, c, clock=w):
                return np.einsum("nmc,tm->ntc", mv(mat, c), clock)
            uc = uc + add(a, step[..., :3])
            ut = ut + add(a, step[..., :3], dw)
            jac = jac + np.stack([add(b, step[..., :3]) for b in j], 2)
            lap = lap + add(l, step[..., :3])
            gp = gp + np.concatenate([add(b, step[..., 3:]) for b in jp], 2)
            bu = bu + add(im, step[..., :3])
            bp = bp + add(om, step[..., 3:])
            row = dict(segment=segment, epoch=outer+1, iterations=int(res[2]),
                       before=float(np.linalg.norm(objective.res)), linearized_after=float(res[3]),
                       updated_weight_norm=float(np.linalg.norm(step)), elapsed_s=perf_counter()-start)
            history.append(row)
            print(row, flush=True)
    np.savez_compressed(args.output/"collocation.npz", **ids)
    model.save(args.output/"model.pt")
    write_json(args.output/"history.json", history)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=201130)
    parser.add_argument("--harmonics", type=int, default=2)
    parser.add_argument("--bulk", type=int, default=4600)
    parser.add_argument("--layer", type=int, default=1500)
    parser.add_argument("--boundary", type=int, default=384)
    parser.add_argument("--times", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=38)
    parser.add_argument("--outer", type=int, default=2)
    parser.add_argument("--ridge", type=float, default=.32)
    parser.add_argument("--step", type=float, default=.9)
    parser.add_argument("--wall-weight", type=float, default=1.0)
    parser.add_argument("--pressure-scale", type=float, default=.25)
    parser.add_argument("--weak-neighbors", type=int, default=0)
    parser.add_argument("--robust", type=float, default=0)
    parser.add_argument("--pressure", choices=["lagged", "lagged_diameter", "q2", "linear"])
    parser.add_argument("--spacing", type=float, help="Replace an untrained departure lattice with this spacing in metres")
    parser.add_argument("--knot-derivative",choices=["left","centered"],default="left")
    with threadpool_limits(limits=2):
        train(parser.parse_args())
