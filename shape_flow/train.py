"""Shape-derived continuous-time PINN. Only measured velocity and prescribed geometry enter training."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .common import ANCHORS, GEOMETRY_FILES, INERTANCE, record, sha
from .field import Field, T0, T1, Domain, xt_at


def squared_mean(r):
    """Unbiased square of a sample mean over IID quadrature points (axis 1)."""
    avg = r.mean(1)
    bias = (r-avg[:, None]).square().mean(1)/(r.shape[1]-1)
    return avg.square()-bias


class Objective:
    def __init__(self, field, geometry, observed, cfg, ramp, offset):
        self.f, self.g, self.v, self.c, self.ramp = field, geometry, observed, cfg, ramp
        self.times = observed.new_tensor(np.asarray(ANCHORS)/100)
        self.offset = offset
        self.scale = observed.square().sum(2).mean(1).sqrt()+cfg["scale_floor"]
        self.nu = float(geometry.bc["nu"])
        self.inlet_offset = observed.new_tensor([0, 0, .00015])
        self.branch_sides = torch.arange(2, device=observed.device)

    def time(self, n):
        return torch.rand(n, device=self.v.device)*(T1-T0)+T0

    def __call__(self):
        f, g, v, c = self.f, self.g, self.v, self.c
        device = v.device
        phase = torch.randint(3, (c["voxels"],), device=device)
        vox = torch.randint(v.shape[1], phase.shape, device=device)
        ts = self.times[phase]
        x_obs = g.paired_quadrature(ts, vox, c["voxel_samples"]//2)
        n, b = c["pde"], c["boundary"]
        tw, ti, to = self.time(b), self.time(b), self.time(b)
        wall, _ = g.boundary("wall", tw)
        inlet, _ = g.boundary("inlet", ti)
        out, normal = g.boundary("outlet", to)
        # The wall normal points into the lumen. A short one-sided difference
        # enforces zero normal pressure gradient at the wall and inlet.
        _, inward, _ = g.distance(wall, tw, derivatives=True)
        inward = torch.nn.functional.normalize(inward, dim=1)
        near_wall = wall+.00015*inward
        near_inlet = inlet-self.inlet_offset
        nc, nq = c["sections"], c["section_samples"]
        tc = self.time(nc)
        section = torch.randint(len(g.sections[1])-1, (nc,), device=device)
        xs, area = g.cross_sections(tc, section, nq)
        tb = self.time(nc)
        ix = torch.randint((len(g.branches[1])-1)//2, (nc, 2), device=device)
        ids = (2*ix[..., None]+self.branch_sides).flatten()
        branch_times = tb[:, None].expand(-1, 4).flatten()
        xb, branch_area = g.cross_sections(branch_times, ids, nq, branch=True)
        # Only boundary points and physics sites require the pressure network.
        pts = (xt_at(wall, tw), xt_at(inlet, ti), xt_at(out, to),
               xt_at(out-.0004*normal, to), xt_at(near_wall, tw), xt_at(near_inlet, ti))
        w, inc, cap, inner, wn, ni = f(torch.cat(pts), g).split([len(x) for x in pts])
        vel = (xt_at(x_obs, ts[:, None]).flatten(0, 1), xt_at(xs, tc[:, None]).flatten(0, 1),
               xt_at(xb, branch_times[:, None]).flatten(0, 1))
        obs, sec, distal = f(torch.cat(vel), g, velocity_only=True).split([len(x) for x in vel])
        # Independent stratified means. Their inner product is unbiased for squared error.
        est = obs.view(len(vox),2,-1,3).mean(2)
        err = (est+self.offset-v[phase, vox, None])/self.scale[phase, None, None]
        data = (err[:,0]*err[:,1]).sum(1).mean()
        wall_loss = (w[:, :3]-g.wall_velocity(wall, tw)).square().sum(1).mean()
        inlet_loss = ((inc[:, :3]-g.inlet_velocity(inlet, ti))/(.10-g.inflow(ti))[:, None]).square().sum(1).mean()
        p_out = cap[:, 3].square().mean()
        u_out = ((cap[:, :3]-inner[:, :3])/.4).square().mean()
        u_out = u_out + (cap[:, :3]*normal).sum(1).clamp_max(0).square().mean()
        neumann = (((w[:, 3]-wn[:, 3])/.015).square().mean() +
                    ((inc[:, 3]-ni[:, 3])/.015).square().mean())/2
        flux = squared_mean(sec[:, 2].view(nc, nq)*area[:, None]/g.section_target(tc,section)[:, None]-1).mean()
        ratio = distal[:, 2].view(-1, nq)*branch_area[:, None]/g.inflow(branch_times)[:, None]
        pair = ratio.view(nc, 2, 2, nq)
        branch_loss = squared_mean((pair[:, 0]-pair[:, 1]).transpose(1, 2)).mean()
        t = self.time(n)
        m = n//4
        p = torch.cat((g.interior(t[:m], near_wall=True), g.interior(t[m:])))
        stabilization = None
        if c["advdiff"]:
            deep = (g.distance(p, t)/.0015).clamp(0, 1).square()
            jet = torch.exp(-((-p[:, 2]-.07)/.021)**4)
            stabilization = c["advdiff"]*deep*(1-.4*jet)
        y, jac, lap = f(xt_at(p, t), g, derivatives=True)
        vel = y[:,:3]
        J = jac[:,:3,:3]
        visc = self.nu if stabilization is None else self.nu + stabilization[:,None]*vel.norm(dim=1,keepdim=True)
        mom = jac[:,:3,3]+(J*vel[:,None]).sum(2)+jac[:,3,:3]-visc*lap[:,:3]
        div = J.diagonal(dim1=1,dim2=2).sum(1)
        local = 1+c["focus"]*((p[:, 2] < -.046) & (p[:, 2] > -.098))
        mom2 = (mom/15.*local[:, None]).square()
        if c["robust_momentum"]:
            mom2 = 2*mom2/((1+mom2).sqrt()+1)
        mom_loss = mom2.mean()
        div_loss = (div/35.).square().mean()
        terms = dict(data=data, momentum=mom_loss, divergence=div_loss, wall=wall_loss,
                     inlet=inlet_loss, outlet_pressure=p_out, outlet_velocity=u_out,
                     neumann=neumann, flux=flux, branch=branch_loss)
        # Local change of the profile relative to signed inflow. No same-point
        # query at other phases. Suppress close to the wall and in the jet.
        growth = g.inflow_slope(t)/g.inflow(t).clamp_max(-.10)
        rate = jac[:,:3,3] - growth[:,None]*vel
        mask = (1-torch.exp(-((-p[:,2]-.070)/.021)**4))*(g.distance(p,t)/.0015).clamp(0,1).square()
        terms["profile"] = (rate.square().sum(1)*mask).mean()
        if c.get("bend_time", 0.):
            # This extra Eulerian prior uses only the interior common to three
            # random instants. It can be disabled without changing inference.
            width = .015 + .014*torch.rand(n//3, device=device)
            mid = T0+width+(T1-T0-2*width)*torch.rand_like(width)
            p0 = g.interior(mid)
            tt = torch.cat((mid-width,mid,mid+width))
            xx = p0.repeat((3,1))
            depth = g.distance(xx,tt).view(3,-1).amin(0)
            pred = f(xt_at(xx,tt),g,velocity_only=True)
            u0,u1,u2 = (pred/g.inflow(tt)[:,None]).chunk(3)
            mask = (1-.90*torch.exp(-((-p0[:,2]-.070)/.021)**4))*(depth/.001).clamp(0,1).square()
            bend = (u1-.5*(u0+u2))*g.inflow(mid)[:,None]
            terms["bend_time"] = (bend.square().sum(1)*mask).mean()
        terms["bias_prior"] = self.offset.square().sum()
        loss = sum(c[k]*term for k, term in terms.items() if k not in ("momentum", "divergence"))
        loss = loss + self.ramp*(c["momentum"]*mom_loss+c["divergence"]*div_loss)
        return dict(loss=loss, **terms)


def fit(sensor, folder, cfg, g, graph_enabled):
    target = folder/"model.pt"
    if target.exists():
        raise FileExistsError(target)
    with np.load(sensor, allow_pickle=False) as f:
        values = np.ascontiguousarray(f["velocity"], dtype=np.float32)
        np.testing.assert_array_equal(f["times"], np.asarray(ANCHORS)/100)
        if values.shape != (3, 1508, 3) or not np.isfinite(values).all():
            raise ValueError("Invalid observations")
        meta = dict(seed=int(f["noise_seed"]), noise_percent=int(f["noise_percent"]),
                    sensor_sha256=hashlib.sha256(values.tobytes()).hexdigest())
    paths = [sensor, *GEOMETRY_FILES, *sorted(Path(__file__).parent.glob("*.py"))]
    if cfg["architecture"]["use_source"]:
        paths.append(INERTANCE)
    lineage = {p.name: sha(p) for p in paths}
    record(folder / "config.json", dict(**meta, config=cfg, files=lineage))
    torch.manual_seed(cfg["seed"])
    v = g.tensor(values)
    field = Field(**cfg["architecture"]).to(v.device)
    rate = v.new_tensor(cfg["lr"])
    pressure_rate = v.new_tensor(cfg["lr"]*cfg["pressure_lr"])
    ramp = v.new_tensor(.02)
    offset = torch.nn.Parameter(v.new_zeros(3), requires_grad=cfg["fit_bias"])
    objective = Objective(field, g, v, cfg, ramp, offset)
    groups = [{"params": list(field.parameters()), "lr": rate}]
    if field.pressure_output is not None:
        pressure = list(field.pressure_output.parameters()) + list(field.smooth.parameters())
        ids = {id(p) for p in pressure}
        groups[0]["params"] = [p for p in groups[0]["params"] if id(p) not in ids]
        groups.append({"params": pressure, "lr": pressure_rate})
    if cfg["fit_bias"]:
        groups.append({"params":[offset], "lr":rate})
    optimizer = torch.optim.Adam(groups, lr=rate, fused=(v.device.type == "cuda"), capturable=graph_enabled)

    def update():
        optimizer.zero_grad(set_to_none=True)
        terms = objective()
        terms["loss"].backward()
        optimizer.step()
        return {k: val.detach() for k, val in terms.items()}

    history = []
    graph = torch.cuda.CUDAGraph() if graph_enabled else None
    start = time.perf_counter()
    for i in range(cfg["steps"]):
        progress = i/max(1, cfg["steps"]-1)
        schedule = cfg["lr"]*(.06+.94*(1+math.cos(math.pi*progress))/2)
        rate.fill_(schedule)
        pressure_rate.fill_(schedule*cfg["pressure_lr"])
        ramp.fill_(.025+.975*min(1, progress*4))
        if graph is None or i < 5:
            terms = update()
        else:
            if i == 5:
                with torch.cuda.graph(graph):
                    terms = update()
            graph.replay()
        if i % 500 == 0 or i+1 == cfg["steps"]:
            vals = torch.stack(list(terms.values())).tolist()
            if not np.isfinite(vals).all():
                raise RuntimeError(f"Nonfinite loss at step {i+1}")
            row = dict(step=i+1, seconds=time.perf_counter()-start, **dict(zip(terms, vals)))
            print(folder.name, json.dumps(row), flush=True)
            history.append(row)
    payload = dict(**meta, format="shape-flow-v1", architecture=cfg["architecture"], config=cfg,
                   files=lineage, measurement_bias=offset.detach().cpu(),
                   field={k: val.cpu() for k, val in field.state_dict().items()}, geometry=g.export())
    with target.with_suffix(".tmp").open("xb") as stream:
        torch.save(payload, stream)
    target.with_suffix(".tmp").rename(target)
    record(folder / "training.json", dict(history=history, seconds=time.perf_counter()-start,
           parameters=sum(p.numel() for p in field.parameters()), sha256=sha(target),
           measurement_bias=offset.detach().cpu().tolist(), bias_parameters=3 if cfg["fit_bias"] else 0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--sensor", type=Path, nargs="+", required=True)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("recipe.json"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-graph", action="store_true")
    p.add_argument("--steps", type=int, help="Override iteration count for a smoke test")
    a = p.parse_args()
    cfg = json.loads(a.config.read_text(encoding="utf-8-sig"))
    if a.steps is not None:
        cfg["steps"] = a.steps
    if cfg["voxel_samples"] < 2 or cfg["voxel_samples"]%2 or cfg["section_samples"] < 2 or cfg["steps"] < 1:
        p.error("Expected positive steps, at least two samples and even voxel_samples")
    torch.set_num_threads(2)
    device = torch.device(a.device)
    graph_enabled = (device.type == "cuda" and not a.no_graph)
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
    g = Domain(device, cfg["architecture"]["use_source"])
    stream_context = torch.cuda.stream(torch.cuda.Stream()) if graph_enabled else nullcontext()
    with stream_context:
        if graph_enabled:
            torch.cuda.current_stream().wait_stream(torch.cuda.default_stream())
        for sensor in a.sensor:
            with np.load(sensor, allow_pickle=False) as f:
                folder = a.out / f"s{int(f['noise_seed'])}" if len(a.sensor)>1 else a.out
            fit(sensor, folder, cfg, g, graph_enabled)


if __name__ == "__main__":
    main()
