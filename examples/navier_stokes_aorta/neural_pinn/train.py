"""Fit all neural branches to permitted anchor data and full-field PDE residuals."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from shutil import copyfile

import numpy as np
import torch
from torch.nn import functional as F

from ..neural10_data import REPO, sha, write_json
from .data import load_training
from .decoder import NodeDecoder
from .field import FullField


ARCHIVE = REPO / "artifacts/neural10_20261120"
JET = REPO / "artifacts/neural_mlp_20261123/jet_cold/model.pt"
JET_SHA = "66c234507fa6f3b00fb7ab0730ad096d53aa288a7152adbb85de080346b8fedb"
NU = 3.365e-6
HIDDEN_TIMES = np.array([411, 412, 413, 414, 416, 417, 418, 419], dtype="f8") / 100
OFFGRID_MARGIN = 1e-6
MIDPOINT_TIMES = np.array([4100,4105,4115,4125,4135,4145,4150,4155,4165,4175,4185,4195,4200], dtype="f8")/1000


def sample_midpoints(times):
    # Reuse the uniform variates from the matched run to preserve the RNG
    # sequence of subsequent spatial/measurement draws.
    index = np.floor((times - 4.10) / .10 * len(MIDPOINT_TIMES)).astype(int)
    return MIDPOINT_TIMES[np.clip(index,0,len(MIDPOINT_TIMES)-1)]


def avoid_hidden_times(times, check_derivative=False):
    """Move a rare near-coincidence away without consuming another RNG draw."""
    def near_hidden(t):
        return np.min(np.abs(t[:, None] - HIDDEN_TIMES), axis=1) <= OFFGRID_MARGIN

    close = near_hidden(times)
    if check_derivative:
        offset = np.where(times - 1e-5 < 4.10, 1e-5, -1e-5)
        close |= near_hidden(times + offset)
    times[close] += 4 * OFFGRID_MARGIN
    return times


def derivative_time_step(t):
    return torch.where(t - 1e-5 < 4.10, 1e-5, -1e-5)


def replace_file(record, path):
    tmp = path.with_suffix(".tmp")
    torch.save(record, tmp)
    tmp.replace(path)


def prepare_sites(net, a, rng, geom, frames):
    # These archives contain geometry-only native-cell-validated stencils.
    global_sites = ARCHIVE / ("slopes_verified" if a.mode == "three" else "matched_two_slopes") / "collocation.npz"
    local_sites = ARCHIVE / ("jet_verified" if a.mode == "three" else "matched_two_jet") / "collocation.npz"
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=a.device)
    xyz, hs = [], []
    for path in (global_sites, local_sites):
        with np.load(path, allow_pickle=False) as arc:
            x, h = arc["xyz"], arc["h"].reshape(-1)
        with torch.no_grad():
            d = torch.cat([net.depth(tensor(xx)).cpu() for xx in np.array_split(x, max(1, len(x)//4096))]).numpy()
        for mask in ((d <= .0005), (d > .0005)):
            pool = np.flatnonzero(mask & (h >= 4e-6))
            ids = rng.choice(pool, min(a.sites//4, len(pool)), replace=False)
            xyz.append(x[ids])
            hs.append(h[ids])
    x, h = np.vstack(xyz), np.concatenate(hs)
    off = h[:, None, None] * np.eye(3, dtype="f4")[None]
    all_xyz = np.concatenate((x[:, None], x[:, None] + off, x[:, None] - off), 1)
    with torch.no_grad():
        feat = {}
        for chunk in np.array_split(all_xyz.reshape(-1, 3), max(1, all_xyz.size//(3*2048))):
            for k, v in net.encode(tensor(chunk)).items():
                feat.setdefault(k, []).append(v)
        feat = {k:torch.cat(v).reshape(len(x), 7, *v[0].shape[1:]) for k,v in feat.items()}
    depth = feat["depth"][:, 0].cpu().numpy()
    audit = dict(global_geometry_sha256=sha(global_sites), jet_geometry_sha256=sha(local_sites),
                 n_sites=len(x), wall_bins_um=[0,10,25,50,100,200,500,"inf"],
                 counts=np.histogram(depth*1e6, [0,10,25,50,100,200,500,np.inf])[0].tolist(),
                 time_sampling="each batch contains 4.10, 4.20, 4.15, all hidden times and independent uniform times",
                 h_min_m=float(h.min()), h_max_m=float(h.max()))
    return feat, tensor(h), x, h, audit


def physics(net, feat, h, ids, t):
    n = len(ids)
    f = {k:v[ids].flatten(0, 1) for k,v in feat.items()}
    field = net.decode(f, t.repeat_interleave(7)).reshape(n, 7, 4)
    c, plus, minus = field[:, 0], field[:, 1:4], field[:, 4:7]
    deltax = h[ids, None, None].double()
    grad = (plus.double() - minus.double()) / (2 * deltax)
    lap = ((plus.double() - c[:, None]) + (minus.double() - c[:, None])).sum(1)[:, :3] / deltax[:, 0].square()
    cf = {k:v[ids, 0] for k,v in feat.items()}
    # Stay inside the closed time window; use the CFD forcing table's left convention.
    dt = derivative_time_step(t)
    ut = (net.decode(cf, t + dt)[:, :3].double() - c[:, :3]) / dt[:, None]
    mom = ut + (c[:, :3, None] * grad[:, :, :3]).sum(1) + grad[:, :, 3] - NU*lap
    div = grad[:, :, :3].diagonal(dim1=1,dim2=2).sum(1)
    # Pseudo-Huber in m/s^2 and 1/s caps the influence of individual wall stencils.
    loss = lambda x: (2*(torch.sqrt(1+x.square()) - 1)).mean()
    return loss(mom/10), loss(div/15)


def main(a, *, observation_loader=None, outlet_geometry=None):
    tic = perf_counter()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    midpoint_times = getattr(a, "midpoint_times", False)
    record_times = a.offgrid_times or midpoint_times
    optspec = {k:(str(v.resolve()) if isinstance(v, Path) else v) for k,v in vars(a).items()
               if k not in {"out","resume","stop_after"}}
    files = [Path(__file__), Path(__file__).with_name("field.py"), Path(__file__).with_name("decoder.py")]
    if a.outlet_gate_width:
        files.append(Path(__file__).with_name("cap_gate.py"))
    source_sha = sha(a.source)
    if a.mode == "three" and source_sha != (a.source_sha or JET_SHA):
        raise ValueError("Three-frame initializer does not match the registered SHA-256")
    if a.mode == "two" and (not a.source_sha or source_sha != a.source_sha):
        raise ValueError("Register a two-frame-only source via --source-sha")
    cfgfile = dict(options=optspec, seed=a.seed, source_sha256=source_sha,
                   training_code={p.name:sha(p) for p in files}, nu=NU,
                   hypothesis="A compact shared nonlinear decoder can represent the complete anchor and slope bases while full-field residuals refine its weights.",
                   normalization="Permitted warm weights for latent PCA and supervised native frames for data scales")
    if observation_loader is not None:
        cfgfile["normalization"] = "Noisy native measurements for data scales, noisy-only ancestor weights for latent PCA"
    if a.warm_cpu_rng:
        cfgfile["warm_cpu_rng_sha256"] = sha(Path(a.warm_cpu_rng))
    out = a.out
    out.mkdir(exist_ok=a.resume, parents=True)
    if a.resume and json.loads((out/"config.json").read_text()) != cfgfile:
        raise ValueError("Resume configuration/source mismatch")
    if not a.resume:
        write_json(out/"config.json", cfgfile)
        (out/"sources").mkdir()
        for path in files:
            copyfile(path,out/"sources"/path.name)
    src = torch.load(a.source, weights_only=True, map_location="cpu")
    expected = [410,415,420] if a.mode == "three" else [410,420]
    if src["config"]["frames"] != expected:
        raise ValueError("Incorrect initializer frame list")
    st = src["state"]
    cfg = dict(src["config"], main_rank=a.main_rank, slope_rank=a.slope_rank, decoder_width=a.width,
               main_nodes=len(st["coefficients"]), slope_nodes=len(st["background_weights"]))
    if outlet_geometry is not None:
        if float(outlet_geometry["width_m"]) != a.outlet_gate_width:
            raise ValueError("Prepared outlet geometry does not match the requested width")
        cfg["outlet_gate"] = outlet_geometry
    elif a.outlet_gate_width:
        from .cap_gate import prepare_outlet_gate
        cfg["outlet_gate"] = prepare_outlet_gate(width_m=a.outlet_gate_width)
    net = FullField(cfg, st)
    origin = {k:v for k,v in st.items() if k not in ("coefficients","background_weights")}
    net.load_state_dict(origin, strict=False)
    net.to(a.device).train()
    state = torch.load(out/"resume.pt", map_location="cpu", weights_only=True) if a.resume else None
    log = [] if state is None else state["history"]
    if state is None:
        if a.warm_cpu_rng:
            cpu_rng = np.load(a.warm_cpu_rng, allow_pickle=False)
            torch.set_rng_state(torch.from_numpy(cpu_rng))
        if record_times:
            np.save(out/"warm_cpu_rng.npy", torch.get_rng_state().numpy(), allow_pickle=False)
        for name, target_name, rank in (("main","coefficients",a.main_rank),("slope","background_weights",a.slope_rank)):
            target = st[target_name].to(a.device)
            head = NodeDecoder.initialize(target, rank, a.width)
            setattr(net,name,head)
            optim = torch.optim.Adam(head.parameters(), lr=.0005)
            for _ in range(a.warm_steps):
                ii = torch.randint(len(target),(min(4096,len(target)),),device=a.device)
                delta = (head(ii)-target[ii]).flatten(1) / head.scale
                loss = delta.square().mean()
                optim.zero_grad(set_to_none=True)
                loss.backward()
                optim.step()
            with torch.no_grad():
                e2 = y2 = 0.
                for ii in torch.arange(len(target), device=a.device).split(4096):
                    e2 += (head(ii)-target[ii]).square().sum()
                    y2 += target[ii].square().sum()
                log.append(dict(stage="latent_fit",head=name,rank=rank,
                                relative=float((e2/y2).sqrt()),warm_steps=a.warm_steps))
                print(log[-1],flush=True)
    else:
        net.load_state_dict(state["weights"])
    del src, st, origin
    net.requires_grad_(True)
    xyz, obs, dep, _, geom, frames = (load_training(a.mode) if observation_loader is None else observation_loader())
    if list(frames) != expected:
        raise ValueError("Training observations disagree with initializer")
    rng = np.random.default_rng(a.seed)
    feat, h, sites, delta, site_audit = prepare_sites(net,a,rng,geom,frames)
    if record_times:
        if midpoint_times:
            site_audit["time_sampling"] = ("PDE centers and BC times sampled from three anchors and ten "
                                           "inter-frame midpoints; one-sided time stencil 1e-5 s.")
            site_audit["support_s"] = MIDPOINT_TIMES.tolist()
        else:
            site_audit["time_sampling"] = ("Each batch includes 4.10, 4.15, 4.20 and uniform random times. "
                "Both PDE queries and boundary queries exclude a 1 us neighbourhood of hidden frames.")
        site_audit["pde_samples_file"] = "pde_samples.npy: step, batch item, (site index, t, t+dt)"
        site_audit["boundary_samples_file"] = "boundary_times.npy: step, inlet/outlet batch item"
        mode = "r+" if a.resume else "w+"
        pde_record = np.lib.format.open_memmap(out/"pde_samples.npy", mode, "f8", (a.steps,a.batch,3))
        bc_record = np.lib.format.open_memmap(out/"boundary_times.npy", mode, "f8", (a.steps,2*(a.data_batch//4)))
    if not a.resume:
        write_json(out/"collocation.json",site_audit)
        np.savez_compressed(out/"collocation.npz",xyz=sites,h=delta)
    tensor = lambda x: torch.as_tensor(x,device=a.device,dtype=torch.float32)
    scales = tensor(np.sqrt(np.mean(obs.astype("f8")**2,axis=0))).clamp_min(1e-5)
    optimizer = torch.optim.Adam(net.parameters(),lr=a.lr)
    if state:
        optimizer.load_state_dict(state["optimizer"])
    first = 0 if state is None else state["step"]
    elapsed = 0 if state is None else state["elapsed"]
    near = np.flatnonzero(dep <= .0005)
    wall_pool = []
    group = np.searchsorted([25e-6,50e-6,100e-6,200e-6,500e-6],dep,side="left")
    if a.wall_balanced:
        regional = scales[None].expand(6,-1,-1).clone()
        for i in range(5):
            pool = np.flatnonzero(group == i)
            if not len(pool):
                raise ValueError(f"No observations in requested wall group {i}")
            wall_pool.append(pool)
            rms = tensor(np.sqrt(np.mean(obs[pool,:,:3].astype("f8")**2,axis=0)))
            regional[i,:,:3] = torch.maximum(rms, .2*scales[:,:3])
        write_json(out/"wall_scaling.json",dict(edges_m=[25e-6,50e-6,100e-6,200e-6,500e-6],
            global_rms=scales.tolist(),per_group_rms=regional.tolist(),gain_limit=5.0,
            supervision="half random native, half uniformly divided among five near-wall strata"))
    grad_audit = {} if state is None else state["audit"]
    sample_bc = lambda key: geom[key][rng.integers(len(geom[key]),size=a.data_batch//4)]
    for step in range(first,a.steps):
        rng = np.random.default_rng(a.seed+10000+step)
        ids = torch.as_tensor(rng.integers(len(h),size=a.batch), device=a.device)
        times = rng.uniform(4.10,4.20,size=a.batch)
        if midpoint_times:
            times = sample_midpoints(times)
            times[[0,5,10]] = [4.10, 4.15, 4.20]
        elif a.offgrid_times:
            times[[0,5,10]] = [4.10, 4.15, 4.20]
            times = avoid_hidden_times(times, check_derivative=True)
        else:
            times[:11] = np.arange(410,421,dtype="f8")/100
        times = torch.as_tensor(times,device=a.device)
        if record_times:
            pde_record[step,:,0] = ids.cpu().numpy()
            pde_record[step,:,1] = times.cpu().numpy()
            pde_record[step,:,2] = (times + derivative_time_step(times)).cpu().numpy()
        m, d = physics(net,feat,h,ids,times)
        draw = rng.integers(len(xyz),size=a.data_batch//2)
        if a.wall_balanced:
            sizes = np.array_split(np.arange(a.data_batch//2),len(wall_pool))
            boundary_draw = np.concatenate([rng.choice(pool,len(ix)) for pool,ix in zip(wall_pool,sizes)])
        else:
            boundary_draw = rng.choice(near,size=a.data_batch//2)
        jj = np.r_[draw,boundary_draw]
        fi = rng.integers(len(frames),size=len(jj))
        ff = net.encode(tensor(xyz[jj]))
        y = net.decode(ff,torch.as_tensor(np.asarray(frames)[fi]/100.,device=a.device))
        data_scale = regional[group[jj],fi] if a.wall_balanced else scales[fi]
        data = F.smooth_l1_loss((y-tensor(obs[jj,fi]))/data_scale,torch.zeros_like(y),beta=.15)
        # Independent inlet profile and zero-pressure outlets from case geometry.
        ib = rng.integers(len(geom["inlet_xyz"]),size=a.data_batch//4)
        xx = np.vstack((geom["inlet_xyz"][ib],sample_bc("outlet_xyz")))
        tbc = rng.uniform(4.10,4.20,len(xx))
        if record_times:
            tbc = sample_midpoints(tbc) if midpoint_times else avoid_hidden_times(tbc)
            bc_record[step] = tbc
        tbc = torch.as_tensor(tbc,device=a.device)
        yp = net.decode(net.encode(tensor(xx)),tbc)
        inlet = torch.zeros_like(yp[:len(ib),:3])
        inlet[:,2] = tensor(np.asarray(geom["inlet_shape"])[ib].reshape(-1))*net.temporal.signal(tbc[:len(ib)])[0].float()
        bc = (yp[:len(ib),:3]-inlet).square().mean()/.15**2 + yp[len(ib):,3].square().mean()/.08**2
        if step == 0:
            tracked = {"main":net.main.net[0].weight, "slope":net.slope.net[0].weight,
                       "jet":net.jet_mlp.hidden[0].weight}
            for label,term in (("momentum",m),("continuity",d)):
                g = torch.autograd.grad(term,tuple(tracked.values()),retain_graph=True)
                grad_audit[label] = {k:float(v.norm()) for k,v in zip(tracked,g)}
                if not all(np.isfinite(v) and v > 0 for v in grad_audit[label].values()):
                    raise RuntimeError(f"Missing physics gradient: {grad_audit}")
            before = {k:v.detach().clone() for k,v in tracked.items()}
        loss = a.physics_weight*(m + .8*d) + data + a.bc_weight*bc
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        optimizer.step()
        if step == 0:
            grad_audit["delta_after_first_step"]={k:float((tracked[k].detach()-v).norm()) for k,v in before.items()}
            write_json(out/"physics_gradient.json",grad_audit)
        if step == first or step+1 == a.steps or (step+1)%10 == 0:
            log.append(dict(stage="physics",step=step+1,loss=float(loss.detach()),momentum=float(m.detach()),
                            continuity=float(d.detach()),data=float(data.detach()),boundary=float(bc.detach()),
                            elapsed_s=elapsed+perf_counter()-tic))
            write_json(out/"history.json",log)
            print(log[-1],flush=True)
        if step+1 in (a.steps,a.stop_after) or (step+1)%50 == 0:
            replace_file(dict(step=step+1,weights=net.state_dict(),optimizer=optimizer.state_dict(),
                              history=log,audit=grad_audit,elapsed=elapsed+perf_counter()-tic),out/"resume.pt")
        if step+1 == a.stop_after and step+1 < a.steps:
            return
    replace_file(dict(kind="full_field_mlp",config=cfg,state=net.cpu().state_dict()),out/"model.pt")
    write_json(out/"freeze.json",dict(model_sha256=sha(out/"model.pt"),config_sha256=sha(out/"config.json"),
                                     steps=a.steps,elapsed_s=elapsed+perf_counter()-tic,device=a.device))
    print("Frozen",out/"model.pt",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--source",type=Path,default=JET)
    p.add_argument("--source-sha",default="")
    timing = p.add_mutually_exclusive_group()
    timing.add_argument("--offgrid-times",action="store_true",help="Exclude hidden times from both PDE queries and BC queries")
    timing.add_argument("--midpoint-times",action="store_true",default=argparse.SUPPRESS,
                        help="Use only the three anchors and ten inter-frame midpoints as PDE/BC query times")
    p.add_argument("--warm-cpu-rng",type=Path,help="Replay only the CPU RNG state before anchor/slope branch initialization")
    p.add_argument("--mode",choices=("three","two"),default="three")
    for key,default in dict(main_rank=12,slope_rank=10,width=64,steps=18,warm_steps=40,batch=96,
                            data_batch=256,sites=2048,seed=20261123).items():
        p.add_argument("--"+key.replace("_","-"),type=int,default=default)
    p.add_argument("--lr",type=float,default=2e-5)
    p.add_argument("--physics-weight",type=float,default=.025)
    p.add_argument("--bc-weight",type=float,default=.04)
    p.add_argument("--wall-balanced",action="store_true",help="Stratified near-wall data and bounded local velocity RMS")
    p.add_argument("--outlet-gate-width",type=float,default=0.,help="Smooth pressure gate width in metres, zero disables")
    p.add_argument("--stop-after",type=int,default=-1)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    if a.batch<11 or a.sites<4 or a.steps<1:
        p.error("Expected batch >=11, sites >=4 and steps >=1")
    main(a)
