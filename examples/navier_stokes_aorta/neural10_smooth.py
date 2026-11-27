"""Smooth coordinate MLP with anchor heads and continuous phase-conditioned velocity/pressure modes."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from . import neural10_train as train
from .neural10_data import DEFAULT, load, sha, write_json, read_json
from .neural10_modal import ModalFlow


class SmoothFlow(ModalFlow):
    """A shared spatial MLP predicts the allowed anchors and their nonlinear temporal departure."""
    def __init__(self, cfg, st, harmonic):
        super().__init__(cfg, st, harmonic)
        n = len(cfg["frames"])
        self.register_buffer("center", torch.tensor([-.017, .005, -.071]))
        self.register_buffer("scale", torch.tensor([.022, .020, .043]))
        self.register_buffer("freq", torch.randn(3,32)*torch.linspace(.6,7,32))
        width = cfg["width"]
        self.mlp = nn.Sequential(nn.Linear(70,width), nn.SiLU(), nn.Linear(width,width), nn.SiLU(),
                                 nn.Linear(width,width), nn.SiLU())
        self.anchors_head = nn.Linear(width,n*4)
        self.curve_head = nn.Linear(width,(n-1)*3*4)
        nn.init.zeros_(self.curve_head.weight)
        nn.init.zeros_(self.curve_head.bias)
        self.coefficients.requires_grad_(False)
        self.bubbles.requires_grad_(False)

    def encode(self, xyz, distance=None):
        prop = super().encode(xyz, distance)
        modal, bubbles, gate = self.spatial(prop)
        x = (xyz-self.center)/self.scale
        d = prop["depth"][:, None]
        phase = x@self.freq
        spatial = torch.cat((x,phase.sin(),phase.cos(),torch.tanh(d/.0002),
                             torch.tanh(d/.0007),torch.tanh(d/.003)),1)
        return dict(modes=modal, base_bubbles=bubbles, gate=gate, geo=spatial,
                    phi=prop["phi"], H=prop["H"], depth=d[:,0])

    def heads(self, feat):
        h = self.mlp(feat["geo"])
        n = len(self.config["frames"])
        endpoint = self.anchors_head(h).reshape(-1,n,4)
        delta = self.curve_head(h).reshape(-1,n-1,3,4)
        return endpoint, delta

    def decode(self, feat, t):
        endpoint, delta = self.heads(feat)
        tau = t.reshape(-1).double()
        left, right, s = self.temporal.segment(tau)
        chord = (left*(1-s[:,None])+right*s[:,None]).to(t.dtype)
        anchors = self.temporal.anchors
        q, dq = self.temporal.signal(tau)
        qa, dqa = self.temporal.signal(anchors)
        def fraction(values):
            at = self.temporal.phase(anchors,values)
            f = (self.temporal.phase(tau,values)-left.double()@at)/((right-left).double()@at)
            return (left*(1-f[:,None])+right*f[:,None]).to(t.dtype)
        stroke = fraction(self.temporal.stroke)
        head = fraction(self.temporal.lagged)
        m, g = feat["modes"], feat["gate"]
        z = torch.expm1(-feat["depth"]/.00025).neg()
        u = (stroke[:,:,None]*m[:,:,:3]).sum(1)*g[:,None] + feat["H"]*(z*(q.float()-stroke@qa.float()))[:,None]
        p = (head*m[:,:,3]).sum(1) + feat["phi"]*(dq.float()-head@dqa.float())
        c = self.temporal.curvature(t)
        const = (c[:,:,None]*feat["base_bubbles"]).sum(1)
        # Three independent temporal coordinates: symmetric, odd and inlet departure.
        phase = 8*(q.float()-chord @ qa.float())
        curve = torch.stack((torch.ones_like(t), (2*s-1).float(), phase),1)
        corr = ((c[:,:,None,None]*curve[:,None,:,None])*delta).sum((1,2))
        relax = self.config["relax"]*c.sum(1)
        drift = (stroke[:,:,None]*(endpoint[:,:,:3]-m[:,:,:3])).sum(1)
        return torch.cat((u + (g[:,None]*(const[:,:3]+corr[:,:3]+relax[:,None]*drift)),
                          (p+const[:,3]+corr[:,3])[:,None]),1)

    def save(self,path):
        tmp = path.with_suffix(".tmp")
        torch.save(dict(kind="neural10_smooth",config=self.config,state=self.state_dict()),tmp)
        tmp.replace(path)


def load_model(path, device="cpu"):
    ck = torch.load(path,map_location="cpu",weights_only=True)
    if ck["kind"]!="neural10_smooth":
        raise ValueError("Expected coordinate MLP")
    st = ck["state"]
    harm = {k.removeprefix("inertance."):v for k,v in st.items() if k.startswith("inertance.")}
    net = SmoothFlow(ck["config"],st,harm)
    net.load_state_dict(st)
    return net.to(device).eval()


def fit(args):
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    ck = torch.load(args.start,map_location="cpu",weights_only=True)
    if ck["kind"]!="neural10_spline":
        raise ValueError("Supply a verified spline start")
    mode = torch.load(args.mode,map_location="cpu",weights_only=True)
    cfg = dict(ck["config"],width=args.width,relax=args.relax)
    args.out.mkdir(parents=True,exist_ok=args.resume)
    config = dict(options={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()
                           if k not in ("resume","until","log_every","device")},
                  initialization_sha256=sha(args.start),inertance_sha256=sha(args.mode),
                  source_sha256=sha(Path(__file__)),data_sha256=sha(args.data),
                  hypothesis="Global smooth coordinate MLP learns temporal curvature with full NS, known frames and independent BCs")
    net = SmoothFlow(cfg,ck["state"],mode).to(args.device)
    if args.resume:
        if read_json(args.out/"config.json")!=config:
            raise ValueError("Resume config mismatch")
    else:
        write_json(args.out/"config.json",config)
    xyz,vals,depth,ids,geom,fs = load(args.data)
    if list(fs)!=cfg["frames"]:
        raise ValueError("Frame mismatch")
    draw = train.pools(geom,ids,depth,args)
    if not args.resume:
        np.savez_compressed(args.out/"split.npz",**draw)
    cache = train.build_cache(net,geom,xyz,vals,draw,args.device)
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=args.lr,weight_decay=1e-6)
    first = 0
    elapsed = 0.
    if args.resume:
        resume = torch.load(args.out/"resume.pt",map_location=args.device,weights_only=True)
        first, elapsed = resume["step"], resume["seconds"]
        saved = torch.load(args.out/f"model_{first:06d}.pt",map_location=args.device,weights_only=True)
        net.load_state_dict(saved["state"])
        opt.load_state_dict(resume["optimizer"])
    table = net.table.detach().cpu().numpy()
    ready = time.perf_counter()
    print(f"Smooth model ready after {ready-start:.1f} s",flush=True)
    for step in range(first+1,args.until+1):
        rng = np.random.default_rng(np.random.SeedSequence((args.seed,step,33)))
        ids = torch.as_tensor(rng.integers(len(cache["target"]),size=args.aux_batch),device=args.device)
        data = train.select(cache["obs"],ids)
        obs, _ = net.heads(data)
        target = cache["target"][ids]
        aux = ((obs[:,:,:3]*data["gate"][:,None,None]-target[:,:,:3])/.24).square().mean()
        aux = aux + .12*((obs[:,:,3]-target[:,:,3])/.65).square().mean()
        if step > args.warmup:
            loss, terms = train.run_batch(net,cache,args,fs,table,draw,step)
            loss = loss + args.aux*aux
        else:
            loss, terms = aux, {}
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(),4.)
        opt.step()
        if step % args.log_every == 0 or step==args.until:
            secs = elapsed+time.perf_counter()-ready
            record = dict(step=step,training_s=secs,aux=float(aux.detach()),loss=float(loss.detach()),
                          terms={k:float(v.detach()) for k,v in terms.items()})
            print(record,flush=True)
            with (args.out/"history.jsonl").open("a") as h:
                h.write(json.dumps(record,allow_nan=False)+"\n")
            net.save(args.out/f"model_{step:06d}.pt")
            torch.save(dict(step=step,seconds=secs,optimizer=opt.state_dict()),args.out/"resume.tmp")
            (args.out/"resume.tmp").replace(args.out/"resume.pt")
    write_json(args.out/"stage.json",dict(steps=args.until,setup_s=ready-start,training_s=elapsed+time.perf_counter()-ready))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("out","start","mode"):
        cli.add_argument("--"+name,required=True,type=Path)
    cli.add_argument("--data",type=Path,default=DEFAULT/"three.json")
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--resume",action="store_true")
    for name, val in dict(until=1200,warmup=300,log_every=400,seed=201126,width=96,
                          batch=96,boundary=32,observations=64,aux_batch=768,
                          bulk_sites=4608,layer_sites=1536,obs_sites=60000).items():
        cli.add_argument("--"+name.replace("_","-"),type=int,default=val)
    for name, val in dict(lr=.0012,aux=.25,physics=.16,bc_weight=.8,div_weight=.25,
                          observation_weight=1.,layer_fraction=.25,layer_physics=.16,relax=.12).items():
        cli.add_argument("--"+name.replace("_","-"),type=float,default=val)
    fit(cli.parse_args())
