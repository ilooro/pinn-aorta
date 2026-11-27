"""Independent pre-freeze audit using geometry, training journals and a synthetic metric check."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .anchor_evaluate import masks,summary
from .efficient_evaluate import errors,metrics
from .solver_pressure_pack import TARGET
from .three_frame_prepare import DATA,REPO,sha


OLD=REPO/"artifacts/aorta_20261119"
HIDDEN=np.array([411,412,413,414,416,417,418,419],dtype="f4")/100


def times_check(values,extra=()):
    x=np.asarray(values,"f4").reshape(-1)
    banned=np.r_[HIDDEN,np.array(extra,"f4")]
    gap=float(min(np.min(abs(x-b)) for b in banned))
    if gap==0: raise ValueError("A training or numerical stencil hits a hidden timestamp")
    return dict(evaluations=len(x),distinct_times=len(np.unique(x)),min_gap_s=gap)


def reserves():
    quad=np.load(REPO/"artifacts/efficient_geometry/sobol.npz")
    reg=np.load(REPO/"artifacts/efficient_geometry/sobol_wall.npz")
    wall=np.load(DATA/"near_wall_c/validation_geometry.npz")
    support=np.load(OLD/"support_masks.npz")
    split=torch.load(DATA/"index/test_indices_n100k_101t.pth",weights_only=True,map_location="cpu")
    test=split["t4.10"].numpy()
    control=[np.array_equal(test,split[f"t{f/100:.2f}"].numpy()) for f in range(410,421)]
    with np.load(OLD/"dense/spatial_ids.npz") as observed:fit=observed["point_id"]
    with np.load(OLD/"data/spatial_ids.npz") as z: sparse=z["native_ids"];proj=z["projected_ids"]
    assert len(test)==len(np.unique(test))==100000 and all(control) and not np.intersect1d(test,proj).size
    assert len(fit)==len(np.unique(fit))==400000 and not np.intersect1d(fit,wall["vertex_ids"]).size
    nonzero=quad["weights"]!=0
    assert not (np.isin(quad["ids"],fit)&nonzero).any()
    assert np.allclose(quad["weights"].sum(1),1,rtol=0,atol=1e-7)
    recompute=~(np.isin(quad["ids"],sparse)&nonzero).any(1)
    assert np.array_equal(recompute,support["native_lumen"])
    independent=np.load(TARGET/"solver/independent_support_masks.npz")
    assert all(np.array_equal(support[k],independent[k]) for k in support.files)
    sets=dict(projected_test=len(test),native_lumen=len(quad["sites"]),native_wall=len(wall["points"]))
    counts={}
    for pop,n in sets.items():
        counts[pop]={key:(n if isinstance(mask,slice) else int(mask.sum())) for key,mask in masks(pop,wall,reg)}
        assert sum(count for key,count in counts[pop].items() if key!="all")==n
    return dict(counts_per_frame=counts,retained_known_support_masks={k:int(support[k].sum()) for k in support},
                all_projected_point_ids_constant_over_11_frames=all(control),
                dense_id_overlap_with_native_wall_and_sobol=0,verified_sparse_dense_masks=True,
                across_eight_hidden_frames={k:n*8 for k,n in sets.items()})


def synthetic_metrics():
    rng=np.random.default_rng(8730)
    y=[rng.normal(size=(k,4)) for k in [7,4,12]]
    f=[v+.04*(i+1)*rng.normal(size=v.shape) for i,v in enumerate(y)]
    rows=[dict(model="test",dataset="synthetic",band="all",subset="smoke",time_s=i,
               p_mean_bias=float((p[:,3]-v[:,3]).mean()),**metrics(errors(v,p))) for i,(v,p) in enumerate(zip(y,f))]
    _,result=summary(rows)
    out={}
    for r,idx in zip(result,(slice(0,3),3)):
        a,b=np.concatenate(y)[:,idx],np.concatenate(f)[:,idx]
        expected=100*np.linalg.norm(a-b)/np.linalg.norm(a)
        single=[100*np.linalg.norm((p-v)[:,idx])/np.linalg.norm(v[:,idx]) for v,p in zip(y,f)]
        assert np.allclose([r["pooled_pct"],r["mean_frame_pct"],r["worst_frame_pct"]],
                           [expected,np.mean(single),max(single)],rtol=1e-13)
        out[r["field"]]=[float(expected),float(np.mean(single)),float(max(single))]
    return out


def audit():
    result=dict(reserves=reserves(),synthetic_pooled_mean_max_pct=synthetic_metrics(),numerical={},hybrid={},viscous={})
    configs=sorted((TARGET/"native").glob("*/config.json"))
    for file in configs:
        run=file.parent;name=run.name
        cfg=json.loads(file.read_text())
        if Path(cfg.get("mesh","")).name not in ("grid_390_deep.npz","grid_520.npz","grid_720.npz"): continue
        if not (run/"times.npy").exists(): continue
        a,b=cfg["first"],cfg["end"]
        t=np.linspace(a/100,b/100,cfg["steps"]+1)
        saved=np.load(run/"times.npy")
        assert len(saved)==len(np.unique(saved)) and abs(saved[0]-a/100)<1e-8 and abs(saved[-1]-b/100)<1e-8
        extra=[4.15] if a==410 and b==420 else []
        result["numerical"][name]=dict(initial_anchor=a,steps=cfg["steps"],all_steps=times_check(t,extra),
                                          saved=times_check(saved,extra),mesh=cfg["mesh"],mobility=cfg["mobility"])
        if cfg.get("restriction"):
            restart=TARGET/"solver/foam_init"
            meta=json.loads((restart/f"anchors_{a}.json").read_text())
            assert meta["frames"]==[a] and meta["source"][str(a)]==sha(OLD/f"dense/native_{a}.npz")
            group=np.load(REPO/cfg["restriction"],mmap_mode="r")
            original=np.load(TARGET/"native/original/vol.npy",mmap_mode="r")
            cells=np.load(REPO/cfg["mesh"])["volume"]
            reconstructed=np.load(run/"fields.npy",mmap_mode="r")[0]
            assert np.allclose(cells,np.bincount(group,original),rtol=2e-7,atol=1e-20)
            u=np.load(restart/f"U_{a}.npy",mmap_mode="r");p=np.load(restart/f"p_{a}.npy",mmap_mode="r")
            discrepancy=max(float(np.max(abs(np.bincount(group,original*v)/cells-reconstructed[:,j])))
                            for j,v in enumerate((*u.T,p)))
            assert discrepancy<2e-6
            result["numerical"][name]["verified_volume_weighted_restart"]={"max_abs":discrepancy,
                "restriction_sha256":sha(REPO/cfg["restriction"]),"input_U_sha256":sha(restart/f"U_{a}.npy"),
                "input_p_sha256":sha(restart/f"p_{a}.npy")}
    for cache in sorted((TARGET/"hybrid").glob("*_cache")):
        cfg_path=cache/"config.json"
        if not cfg_path.is_file() or not (cache/"collocation.npz").is_file(): continue
        c=json.loads(cfg_path.read_text());frames=c["frames"]
        extra=[4.15] if frames==[410,420] else []
        with np.load(cache/"collocation.npz") as z:
            stage=dict(frames=frames,pde=times_check(z["times"],extra),train_rows=int(z["training"].sum()))
        if (cache/"endpoints.npz").is_file():
            with np.load(cache/"endpoints.npz") as z:
                pairs=np.column_stack((z["frame_id"],z["point_id"]))
                assert set(pairs[:,0])<=set(frames) and len(np.unique(pairs,axis=0))==len(pairs)
                stage["observed_frame_rows"]={int(f):int((pairs[:,0]==f).sum()) for f in np.unique(pairs[:,0])}
        if (cache/"flux.npz").is_file():
            with np.load(cache/"flux.npz") as z:stage["flux"]=times_check(z["times"],extra)
        if "pressure_loader" in c:
            spec=json.loads((REPO/c["pressure"]).read_text())
            assert spec["frames"]==frames
            stage["pressure"]=c["pressure"]
        for field in ("velocity","other_velocity"):
            if field not in c:continue
            spec=json.loads((REPO/c[field]).read_text(encoding="utf-8-sig"))
            assert spec["frames"]==frames
            stage[field]=spec["runs"]
            for j,run in enumerate(spec["runs"]):
                fc=json.loads((REPO/run/"config.json").read_text())
                assert fc["first"]==frames[j] and fc["end"]>=frames[j+1]
        result["hybrid"][cache.name]=stage
    for archive in (TARGET/"neural").rglob("collocation.npz"):
        with np.load(archive) as z:
            keys=[k for k in z.files if k.startswith("segment") and k.endswith("_t")]
            if not keys: continue
            cfg=json.loads((archive.parent/"config.json").read_text());frames=cfg["frames"]
            extra=[4.15] if frames==[410,420] else []
            result["viscous"][str(archive.parent.relative_to(TARGET))]={"frames":frames,
                **{k:times_check(z[k][:,:,None].astype("f4")+np.array([0,.00015,-.00015],"f4"),extra) for k in keys}}
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=TARGET/"solver/pre_freeze_controls.json")
    arg=parser.parse_args()
    arg.output.write_text(json.dumps(audit(),indent=2),encoding="utf8")
    print(arg.output)
