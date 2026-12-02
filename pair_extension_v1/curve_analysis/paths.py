"""Resolve a unique chain of verified metric segments for each binary trajectory."""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
KEY=["digits","dataset","seed","p","exposure"]
EXP=[4,8,16,24,32]
P=[.5,.8,.9,.99]
PAIRS=["38","12","49"]
DS=["mnist","emnist_digits"]


def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()


def published(root):
    groups = {}
    for path in sorted((root / "B").glob("*/*/*/*/*/validation_*.json")):
        digits, dataset, seed, exposure, prob = path.parent.relative_to(root / "B").parts
        key = (digits, dataset, int(seed[1:]), float(prob[1:]), int(exposure[1:]))
        number = int(path.stem.rsplit("_", 1)[1])
        groups.setdefault(key, {})[number] = (path, path.with_name(f"test_{number}.json"))
    if len(groups) != 360:
        raise ValueError(f"Expected 360 binary paths, found {len(groups)}")
    return {key: [segments[n] for n in range(len(segments))] for key, segments in groups.items()}


def legacy():
    groups={}
    old=ROOT/"analysis_1125/followup_1441"
    for src in [ROOT/"inputs/results/full",ROOT/"analysis_1125/experiment/collected",
                old/"experiment/collected",old/"experiment_p090/collected"]:
        files=sorted((src/"runs").glob("*/*/*/*/metrics.json"))
        assert len(files) in (120,36,24,12)
        for path in files:
            ds,seed,exp,p=path.relative_to(src/"runs").parts[:4]
            key=("38",ds.removesuffix("_38"),int(seed[4:]),int(p[1:])/100,int(exp[3:]))
            groups.setdefault(key,[]).append((path,path.with_name("test_metrics.json")))
    assert len(groups)==120
    return groups


def custom(path):
    """The input manifest supplies zero or more complete replacement chains."""
    groups={}
    entries=pd.read_csv(path,dtype={"digits":str}).sort_values("segment")
    assert not entries.duplicated(KEY+["segment"]).any()
    for rec in entries.to_dict("records"):
        d=re.sub(r"[^0-9]","",rec["digits"])
        ds=rec["dataset"]
        key=(d,ds,int(rec["seed"]),float(rec["p"]),int(rec["exposure"]))
        assert d in PAIRS and ds in DS and key[2] in (42,43,44) and key[3] in P and key[4] in EXP
        paths=[]
        for split in ("validation","test"):
            f=(path.parent/rec[f"{split}_json"]).resolve(strict=True)
            assert digest(f)==rec[f"{split}_sha256"], f
            paths.append(f)
        groups.setdefault(key,[]).append(tuple(paths))
    return groups


def load_chain(key,segments):
    validation=[];test=[];sources=[]
    for idx,pair in enumerate(segments):
        for path,split,dest in zip(pair,("validation","test"),(validation,test)):
            raw=path.read_bytes()
            rows=json.loads(raw)
            assert rows and all(r["split"]==split for r in rows)
            for r in rows:
                assert r["seed"]==key[2] and r["p"]==key[3] and r["exposure_epochs"]==key[4]
                assert r["dataset"] in (key[1],key[1]+"_"+key[0])
                if "digits" in r:
                    assert re.sub(r"[^0-9]","",str(r["digits"]))==key[0]
            dest.extend(rows)
            sources.append(dict(segment=idx,split=split,path=str(path),bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),rows=len(rows),first_step=rows[0]["recovery_step"],last_step=rows[-1]["recovery_step"]))
    out=[]
    for rows in (validation,test):
        d=pd.DataFrame(rows)
        assert d.num_recovery.nunique()==1 and d.num_sources.nunique()==1
        n=int(d.num_recovery.iat[0]);k=(n+63)//64
        step=d.recovery_step.to_numpy(dtype=int)
        horizon,ticks=divmod(step[-1],k)
        assert ticks==0 and horizon in (5,10,20)
        expected=np.arange(step[-1]+1) if d.split.iat[0]=="validation" else np.array([i*k for i in (0,5,10,20) if i<=horizon])
        assert np.array_equal(step,expected),(key,step[-1],len(rows),len(expected))
        s=(step//k)*n+(step%k)*64
        assert np.array_equal(s,d.recovery_samples_seen) and np.allclose(s/n,d.actual_recovery_epoch,rtol=0,atol=1e-12)
        q=d.all_colors_accuracy.to_numpy()
        assert np.isfinite(q).all() and np.all((q>=0)&(q<=1))
        assert np.allclose(q,d.mean_color_accuracy-d.flip_rate/2,rtol=0,atol=1e-12)
        assert np.allclose(d.shortcut_gap,d.aligned_accuracy-d.conflict_accuracy,rtol=0,atol=1e-12)
        out.append((step,s,s/n,q,n,k,d.flip_rate.to_numpy(),d.shortcut_gap.to_numpy()))
    assert out[0][0][-1]==out[1][0][-1]
    return *out,sources
