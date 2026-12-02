"""Verify a collected T1 path with NumPy and original-class labels."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from fingerprints import array_digest


def sha(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()


def read(p):return json.loads(Path(p).read_bytes())


def inspect(root):
    root=Path(root)
    cfg=read(root/"config.json")
    spec=read(root/"protocol.json")
    dsha=sha(root/"design.npz")
    assert dsha==cfg["design_hash"] and cfg["protocol_hash"]==spec["protocol_hash"]
    remote_formal=spec["profile"]=="formal"
    reference=read(Path(__file__).with_name("t0_reference.json"))
    checks=0;max_error=0.;count={};rows_raw=[]
    exposure=spec["exposure_epochs"];horizon=spec["recovery_epochs"]
    E=cfg["num_exposure"];N=cfg["num_recovery"]
    sk=(N+63)//64;ex=(E+63)//64
    with np.load(root/"source_labels.npz",allow_pickle=False) as z:
        truths={s:z[s] for s in ("train","test")}
    if remote_formal:
        assert all(array_digest(v)==reference["sources"][cfg["dataset"]][s+"_labels"] for s,v in truths.items())
    with np.load(root/"design.npz",allow_pickle=False) as z:
        source_ids={s:z[k] for s,k in (("validation","validation"),("test","test_ids"))};pi=z["permutation"]
        assert sorted(pi)==list(range(10))
        if remote_formal:
            assert all(array_digest(z[k])==h for k,h in reference["designs"][f"{cfg['dataset']}/{cfg['seed']}"].items())
        assert len(np.unique(np.concatenate([z["exposure"],z["recovery"],source_ids["validation"]])))==E+N+len(source_ids["validation"])
    for split,epochs,name in (("validation",[0,.25,.5,.75,*range(1,horizon+1)],"metrics"),("test",spec["test_epochs"],"test_metrics")):
        rows=read(root/f"{name}.json");count[split]=len(rows)
        assert [r["recovery_epoch"] for r in rows]==epochs
        for r,t in zip(rows,epochs):
            step=int(t*sk) if t==int(t) else min(range(1,sk+1),key=lambda i:abs(min(i*64,N)-t*N))
            samples=(step//sk)*N+(step%sk)*64
            assert r["split"]==split and r["recovery_step"]==step and r["global_step"]==exposure*ex+step
            assert r["recovery_sources_seen"]==samples and math.isclose(r["actual_recovery_epoch"],samples/N,abs_tol=1e-14)
            pred_file=root/r["predictions_file"]
            assert sha(pred_file)==r["predictions_sha256"] and (root/r["checkpoint_file"]).is_file()
            with np.load(pred_file,allow_pickle=False) as z:
                ids=z["source_ids"];target=z["targets"];pred=z["predictions"]
                assert np.array_equal(ids,source_ids[split]) and np.array_equal(z["permutation"],pi)
                assert np.array_equal(target,truths["train" if split=="validation" else "test"][ids])
                assert np.array_equal(z["color_ids"],np.arange(10)) and pred.shape==(len(ids),10) and pred.dtype==np.uint8 and pred.max()<10
            ok=pred==target[:,None]
            aligned=ok[np.arange(len(ids)),pi[target]]
            m=ok.mean();q=ok.all(axis=1).mean();a=aligned.mean();c=(ok.sum()-aligned.sum())/(len(ids)*9)
            f=sum(np.count_nonzero(pred[:,i]!=pred[:,j]) for i in range(10) for j in range(i))/(45*len(ids))
            scores={"mean_color_accuracy":m,"all_colors_accuracy":q,"aligned_accuracy":a,"conflict_accuracy":c,
                    "shortcut_gap":a-c,"abs_shortcut_gap":abs(a-c),"flip_rate":f,"recovery_score":m*(1-abs(a-c))*(1-f)}
            scores.update({f"class_q_{y}":ok[target==y].all(axis=1).mean() for y in range(10)})
            for k,v in scores.items():
                err=abs(r[k]-v);assert err<=1e-12,(pred_file,k,err)
                checks+=1;max_error=max(max_error,err)
            rows_raw.append(len(ids)*10)
    ptr=read(root/"latest.json")
    assert sha(root/ptr["file"])==ptr["sha256"]
    assert read(root/"status.json")["training_complete"]
    recorded=[]
    for f in read(root/"step_logs.json"):recorded.extend(read(root/f))
    assert len(recorded)==exposure*ex+horizon*sk
    assert [r[0] for r in recorded]==list(range(1,len(recorded)+1))
    assert sum(r[3] for r in recorded)==exposure*E+horizon*N
    return dict(task="T1",profile=spec["profile"],expected_validation=4+horizon,
        expected_test=len(spec["test_epochs"]),validation=count["validation"],test=count["test"],final_epoch=horizon,exposure=exposure,
        dataset=cfg["dataset"],p=cfg["p"],seed=cfg["seed"],verified_raw_metric_cells=checks,maximum_absolute_error=max_error,
        prediction_cells=sum(rows_raw),training_steps=len(recorded),final_checkpoint=ptr,design_sha256=dsha)
