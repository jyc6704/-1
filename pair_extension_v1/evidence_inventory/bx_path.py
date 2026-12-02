"""Run one historical Bx path, keeping October RNGs, optimizer and evaluation."""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from types import FunctionType, SimpleNamespace

HERE=Path(__file__).resolve().parent
LEGACY=HERE/"bx_legacy"
sys.path.insert(0,str(LEGACY))
import binary_step_experiment as old
import numpy as np
from filelock import FileLock


def load(path):
    return json.loads(path.read_bytes())


def dataset(root, data, pair):
    with FileLock(str(root/".cache.lock")):
        source=old.prepare_source(root,"mnist",old.load_source("mnist",data,False))
    # The old kernel uses 3/8 as its internal binary-label representation.
    # Only official source selection and this encoding vary with the digit pair.
    # Preserve genuine labels separately and export them beside every prediction.
    original={split:source[split].copy() for split in ("labels","test_labels")}
    for split,ys in original.items():
        source[split]=np.select([ys==pair[0],ys==pair[1]],(3,8),default=-1).astype(ys.dtype)
    return source,original


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--key",required=True)
    ap.add_argument("--data-root",required=True,type=Path)
    ap.add_argument("--output",required=True,type=Path)
    ap.add_argument("--cache",required=True,type=Path)
    ap.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    ap.add_argument("--eval-batch-size",type=int,default=512)
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--stop-after-steps",type=int)
    ap.add_argument("--gate-38",action="store_true")
    args=ap.parse_args()
    m=re.fullmatch(r"Bx-v1_(38|12|49)_mnist_s42_p(050|090|099)_e(01|02)",args.key)
    if not m or (m[2],m[3])==("099","02"):
        raise ValueError("A complete historical template is required")
    if (m[1]=="38")!=args.gate_38: raise ValueError("Existing 3/8 evidence is reused; separate 3/8 gate only.")
    pair=tuple(map(int,m[1]));p=int(m[2])/100;exposure=int(m[3])
    args.cache.mkdir(parents=True,exist_ok=True)
    work=args.output/args.key
    work.mkdir(parents=True,exist_ok=True)
    with FileLock(str(work/".path.lock"),timeout=0):
        old.configure(args.device,args.threads)
        source,original=dataset(args.cache,args.data_root,pair)
        ids,test=old.binary_ids(source)
        assert np.array_equal(ids,source["ids"][np.isin(original["labels"][source["ids"]],pair)])
        design=old.make_shared_design(work,source,ids,test,42,[.5,.9,.99],[1,2,5,10],5,name="mnist_38")
        # Retain the seed namespace used by the original for partition and palette.
        # The path identity and on-disk metadata distinguish pairs.
        manifest={k:old.digest(LEGACY/k) for k in old.CODE_FILES}
        assert manifest==json.loads((HERE/"bx_source_hashes.json").read_bytes())
        spec=dict(version="Bx-v1",original_protocol="21053c82788570b1eb971449ea509f65c5715a75987688871a04ae6b0344b0fd",
            original_code_sha256=manifest,adapter_sha256=old.digest(Path(__file__)),digits=pair,
            colors=[3,8],internal_encoding={str(pair[0]):3,str(pair[1]):8},device=args.device,
            torch=str(old.torch.__version__),numpy=np.__version__,eval_batch_size=args.eval_batch_size,
            recovery_epochs=5,exposure=exposure,p=p,seed=42)
        spec["protocol_hash"]=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
        if (work/"protocol.json").exists():
            assert load(work/"protocol.json")["protocol_hash"]==spec["protocol_hash"]
        old.write_json(work/"protocol.json",spec)
        # Store original-source labels, binary class IDs, and the two-color map.
        # Preserve the original metric keys for legacy numerics and document
        # that digit3_q and digit8_q denote encoded classes 0 and 1.
        def save_predictions(path,**arrays):
            if "predictions" in arrays:
                ids=arrays["source_ids"]
                labels=original["labels" if "validation" in path.name else "test_labels"][ids]
                classes=(labels==pair[1]).astype(np.uint8)
                assert np.array_equal(arrays["targets"],np.asarray([3,8])[classes])
                arrays.update(original_digits=labels,class_ids=classes,digit_ids=np.asarray(pair))
            old.save_npz(path,**arrays)
        patched=FunctionType(old.run_path.__code__,dict(old.run_path.__globals__,save_npz=save_predictions),
                             name=old.run_path.__name__,argdefs=old.run_path.__defaults__)
        runargs=SimpleNamespace(device=args.device,batch_size=64,eval_batch_size=args.eval_batch_size,
            checkpoint_every_steps=25,stop_after_steps=args.stop_after_steps,recovery_epochs=5)
        try:
            folder=patched(work,spec,42,p,exposure,source,design,runargs,"mnist_"+m[1])
        except old.PlannedStop:
            if args.stop_after_steps is None: raise
            print("planned checkpoint stop",flush=True)
            return
        rows=load(folder/"metrics.json")
        ptr=load(folder/"latest.json")
        assert old.digest(folder/ptr["file"])==ptr["sha256"]
        assert len(rows)==1+5*math.ceil(len(design["recovery"])/64)
        checked=0
        for path in (folder/"raw"/"predictions").glob("*.npz"):
            with np.load(path,allow_pickle=False) as z:
                t=z["class_ids"]
                assert np.array_equal(z["original_digits"],np.array(pair)[t]) and np.array_equal(z["color_ids"],[3,8])
                for step,mat in zip(z["steps"],z["predictions"]):
                    r=rows[int(step)]
                    assert abs(np.all(mat==t[:,None],axis=1).mean()-r["all_colors_accuracy"])<1e-12
                    assert r["predictions_sha256"]==old.digest(path)
                    checked+=1
        assert checked==len(rows) and load(folder/"status.json")["training_complete"]
        old.write_json(work/"verified.json",dict(key=args.key,validation=checked,test=0,metrics=str((folder/"metrics.json").relative_to(work)),
            checkpoint=ptr,source_digits=pair,class_ids=[0,1],color_ids=[3,8],test_observations_in_template=0,
            local_cuda_visible=os.environ.get("CUDA_VISIBLE_DEVICES"),historical_device="cpu"))


if __name__=="__main__":
    main()
