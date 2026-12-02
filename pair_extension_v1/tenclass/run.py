"""Run one paired 10-class path from the historical training design."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

HERE=Path(__file__).resolve().parent
LEGACY=HERE.parent/"other/legacy"
sys.path.insert(0,str(LEGACY))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
import torch
import torchvision
from filelock import FileLock
import engine
from audit import inspect
from experiment_io import atomic,digest,load_checkpoint,model_hash,read_json,save_npz,write_json
from source import prepare


def parse(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset",required=True,choices=["mnist","emnist_digits"])
    ap.add_argument("--seed",type=int,choices=[42,43,44],required=True)
    ap.add_argument("--p",type=float,choices=[.1,.9,.99],required=True)
    ap.add_argument("--exposure",type=int,choices=[4,32],required=True)
    ap.add_argument("--cache",type=Path,required=True)
    ap.add_argument("--shared",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--device",default="cpu")
    ap.add_argument("--eval-batch-size",type=int,default=512)
    ap.add_argument("--threads",type=int,default=2)
    ap.add_argument("--stop-after-steps",type=int)
    ap.add_argument("--audit",action="store_true")
    ap.add_argument("--smoke",action="store_true")
    return ap.parse_args(argv)


def run(args):
    root=args.out.resolve()
    if args.audit:
        print(json.dumps(inspect(root)));return
    root.mkdir(parents=True,exist_ok=True)
    if args.shared is None:args.shared=root.parent/"shared_t1"
    with FileLock(str(root/".run.lock"),timeout=0):
        if (root/"complete.json").exists():
            receipt=read_json(root/"complete.json")
            assert receipt["dataset"]==args.dataset and receipt["seed"]==args.seed and receipt["p"]==args.p and receipt["exposure"]==(1 if args.smoke else args.exposure)
            validate_manifest(root)
            print("Completed and reverified",flush=True)
            return receipt
        engine.configure(args.device,args.threads)
        if args.device.startswith("cuda"):
            assert torch.cuda.is_available()
            torch.cuda.set_device(torch.device(args.device).index or 0)
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(args.device)
        started=time.perf_counter()
        source,design,source_hashes,design_path=prepare(args)
        design_copy=root/"design.npz"
        if not design_copy.exists():atomic(design_copy,lambda f:f.write(design_path.read_bytes()))
        assert digest(design_copy)==design["hash"]
        if not (root/"source_labels.npz").exists():
            save_npz(root/"source_labels.npz",train=source["labels"],test=source["test_labels"])
        refs=read_json(HERE/"t0_reference.json")
        protocol=dict(version="T1-v1",baseline_protocol=refs["t0_protocol"],profile="smoke" if args.smoke else "formal",
            dataset=args.dataset,seed=args.seed,p=args.p,exposure_epochs=1 if args.smoke else args.exposure,
            recovery_epochs=2 if args.smoke else 20,test_epochs=[0,2] if args.smoke else [0,5,10,20],batch_size=64,
            eval_batch_size=args.eval_batch_size,model="SmallCNN",optimizer="Adam",learning_rate=.001,precision="FP32; TF32 disabled",
            source_hashes=source_hashes,design_sha256=design["hash"],torch_version=str(torch.__version__),numpy_version=np.__version__,
            python_version=platform.python_version(),torchvision_version=torchvision.__version__,
            device_type=torch.device(args.device).type,cuda_version=torch.version.cuda,threads=args.threads,
            device_family=torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "CPU",
            code_sha256={p.name:digest(p) for p in [HERE/f for f in ("engine.py","run.py","design.py","source.py","fingerprints.py","t0_reference.json")]+
                         [LEGACY/f for f in ("experiment_io.py","experiment_metrics.py","experiment_data.py","model.py")]})
        protocol["protocol_hash"]=hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
        if (root/"protocol.json").exists():assert read_json(root/"protocol.json")==protocol,"Resume protocol mismatch"
        else:write_json(root/"protocol.json",protocol)
        assert model_hash(engine.initial_model(args.seed))==refs["initial"][f"{args.dataset}/{args.seed}"]
        engine.run_path(root,protocol,args.dataset,args.seed,args.p,source,design,args)
        engine.run_test(root,protocol,root,source,design,args)
        result=inspect(root)
        final=load_checkpoint(root/result["final_checkpoint"]["file"])
        rec_steps=protocol["recovery_epochs"]*((len(design["recovery"])+63)//64)
        assert all(int(s["step"])==rec_steps for s in final["optimizer"]["state"].values())
        assert final["epoch_index"]==protocol["exposure_epochs"]+protocol["recovery_epochs"] and final["next_batch"]==0
        files={p.relative_to(root).as_posix():{"bytes":p.stat().st_size,"sha256":digest(p)} for p in sorted(root.rglob("*"))
               if p.is_file() and p.name not in ("file_manifest.json","complete.json") and p.suffix not in (".tmp",".lock")}
        write_json(root/"file_manifest.json",files)
        result.update(success=True,evaluation_oom_retries=list(engine.EVAL_RETRIES),manifest_sha256=digest(root/"file_manifest.json"),files=len(files),total_bytes=sum(x["bytes"] for x in files.values()),
                      wall_seconds=time.perf_counter()-started,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(args.device) if args.device.startswith("cuda") else None)
        write_json(root/"complete.json",result)
        print(json.dumps(result),flush=True)
        return result


def validate_manifest(root):
    assert read_json(root/"complete.json")["manifest_sha256"]==digest(root/"file_manifest.json")
    for name,e in read_json(root/"file_manifest.json").items():
        assert (root/name).stat().st_size==e["bytes"] and digest(root/name)==e["sha256"]


if __name__=="__main__":
    try:run(parse())
    except engine.PlannedStop as exc:
        print(exc,flush=True)
        raise SystemExit(75)
