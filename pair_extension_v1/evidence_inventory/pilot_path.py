"""One paired P0/P0x/P1 pilot, with an epoch checkpoint and full validation predictions."""
import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
HERE=Path(__file__).resolve().parent
LEGACY=HERE.parent/"other"/"legacy"
sys.path.insert(0,str(LEGACY))
import numpy as np
import torch
from filelock import FileLock
from torch.utils.data import Dataset
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
import dataset as data
import recovery_experiment as recover
from experiment_io import write_json,save_npz,save_checkpoint,digest,rng_state,restore_rng,load_checkpoint
from model import BinarySmallCNN
from pilot import seed_everything
from train import train_one_epoch


class OriginalPair(Dataset):
    """Expose October's internal binary labels while retaining genuine present-day digits."""
    def __init__(self,mnist,digits):
        self.mnist=mnist
        mask=(mnist.targets==digits[0])|(mnist.targets==digits[1])
        self.original_indices=torch.where(mask)[0]
        self.original_targets=mnist.targets[self.original_indices]
        self.targets=torch.where(self.original_targets==digits[0],3,8)
    def __len__(self):
        return len(self.targets)
    def __getitem__(self,idx):
        src=int(self.original_indices[idx])
        image,_=self.mnist[src]
        return image,int(self.targets[idx]),src


def read(path):
    return json.loads(path.read_bytes())


def prepare(mnist,digits,task,seed,p):
    base=OriginalPair(mnist,digits)
    if task=="P1":
        prepared=recover.prepare_seed(base,seed,10)
        exp,rec,val=prepared["splits"]
        assignments=prepared["assignments"]
        initial=prepared["initial_state"]
    else:
        exp,val=data.split_train_validation(base,seed,.2)
        rec=None
        initial=None
        assignments=dict(hue_offsets=data.make_hue_offsets(len(mnist),seed),recovery_color_ids={})
    ys=data.subset_labels(exp)
    biased=data.make_biased_color_ids(ys,p,seed)
    recover.validate_colors(ys,biased,p)
    aligned=data.subset_labels(val)
    anti=torch.where(aligned==3,8,3)
    return base,exp,rec,val,assignments,initial,biased,aligned,anti


def design_arrays(base,exp,rec,val,assignments,colors,aligned,anti,digits):
    source=lambda part:base.original_indices[part.indices].numpy()
    arrays={"exposure_source_ids":source(exp),"validation_source_ids":source(val),
            "digits":np.asarray(digits),"color_ids":np.asarray([3,8]),
            "hue_by_official_train_id":assignments["hue_offsets"].numpy(),"exposure_colors":colors.numpy(),
            "validation_aligned":aligned.numpy(),"validation_conflict":anti.numpy()}
    if rec is not None:
        arrays["recovery_source_ids"]=source(rec)
        for ep,col in assignments["recovery_color_ids"].items():
            arrays[f"recovery_colors_{ep}"]=col.numpy()
    return arrays


@torch.inference_mode()
def observe(model,val,assign,aligned,anti,device,seed,digits,src,original_targets):
    saved=rng_state();training=model.training
    model.eval()
    pred=np.empty((len(val),2),dtype=np.uint8)
    expected=original_targets[src]
    target=(expected==digits[1]).astype(np.uint8)
    ix=np.arange(len(val))
    try:
        for colors,cols in ((aligned,target),(anti,1-target)):
            v=data.SpuriousColoredMNIST(val,colors,assign["hue_offsets"])
            loader=recover.make_loader(v,64,0,seed,False)
            values=torch.cat([model(x.to(device)).argmax(1).cpu() for x,*_ in loader]).numpy()
            pred[ix,cols]=values
    finally:
        model.train(training);restore_rng(saved)
    correct=pred==target[:,None];a=correct[ix,target].mean();c=correct[ix,1-target].mean()
    q=correct.all(1).mean();m=correct.mean();f=(pred[:,0]!=pred[:,1]).mean()
    assert abs(q-(m-f/2))<1e-12
    metrics=dict(all_colors_accuracy=float(q),mean_color_accuracy=float(m),neutral_accuracy=float((a+c)/2),
                 aligned_accuracy=float(a),conflict_accuracy=float(c),shortcut_gap=float(a-c),flip_rate=float(f),
                 recovery_score=float((a+c)/2*(1-abs(a-c))*(1-f)))
    return dict(predictions=pred,original_digits=expected,class_ids=target,source_ids=src,color_ids=np.array([3,8])),metrics


def run(args):
    m=re.fullmatch(r"(P0x|P0|P1)-v1_(38|12|49)_mnist_s(42|43|44)_p(050|090|099)_e01",args.key)
    if not m: raise ValueError(args.key)
    task,dp,s,tag=m.groups(); digits=tuple(map(int,dp));seed=int(s);p=int(tag)/100
    if (task=="P0" and (p,seed)!=(.99,42)) or (task=="P0x" and (p,seed)!=(.9,42)): raise ValueError(args.key)
    if (dp=="38")!=args.gate_38: raise ValueError("Existing 3/8 pilots reserved for separately identified validation runs.")
    horizon=10 if task=="P1" else 0
    if args.stop_at_epoch is not None and not 0<=args.stop_at_epoch<=horizon: raise ValueError("stop epoch")
    root=args.output/args.key;root.mkdir(parents=True,exist_ok=True)
    with FileLock(str(root/".path.lock"),timeout=0):
        torch.set_num_threads(args.threads)
        seed_everything(seed)
        official=MNIST(str(args.data_root),train=True,download=False,transform=ToTensor())
        base,exp,rec,val,a,initial,biased,aligned,anti=prepare(official,digits,task,seed,p)
        arrays=design_arrays(base,exp,rec,val,a,biased,aligned,anti,digits)
        design=root/"design.npz"
        if design.exists():
            with np.load(design,allow_pickle=False) as old:
                assert set(old.files)==set(arrays) and all(np.array_equal(old[k],v) for k,v in arrays.items())
        else: save_npz(design,**arrays)
        seed_everything(seed)
        model=BinarySmallCNN().to(args.device)
        if initial is not None: model.load_state_dict(initial)
        optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        source_files=[args.data_root/"MNIST"/"raw"/n for n in ("train-images-idx3-ubyte","train-labels-idx1-ubyte")]
        spec=dict(task=task,key=args.key,digits=list(digits),color_ids=[3,8],class_ids=[0,1],source_numbers="official train indices",
                  p=p,exposure_epochs=1,recovery_epochs=horizon,seed=seed,device=args.device,torch_version=str(torch.__version__),
                  batch_size=64,threads=args.threads,init_sha256=recover.state_hash(model.state_dict()),
                  design_sha256=digest(design),driver_sha256=digest(Path(__file__)),data_sha256={f.name:digest(f) for f in source_files},
                  source_sha256={k:digest(LEGACY/k) for k in ["dataset.py","model.py","train.py","recovery_experiment.py","pilot.py","metrics.py","experiment_io.py"]})
        prot_sha=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
        if (root/"protocol.json").exists(): assert read(root/"protocol.json")==spec
        else: write_json(root/"protocol.json",spec)
        ptr=root/"latest.json"
        start=0; rows=[]
        if ptr.exists():
            pointer=read(ptr);ckpt=root/pointer["file"]
            assert digest(ckpt)==pointer["sha256"]
            state=load_checkpoint(ckpt)
            assert state["protocol_hash"]==prot_sha
            model.load_state_dict(state["model"]);optimizer.load_state_dict(state["optimizer"]);restore_rng(state["rng"])
            start=state["next_epoch"];rows=state["rows"]
        for epoch in range(start,horizon+1):
            subset=exp if epoch==0 else rec
            colors=biased if epoch==0 else a["recovery_color_ids"][epoch]
            shuffle_seed=seed if epoch==0 else seed+20000+epoch
            loader=recover.make_loader(data.SpuriousColoredMNIST(subset,colors,a["hue_offsets"]),64,0,shuffle_seed,True)
            loss,acc=train_one_epoch(model,loader,optimizer,args.device)
            pred,metric=observe(model,val,a,aligned,anti,args.device,seed,digits,arrays["validation_source_ids"],official.targets.numpy())
            path=root/"predictions"/f"validation_e{epoch:02d}.npz"
            save_npz(path,**pred)
            recsize=len(rec) if rec is not None else 0
            rows.append(dict(key=args.key,split="validation",recovery_epoch=epoch,recovery_step=epoch*math.ceil(recsize/64),
                             recovery_samples_seen=epoch*recsize,num_sources=len(val),train_loss=loss,train_accuracy=acc,
                             predictions_file=path.relative_to(root).as_posix(),predictions_sha256=digest(path),**metric))
            if epoch==0 and horizon: optimizer=recover.reset_adam(model,optimizer)
            ckpt=root/"checkpoints"/f"epoch{epoch:02d}.pt"
            save_checkpoint(ckpt,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),rng=rng_state(),
                                     protocol_hash=prot_sha,rows=rows,next_epoch=epoch+1))
            write_json(ptr,dict(file=ckpt.relative_to(root).as_posix(),sha256=digest(ckpt)))
            write_json(root/"metrics.json",rows)
            print(f"{args.key} epoch {epoch}/{horizon}",flush=True)
            if args.stop_at_epoch==epoch: return
        assert [r["recovery_epoch"] for r in rows]==list(range(horizon+1))
        for r in rows:
            file=root/r["predictions_file"];assert digest(file)==r["predictions_sha256"]
            with np.load(file,allow_pickle=False) as z:
                assert np.array_equal(z["original_digits"],np.array(digits)[z["class_ids"]])
                assert r["all_colors_accuracy"]==np.all(z["predictions"]==z["class_ids"][:,None],axis=1).mean()
        write_json(root/"metrics.json",rows)
        write_json(root/"verified.json",dict(key=args.key,validation=len(rows),test=0,protocol_hash=prot_sha,
                   validation_sources=len(val),checkpoint=read(ptr),source_code_sha256=spec["source_sha256"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--key",required=True)
    parser.add_argument("--data-root",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--gate-38",action="store_true")
    parser.add_argument("--stop-at-epoch",type=int)
    run(parser.parse_args())
