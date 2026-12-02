"""One binary GPU path or one validation gate; all writes under the new study."""
import argparse
import copy
import math
import os
import signal
import sys
import time
from pathlib import Path
from runtime import (ANCHORS, DATASETS, EXPOSURES, HERE, OPS, ORIGINAL, PROBS, PROJECT, RUNS, STUDY,
                     digest, jobs, now, protocol, read, relative, require, require_location, write)

sys.path[:0]=[str(STUDY/"binary/legacy"),str(STUDY/"binary"),str(HERE/"guard")]
import torch
import numpy as np
from filelock import FileLock
import core_experiment as old
import server_worker as sw
import gpu_server as gpu
import pair_core as pair
import continuation as parent_guard

parent_guard.e, parent_guard.g, parent_guard.np, parent_guard.torch = old,gpu,np,torch
parent_guard.PARENT = ORIGINAL

def get_state(path):
    pointer=read(path/"latest.json")
    ckpt=path/pointer["file"]
    require(ckpt.resolve().is_relative_to(path.resolve()) and digest(ckpt)==pointer["sha256"],
            "Committed checkpoint hash mismatch")
    return old.load_checkpoint(ckpt)

def old_job(j):
    return dict(id=f"{j['dataset']}_s{j['seed']}_e{j['exposure']:02d}_p{round(j['p']*100):03d}",
                dataset=j["dataset"],seed=j["seed"],p=j["p"],exposure=j["exposure"])

def load(j):
    for f,expected in ANCHORS.items():
        require(digest(ORIGINAL/f)==expected,"Changed original anchor: "+f)
    args=sw.experiment_args(ORIGINAL,read(ORIGINAL/"config.json"))
    old.configure("cuda",args.num_threads)
    legacy_protocol=sw.check_protocol(ORIGINAL,args)
    source,original=sw.load_inputs(ORIGINAL,legacy_protocol,old_job(j))
    digits=tuple(int(i) for i in j["pair"])
    name=j["dataset"]+"_"+j["pair"]
    seed=j["seed"]
    shared=RUNS/"shared"/name/f"seed{seed}"
    shared.mkdir(parents=True,exist_ok=True)
    with FileLock(str(shared/"design.lock")):
        ids,tests=pair.binary_ids(source,digits)
        design=pair.make_shared_design(RUNS,source,ids,tests,seed,list(PROBS),list(EXPOSURES),20,name,digits)
        init=shared/"initial_model.pt"
        origin=ORIGINAL/"shared"/(j["dataset"]+"_38")/f"seed{seed}"/"initial_model.pt"
        if not init.exists(): old.atomic(init,lambda f:f.write(origin.read_bytes()))
        require(digest(init)==digest(origin),"Seed initial weights differ")
        if digits==(3,8):
            for k in original:
                if k!="hash":
                    require(np.array_equal(original[k],design[k]),"Design prefix mismatch: "+k)
        require(set(np.unique(source["labels"][design["validation"]]))==set(digits) and
                len(set(design["exposure"])&set(design["recovery"]))==0,
                "Pair labels or split membership differ")
    args.recovery_epochs=20
    return args,legacy_protocol,source,original,design,digits,name

def initialize_extension(j,args,legacy,source,original,design,new,path):
    state,link=parent_guard.boundary(old_job(j),source,original,design,args,legacy,new)
    path.mkdir(exist_ok=True,parents=True)
    root=path/"parent_link.json"
    link["parent_root"]=str(ORIGINAL)
    link["parent_test_file"]=(relative(j)/"test_metrics.json").as_posix()
    if root.exists():
        require(read(root)==link,"Parent ancestry mismatch")
    else: write(root,link)
    # Repeated entry only checks the existing pointer; never overwrite a child resume point.
    if not (path/"latest.json").exists():
        cp=path/"checkpoints"/f"step_{state['global_step']:07d}.pt"
        state["parent_link"]=link
        old.save_checkpoint(cp,state)
        write(path/"latest.json",dict(file=cp.relative_to(path).as_posix(),sha256=digest(cp)))
    return link

def branch(root,j,args,source,design,digits,name,new,stop=None):
    args=copy.copy(args)
    args.stop_after_steps=stop
    path=root/relative(j)
    sw.reconcile_committed_checkpoint(path,j["exposure"],20)
    try:
        pair.run_path(root,new,j["seed"],j["p"],j["exposure"],source,design,args,name,digits)
    except old.PlannedStop:
        if pair.STOP_REQUESTED: raise SystemExit(130)
        if stop is None: raise
    return path

def hand_checks(source,digits,design):
    pred=np.array([[0,0],[0,1],[1,0],[1,1]],dtype=np.uint8)
    y=np.array([digits[0],digits[0],digits[1],digits[1]])
    v=pair.binary_metrics(pred,y,digits)
    require(v["all_colors_accuracy"]==.5 and v["flip_rate"]==.5 and v["mean_color_accuracy"]==.75,
            "Two-color calculation differs from hand example")
    colors=pair.assign_binary_colors(y,1.,37,digits)
    require(np.array_equal(colors,[3,3,8,8]),"Digit class differs from assigned representative color")
    first=[]
    for d in digits:
        ix=next(i for i in design["exposure"] if source["labels"][i]==d)
        first.append(int(ix))
    for i,d,c in zip(first,digits,(3,8)):
        rendered=old.colored_batch(source["images"],[i],[c],design["palette"],"cpu")[0]
        manual=source["images"][i][None].float()/255.*design["palette"][i,c,:,None,None]
        require(torch.equal(rendered,manual),"Wrong palette column for selected digit")
    return first

def gate(j):
    args,legacy,source,original,design,digits,name=load(j)
    new=protocol()
    sandbox=STUDY/"smoke"/j["dataset"]/str(time.time_ns())
    prev=sandbox/"legacy"; current=sandbox/"generalized"
    direct=sandbox/"direct"; split=sandbox/"split"
    previous_args=copy.copy(args); previous_args.stop_after_steps=1
    try: old.run_path(prev,legacy,42,.5,j["exposure"],source,design,previous_args,name)
    except old.PlannedStop: pass
    a=get_state(prev/relative(j))
    b=get_state(branch(current,j,args,source,design,digits,name,new,stop=1))
    for key in ("optimizer","model","rng","global_step"):
        require(parent_guard.tree_equal(a[key],b[key]),"First update mismatch: "+key)
    ids,test=old.binary_ids(source)
    require(np.array_equal(ids,pair.binary_ids(source,digits)[0]) and np.array_equal(test,pair.binary_ids(source,digits)[1]),"Source ID mismatch")
    m=old.initial_model(42).cuda();m.load_state_dict(b["model"])
    params=(m,source["images"],source["labels"],design["validation"],design["palette"],"cuda",512)
    pp,mm,_=old.evaluate(*params); qq,nn,_=pair.evaluate(*params,digits)
    require(np.array_equal(pp,qq) and mm==nn,"First-update paired predictions differ")
    samples={}
    for digits_text in ("12","49","38"):
        _,_,src,_,d,f,_=load({**j,"pair":digits_text})
        samples[digits_text]=hand_checks(src,f,d)
    link=initialize_extension(j,args,legacy,source,original,design,new,direct/relative(j))
    initialize_extension(j,args,legacy,source,original,design,new,split/relative(j))
    t=link["counters"]["global_step"]
    started=time.monotonic()
    p=branch(direct,j,args,source,design,digits,name,new,t+25)
    elapsed=time.monotonic()-started
    branch(split,j,args,source,design,digits,name,new,t+2)
    q=branch(split,j,args,source,design,digits,name,new,t+25)
    s,z=get_state(p),get_state(q)
    for key in ("optimizer","model","rng","global_step","recovery_samples_seen","next_batch","loss_sum","correct"):
        require(parent_guard.tree_equal(s[key],z[key]),"Split restore differs: "+key)
    for x,y in zip(s["observations"],z["observations"]):
        aa=parent_guard.verify_prediction(direct,x,source,design)
        bb=parent_guard.verify_prediction(split,y,source,design)
        require(np.array_equal(aa,bb),"Split validation predictions differ")
    require(len(s["observations"])==len(z["observations"])==25,"Wrong smoke extent")
    block_bytes=sum(f.stat().st_size for f in (p/"raw/predictions").glob("*.npz"))
    return dict(at=now(),protocol_hash=new["protocol_hash"],dataset=j["dataset"],path=str(sandbox),
                first_update_and_predictions_exact=True,split_resume_exact=True,observed_steps=25,
                wall_seconds=elapsed,seconds_per_step=elapsed/25,compressed_bytes=block_bytes,
                raw_uint8_cells=25*len(design["validation"])*2,example_source_ids=samples,
                checkpoint_bytes=(p/read(p/"latest.json")["file"]).stat().st_size)

def extension_tests(path,j,source,design,args,digits):
    rows=read(path/"metrics.json")
    k=math.ceil(len(design["recovery"])/64)
    out=[]
    for t in (10*k,20*k):
        row=next(r for r in rows if r["recovery_step"]==t)
        checkpoint=path/"checkpoints"/f"step_{row['global_step']:07d}.pt"
        s=old.load_checkpoint(checkpoint)
        require(s["recovery_step"]==t,"Official test model counter differs")
        model=old.initial_model(j["seed"]).cuda();model.load_state_dict(s["model"])
        ids=design["test_ids"]
        pred,metrics,seconds=pair.evaluate(model,source["test_images"],source["test_labels"],ids,
                                          design["test_palette"],"cuda",args.eval_batch_size,digits)
        f=path/"raw/predictions"/f"test_step{t:07d}.npz"; labels=source["test_labels"][ids]
        old.save_npz(f,predictions=pred,source_ids=ids,targets=labels,class_ids=(labels==digits[1]).astype(np.uint8),
                     digits=np.array(digits),color_ids=np.asarray(old.COLORS),steps=np.array([t],dtype=np.int32))
        out.append({**row,**metrics,"split":"test","num_sources":len(ids),"predictions_index":0,
                    "predictions_file":f.relative_to(RUNS).as_posix(),"predictions_sha256":digest(f),
                    "evaluation_seconds":seconds,"elapsed_seconds":None})
    write(path/"test_metrics.json",out)

def verify_finished(path,j,source,design,digits):
    k=math.ceil(len(design["recovery"])/64)
    start=5*k+1 if j["action"]=="extend" else 0
    v,t=read(path/"metrics.json"),read(path/"test_metrics.json")
    require([r["recovery_step"] for r in v]==list(range(start,20*k+1)),"Validation grid incomplete")
    epochs=(10,20) if start else (0,5,10,20)
    require([r["recovery_step"] for r in t]==[i*k for i in epochs],"Test grid incomplete")
    last_path=None
    for row in v+t:
        f=RUNS/row["predictions_file"]
        split=row["split"]
        ids=design["validation"] if split=="validation" else design["test_ids"]
        labels=source["labels" if split=="validation" else "test_labels"][ids]
        if f!=last_path:
            require(digest(f)==row["predictions_sha256"],"Prediction file hash differs")
            with np.load(f,allow_pickle=False) as z:
                require(np.array_equal(z["source_ids"],ids) and np.array_equal(z["targets"],labels)
                        and np.array_equal(z["color_ids"],old.COLORS)
                        and np.array_equal(z["class_ids"],(labels==digits[1]).astype(np.uint8)),
                        "Raw labels, colors, or source identity differ")
                pred=z["predictions"];steps=z["steps"]
            last_path=f
        i=row["predictions_index"]
        require(steps[i]==row["recovery_step"],"Wrong prediction row")
        values=pair.binary_metrics(pred[i] if split=="validation" else pred,labels,digits)
        require(all(abs(vv-row[m])<=1e-12 for m,vv in values.items()),"Raw metric mismatch")
    final=get_state(path)
    require(final["recovery_step"]==20*k and final["epoch_index"]==20+j["exposure"],"Final checkpoint counter differs")
    return dict(new_validation=len(v),new_test=len(t),final_recovery_epoch=20, final_samples=20*len(design["recovery"]))

def production(j):
    args,legacy,source,original,design,digits,name=load(j)
    new=protocol()
    require(read(OPS/"gates"/(j["dataset"]+".json"))["protocol_hash"]==new["protocol_hash"],"Production lacks matching gate")
    path=RUNS/relative(j)
    require(j["action"]!="reuse","Previously completed 20-epoch path")
    link=None
    if j["action"]=="extend":
        link=initialize_extension(j,args,legacy,source,original,design,new,path)
    path=branch(RUNS,j,args,source,design,digits,name,new)
    if link:
        extension_tests(path,j,source,design,args,digits)
    else:
        pair.evaluate_test_endpoints(RUNS,new,path,source,design,args,digits)
    summary=verify_finished(path,j,source,design,digits)
    shared=RUNS/"shared"/name/f"seed{j['seed']}"
    paths=[f for d in (path,shared) for f in sorted(d.rglob("*"))
           if f.is_file() and f.suffix not in (".lock",".tmp")]
    paths.extend([OPS/"protocol.json",OPS/"gates"/(j["dataset"]+".json")])
    files={f.relative_to(STUDY).as_posix():dict(bytes=f.stat().st_size,sha256=digest(f)) for f in paths}
    write(OPS/"done"/(j["key"]+".json"),dict(job=j,protocol_hash=new["protocol_hash"],complete=True,
        at=now(),pid=os.getpid(),gpu=os.environ["CUDA_VISIBLE_DEVICES"],local_device=0,files=files,
        root=str(STUDY),metrics_root=RUNS.relative_to(STUDY).as_posix(),parent_link=link,**summary))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("gate","production"))
    parser.add_argument("selector")
    opt=parser.parse_args()
    require_location()
    require(os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-") and torch.cuda.device_count()==1,
            "Require exactly one allocated physical GPU mapped to cuda:0")
    OPS.mkdir(exist_ok=True)
    new=protocol()
    require(read(OPS/"protocol.json")["protocol_hash"]==new["protocol_hash"],"Code differs from frozen study")
    def stop(signum,frame): pair.STOP_REQUESTED=True
    signal.signal(signal.SIGTERM,stop)
    if opt.mode=="gate":
        j=next(j for j in jobs() if j["dataset"]==opt.selector and j["pair"]=="38" and j["seed"]==42 and j["exposure"]==4 and j["p"]==.5)
        write(OPS/"gates"/(j["dataset"]+".json"),gate(j))
    else:
        j=next(j for j in jobs() if j["key"]==opt.selector)
        with FileLock(str(OPS/(j["key"]+".lock")),timeout=0):
            production(j)

if __name__=="__main__":
    main()
