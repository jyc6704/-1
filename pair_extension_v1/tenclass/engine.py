"""Training loop derived from the pinned T0 implementation. See derive.py."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
import torchvision
from filelock import FileLock, Timeout

from model import SmallCNN
from experiment_data import load_source, prepare_source, shared_design
from experiment_io import (atomic, digest, git, keep_awake, load_checkpoint, model_hash,
    publish, read_json, restore_rng, rng_state, save_checkpoint, save_npz, stable_seed,
    verify_manifest, write_csv, write_json, write_manifest, write_text)
from experiment_metrics import calculate, self_check


HERE=Path(__file__).resolve().parent
CODE_FILES=['experiment.py','experiment_data.py','experiment_io.py','experiment_metrics.py','experiment_report.py','model.py']


class PlannedStop(Exception):
    pass


def now():
    return datetime.now(timezone.utc).isoformat()


def configure(device,threads):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    if hasattr(torch.backends,'cudnn'):
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.allow_tf32=False
    if hasattr(torch.backends,'cuda'):
        torch.backends.cuda.matmul.allow_tf32=False
    if device=='cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA is unavailable in this Python environment. Install a CUDA build or use --device cpu.')


def colored_batch(images, ids, palette, colors, device):
    ids_t=torch.as_tensor(ids,dtype=torch.long)
    gray=images[ids_t].to(device=device,dtype=torch.float32)/255
    rgb=palette[ids_t,torch.as_tensor(colors,dtype=torch.long)].to(device)
    return gray[:,None,:,:]*rgb[:,:,None,None]


def evaluate_once(model,images,labels,ids,palette,permutation,device,batch_size):
    saved_rng=rng_state()
    was_training=model.training
    predictions=np.empty((len(ids),10),dtype=np.uint8)
    source_batch=max(1,batch_size//10)
    started=time.perf_counter()
    try:
        model.eval()
        with torch.inference_mode():
            for start in range(0,len(ids),source_batch):
                ix=ids[start:start+source_batch]
                gray=images[torch.as_tensor(ix)].to(device=device,dtype=torch.float32)/255
                rgb=palette[torch.as_tensor(ix)].to(device)
                x=(gray[:,None,None,:,:]*rgb[:,:,:,None,None]).flatten(0,1)
                # Even eval_batch_size < 10 remains a hard colored-input memory bound.
                out=torch.cat([model(chunk).argmax(1).cpu() for chunk in x.split(batch_size)])
                predictions[start:start+len(ix)]=out.reshape(-1,10).numpy().astype(np.uint8)
    finally:
        model.train(was_training)
        restore_rng(saved_rng)
    elapsed=time.perf_counter()-started
    values=calculate(predictions,labels[ids],permutation)
    for y in range(10):
        mask=labels[ids]==y
        values[f'class_q_{y}']=float((predictions[mask]==y).all(axis=1).mean())
    return predictions,values,elapsed


def evaluation_times(epoch_index,batches,exposure,total):
    if epoch_index==exposure-1:return {batches:[0.]}
    if epoch_index<exposure:return {}
    epoch=epoch_index-exposure+1
    if epoch!=1:return {batches:[float(epoch)]}
    result={}
    for fraction in (.25,.5,.75,1.):
        result.setdefault(min(range(1,batches+1),key=lambda step: abs(min(64*step,total)-fraction*total)),[]).append(fraction)
    return result



EVAL_RETRIES=[]

def evaluate(model,images,labels,ids,palette,permutation,device,batch_size):
    while True:
        try:
            return evaluate_once(model,images,labels,ids,palette,permutation,device,batch_size)
        except torch.cuda.OutOfMemoryError:
            if not str(device).startswith('cuda') or batch_size<=1: raise
        EVAL_RETRIES.append({'sources':len(ids),'failed_chunk':batch_size,'next_chunk':max(1,batch_size//2)})
        batch_size=max(1,batch_size//2)
        torch.cuda.empty_cache()

def initial_model(seed):
    torch.manual_seed(stable_seed(seed,'model'))
    model=SmallCNN()
    initial=Path(__file__).resolve().parent/'initial_t0'/f'seed{seed}.pt'
    model.load_state_dict(torch.load(initial,map_location='cpu',weights_only=True),strict=True)
    return model


def run_path(root,protocol,name,seed,p,source,design,args):
    exposure=protocol['exposure_epochs']
    run_id=f'T1-v1_{name}_s{seed}_e{exposure:02d}_p{round(p*100):03d}'
    folder=root
    folder.mkdir(parents=True,exist_ok=True)
    model=initial_model(seed).to(args.device)
    initial_hash=model_hash(model)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
    latest=folder/'latest.json'
    checkpoint_base={'protocol_hash':protocol['protocol_hash'],'design_hash':design['hash'],
                     'initial_model_sha256':initial_hash,'run_id':run_id}
    if latest.exists():
        pointer=read_json(latest)
        path=folder/pointer['file']
        if digest(path)!=pointer['sha256']:raise ValueError('Resume checkpoint checksum mismatch.')
        state=load_checkpoint(path)
        if any(state[k]!=v for k,v in checkpoint_base.items()):raise ValueError('Resume protocol/design/init mismatch.')
        model.load_state_dict(state.pop('model'))
        optimizer.load_state_dict(state.pop('optimizer'))
        restore_rng(state.pop('rng'))
    else:
        state={**checkpoint_base,'epoch_index':0,'next_batch':0,'global_step':0,
               'loss_sum':0.,'correct':0,'samples':0,'observations':[],'train_log':[],
               'elapsed_seconds':0.}
    config={**checkpoint_base,'dataset':name,'seed':seed,'p':p,'exposure_epochs':exposure,
            'num_exposure':len(design['exposure']),'num_recovery':len(design['recovery']),
            'num_validation':len(design['validation']),'num_test':len(source['test_ids']),
            'permutation':design['permutation'].tolist()}
    write_json(folder/'config.json',config)
    initial_path=root/'initial_model.pt'
    if not initial_path.exists():save_checkpoint(initial_path,initial_model(seed).state_dict())
    # Creating provenance must not reset training RNG when resuming.
    if latest.exists():
        saved=load_checkpoint(folder/read_json(latest)['file'])
        restore_rng(saved['rng'])
    write_json(folder/'metrics.json',state['observations'])
    base_elapsed=state['elapsed_seconds']
    started=time.perf_counter()

    step_records=[]
    def checkpoint():
        state['elapsed_seconds']=base_elapsed+time.perf_counter()-started
        path=folder/'checkpoints'/f"step_{state['global_step']:07d}.pt"
        if step_records:
            log=folder/'step_logs'/f'steps_{step_records[0][0]:07d}_{step_records[-1][0]:07d}.json'
            write_json(log,step_records)
            state.setdefault('step_logs',[]).append(log.relative_to(root).as_posix())
            step_records.clear()
        save_checkpoint(path,{**state,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':rng_state()})
        write_json(latest,{'file':path.relative_to(folder).as_posix(),'sha256':digest(path)})
        write_json(folder/'metrics.json',state['observations'])
        write_csv(folder/'train_log.csv',state['train_log'])
        write_json(folder/'status.json',{'run_id':run_id,'training_complete':state['epoch_index']==exposure+protocol['recovery_epochs'],
                   'global_step':state['global_step'],'next_epoch_index':state['epoch_index'],
                   'next_batch':state['next_batch'],'updated_at':now()})

    print(f'[{run_id}] start/resume: epoch_index={state["epoch_index"]}, batch={state["next_batch"]}',flush=True)
    while state['epoch_index']<exposure+protocol['recovery_epochs']:
        eidx=state['epoch_index']
        phase='exposure' if eidx<exposure else 'recovery'
        epoch=eidx+1 if eidx<exposure else eidx-exposure+1
        ids=design[phase]
        order=design[f'{phase}_order_{epoch}']
        colors=design[f'exposure_p{round(p*100):03d}'] if eidx<exposure else design[f'recovery_colors_{epoch}']
        batches=math.ceil(len(ids)/64)
        events=evaluation_times(eidx,batches,exposure,len(ids))
        for bi in range(state['next_batch'],batches):
            positions=order[bi*64:(bi+1)*64]
            ix=ids[positions]
            model.train()
            x=colored_batch(source['images'],ix,design['palette'],colors[positions],args.device)
            targets=torch.as_tensor(source['labels'][ix],device=args.device)
            optimizer.zero_grad(set_to_none=True)
            logits=model(x)
            loss=torch.nn.functional.cross_entropy(logits,targets)
            if not torch.isfinite(loss):raise ValueError(f'{run_id}: non-finite training loss')
            loss.backward()
            optimizer.step()
            state['global_step']+=1
            step_records.append((state['global_step'],eidx+1,bi+1,len(ix)))
            state['next_batch']=bi+1
            state['loss_sum']+=float(loss.detach())*len(ix)
            state['correct']+=int((logits.argmax(1)==targets).sum())
            state['samples']+=len(ix)
            if bi+1 in events:
                predictions,values,seconds=evaluate(model,source['images'],source['labels'],design['validation'],
                    design['palette'],design['permutation'],args.device,args.eval_batch_size)
                for t in events[bi+1]:
                    predfile=folder/'raw'/'predictions'/f'validation_t{t:g}.npz'
                    save_npz(predfile,predictions=predictions,targets=source['labels'][design['validation']],
                             source_ids=design['validation'],permutation=design['permutation'],color_ids=np.arange(10))
                    actual=0. if eidx<exposure else epoch-1+min((bi+1)*64,len(ids))/len(ids)
                    row={'run_id':run_id,'dataset':name,'seed':seed,'p':p,'exposure_epochs':exposure,'split':'validation',
                         'recovery_epoch':t,'actual_recovery_epoch':actual,'global_step':state['global_step'],
                         'recovery_step':0 if eidx<exposure else (epoch-1)*batches+bi+1,
                         'recovery_sources_seen':0 if eidx<exposure else (epoch-1)*len(ids)+min((bi+1)*64,len(ids)),
                         'num_sources':len(design['validation']),'num_colors':10,
                         'num_exposure':len(design['exposure']),'num_recovery':len(design['recovery']),
                         'initial_model_sha256':initial_hash,'design_sha256':design['hash'],
                         'evaluation_seconds':seconds,'elapsed_seconds':base_elapsed+time.perf_counter()-started,
                         'predictions_file':predfile.relative_to(root).as_posix(),'predictions_sha256':digest(predfile),
                         'checkpoint_file':(folder/'checkpoints'/f"step_{state['global_step']:07d}.pt").relative_to(root).as_posix(),
                         **values}
                    state['observations']=[r for r in state['observations'] if r['recovery_epoch']!=t]+[row]
                    print(f'[{run_id}] t={t:g} Q={values["all_colors_accuracy"]:.4f} F={values["flip_rate"]:.4f} eval={seconds:.1f}s',flush=True)
            end=bi+1==batches
            if end:
                state['train_log'].append({'phase':phase,'epoch':epoch,'loss':state['loss_sum']/state['samples'],
                    'accuracy':state['correct']/state['samples'],'num_sources':state['samples'],'global_step':state['global_step']})
                state.update(epoch_index=eidx+1,next_batch=0,loss_sum=0.,correct=0,samples=0)
                if eidx==exposure-1:
                    before=model_hash(model)
                    optimizer=torch.optim.Adam(model.parameters(),lr=.001)
                    assert not optimizer.state and model_hash(model)==before
            stopping=args.stop_after_steps is not None and state['global_step']>=args.stop_after_steps
            if end or bi+1 in events or stopping:
                checkpoint()
            if stopping:raise PlannedStop(f'Saved {run_id} at step {state["global_step"]}. Rerun without --stop-after-steps.')
    write_json(root/'step_logs.json',state.get('step_logs',[]))
    return folder


def run_test(root,protocol,folder,source,design,args):
    config=read_json(folder/'config.json')
    existing=folder/'test_metrics.json'
    rows=read_json(existing) if existing.exists() else []
    validation=read_json(folder/'metrics.json')
    for t in protocol['test_epochs']:
        if any(r['recovery_epoch']==t for r in rows):continue
        v=next(r for r in validation if r['recovery_epoch']==t)
        saved=load_checkpoint(root/v['checkpoint_file'])
        model=SmallCNN().to(args.device)
        model.load_state_dict(saved['model'])
        pred,values,seconds=evaluate(model,source['test_images'],source['test_labels'],source['test_ids'],
                     design['test_palette'],design['permutation'],args.device,args.eval_batch_size)
        path=folder/'raw'/'predictions'/f'test_t{t:g}.npz'
        save_npz(path,predictions=pred,targets=source['test_labels'][source['test_ids']],
                 source_ids=source['test_ids'],permutation=design['permutation'],color_ids=np.arange(10))
        row={**v,'split':'test','num_sources':len(source['test_ids']),
             'evaluation_seconds':seconds,'elapsed_seconds':None,'predictions_file':path.relative_to(root).as_posix(),
             'predictions_sha256':digest(path),**values}
        rows.append(row)
        write_json(existing,rows)
        print(f'[{config["run_id"]}] official test t={t:g} Q={values["all_colors_accuracy"]:.4f}',flush=True)


