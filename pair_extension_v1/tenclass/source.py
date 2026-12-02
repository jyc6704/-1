"""Read official native IDX or a verified T0 archive and share deterministic designs."""
import json
import struct
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from design import shared_design
from experiment_data import prepare_source
from experiment_io import digest,read_json,write_json
from fingerprints import array_digest


def raw_pair(cache,ds,split,limit):
    raw=cache/"raw_sources"/ds
    if raw.is_dir():
        imgs=[];labels=[];n=0
        for f in sorted(raw.glob(split+"_*.npz")):
            with np.load(f,allow_pickle=False) as a:
                ix=a["source_ids"]
                assert np.array_equal(ix,np.arange(n,n+len(ix)))
                imgs.append(a["images"]);labels.append(a["labels"])
                n+=len(ix)
            if limit and n>=limit:break
        if not imgs:raise FileNotFoundError(raw)
        return np.concatenate(imgs)[:limit],np.concatenate(labels)[:limit].astype(np.int64)
    root=cache/("MNIST" if ds=="mnist" else "EMNIST")/"raw"
    prefix=(("train" if split=="train" else "t10k") if ds=="mnist" else f"emnist-digits-{split}")+"-"
    arrays=[]
    for filename,magic in (("images-idx3-ubyte",2051),("labels-idx1-ubyte",2049)):
        file=root/(prefix+filename)
        with file.open("rb") as r:
            got,count=struct.unpack(">II",r.read(8))
            assert got==magic
            dims=(28,28) if magic==2051 else ()
            if dims: assert struct.unpack(">II",r.read(8))==dims
            stride=784 if dims else 1
            assert file.stat().st_size==r.tell()+count*stride
            use=min(count,limit) if limit else count
            arr=np.frombuffer(r.read(use*stride),dtype=np.uint8).reshape((use,*dims)).copy()
            arrays.append(arr)
    return arrays[0],arrays[1].astype(np.int64)


def prepare(args):
    ds=args.dataset
    shared=args.shared.resolve()/("smoke_tiny" if args.smoke else "formal")
    shared.mkdir(parents=True,exist_ok=True)
    refs=read_json(Path(__file__).with_name("t0_reference.json"))
    raw={s:raw_pair(args.cache,ds,s,({"train":1200,"test":300}[s] if args.smoke else None)) for s in ("train","test")}
    hashes={f"{s}_{k}":array_digest(a) for s,(im,lab) in raw.items() for k,a in (("images",im),("labels",lab))}
    if not args.smoke:
        assert all(refs["sources"][ds][k]==v for k,v in hashes.items()),"raw pixels/labels differ from historical data"
    with FileLock(str(shared/(ds+".source.lock")),timeout=900):
        selection=shared/"raw_sources"/ds/"selection.npz"
        sentinel=shared/"raw_sources"/ds/"verified_source.json"
        if not sentinel.exists():
            src=prepare_source(shared,ds,raw,640 if args.smoke else None)
            write_json(sentinel,{"hashes":hashes,"selection_sha256":digest(selection),"profile":"smoke" if args.smoke else "formal"})
        else:
            receipt=read_json(sentinel)
            assert receipt["hashes"]==hashes and receipt["selection_sha256"]==digest(selection)
            with np.load(selection,allow_pickle=False) as z:
                ids=z["train_ids"];test_ids=z["test_ids"]
            tr,labels=raw["train"];te,test_labels=raw["test"]
            if ds=="emnist_digits":
                tr,te=tr.transpose(0,2,1).copy(),te.transpose(0,2,1).copy()
            src=dict(images=torch.from_numpy(tr),labels=labels,ids=ids,
                     test_images=torch.from_numpy(te),test_labels=test_labels,test_ids=test_ids)
        if not args.smoke:
            ref=refs["sources"][ds]
            assert array_digest(src["ids"])==ref["eligible_train_ids"] and array_digest(src["test_ids"])==ref["official_test_ids"]
    # Match the historical complete exposure palette, including T0-only p values.
    with FileLock(str(shared/f"{ds}.{args.seed}.design.lock"),timeout=900):
        design=shared_design(shared,ds,src,args.seed,20,[.1,.7,.8,.9,.99])
    if not args.smoke:
        for key,h in refs["designs"][f"{ds}/{args.seed}"].items():
            assert array_digest(design[key])==h,(ds,args.seed,key)
    return src,design,hashes,shared/"shared"/ds/f"seed{args.seed}"/"design.npz"
