"""Shared paths, manifest identities and atomic receipts for the pair study."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import itertools
import json
import os
import tempfile

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
PROJECT = STUDY.parent
ORIGINAL = PROJECT/"results/full"
RUNS = STUDY/"results/B"
OPS = STUDY/"operations"
DATASETS = ("mnist", "emnist_digits")
SEEDS = (42,43,44)
PAIRS = ("38","12","49")
PROBS = (.5,.8,.9,.99)
EXPOSURES = (4,8,16,24,32)
ANCHORS = {
    "protocol.json": "c0e1ad994490986cdee1c6c51c7af718b30b0873da5d6688b7e1669b0fc7e645",
    "file_manifest.json": "23cdc26e0ad455e5f8acab74071ff148df7c78edb9f9b065fa84a224a5617927",
    "prepared/ready.json": "c4fd4b14a9b314b7029588d612fd04dc43638a31281c31584af1898949665718",
    "config.json": "ee7f6e1474c85bb60455896a328a6f389449dd32ceeec2507a01bc8769cf9830",
}

def now():
    return datetime.now(timezone.utc).isoformat()

def digest(path):
    h=sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_bytes().decode("utf-8-sig"))

def write(path,value):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.NamedTemporaryFile(mode="w",encoding="utf8",dir=path.parent,delete=False) as f:
        tmp=Path(f.name)
        json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)

def content_id(value):
    return sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def require(condition,msg):
    if not condition: raise ValueError(msg)

def jobs():
    for pair,ds,seed,exp,p in itertools.product(PAIRS,DATASETS,SEEDS,EXPOSURES,PROBS):
        action="new"
        if pair=="38":
            action="reuse" if exp in (4,32) and p in (.5,.9,.99) else "extend"
        yield dict(task="B",pair=pair,dataset=ds,seed=seed,exposure=exp,p=p,action=action,
                   key=f"B_{pair}_{ds}_s{seed}_e{exp:02d}_p{round(p*100):03d}")

def relative(j):
    return Path("runs")/(j["dataset"]+"_"+j["pair"])/f"seed{j['seed']}"/f"exp{j['exposure']:02d}"/f"p{round(j['p']*100):03d}"

def require_location():
    require(STUDY.name=="pair_extension_v1" and ORIGINAL.is_dir() and
            STUDY.resolve()==STUDY,
            "Unexpected study or missing parent results")

def protocol():
    origin=read(ORIGINAL/"protocol.json")
    require(digest(ORIGINAL/"protocol.json")==ANCHORS["protocol.json"],"Unexpected original protocol")
    files=[STUDY/"binary/pair_core.py",HERE/"worker.py",HERE/"runtime.py",
           HERE/"guard/common.py",HERE/"guard/continuation.py"]
    spec=dict(version="pair_extension_v1/B/1", old=origin["protocol_hash"], digits=PAIRS,
            color_ids=[3,8], seeds=SEEDS, datasets=DATASETS, exposure=EXPOSURES,
            p=PROBS,recovery=20,batch=64,eval_batch=512,eval_every_step=True,
            test_epochs=[0,5,10,20],new_pair_training_seed="archived stable_seed(seed,binary38_model)",
            design_namespace="dataset_pair (original convention dataset_38)",
            guard=dict(allowed_metric_absolute_error=1e-12,same_device_predictions="exact",
            source_ids_color_ids_split_batch_initial_firstupdate_checkpoint_comparison="exact"),
            files={p.relative_to(STUDY).as_posix():digest(p) for p in files},
            legacy=origin["code_sha256"])
    return {**spec,"protocol_hash":content_id(spec)}
